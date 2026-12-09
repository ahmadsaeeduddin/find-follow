"""TraceID Lab: a small local web UI for experimenting with tracking.

Run from the repo root:
    uv run python experiments/lab/server.py
then open http://localhost:8765

Flow: upload a video -> pause on any frame -> draw and name boxes around people ->
run -> detection (cached) -> tracking (cached) -> each box is matched to a track ->
results are saved as a "run" in cache/runs/<run_id>/ and can be reopened or re-run.

This uses the off-the-shelf ByteTrack baseline, so a target is followed only while its
track ID survives. When the person is occluded or leaves and the ID changes, the target
is lost. That is the failure this project is about, and the UI is built to show it.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)  # cache/, weights/, data/ are relative to the repo root

from traceid.detection import PersonDetector, run_detection  # noqa: E402
from traceid.tracking.bytetrack import run_bytetrack  # noqa: E402

UPLOADS = ROOT / "data" / "uploads"
RUNS = ROOT / "cache" / "runs"
STATIC = Path(__file__).parent / "static"
UPLOADS.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="TraceID Lab")
executor = ThreadPoolExecutor(max_workers=1)  # one GPU job at a time
_lock = threading.Lock()
_detectors: dict[tuple, PersonDetector] = {}


# ---------------------------------------------------------------------------- videos

def _video_path(vid: str) -> Path:
    """The browser-playable copy. Named after the id so its cache folder is cache/<id>/."""
    return UPLOADS / vid / f"{vid}.mp4"


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(400, "Could not read any frame from this video.")
    h, w = frame.shape[:2]
    return {"fps": float(fps), "frames": count, "width": w, "height": h}


@app.post("/api/videos")
def upload_video(file: Annotated[UploadFile, File()]):
    vid = "v" + uuid.uuid4().hex[:8]
    folder = UPLOADS / vid
    folder.mkdir(parents=True)
    original = folder / f"original{Path(file.filename or 'video').suffix.lower() or '.mp4'}"
    with original.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    src = _probe(original)
    # Browsers cannot play many formats (AVI, MPEG-4 Part 2, HEVC...). Re-encode to H.264
    # at a *constant* frame rate, so browser time t <-> frame round(t * fps) is exact, and
    # run the whole pipeline on this file so frame numbers match what you see.
    out = _video_path(vid)
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-i", str(original), "-an",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-r", f"{src['fps']:.6f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"ffmpeg failed: {result.stderr[-500:]}")

    info = {
        "id": vid,
        "name": file.filename,
        "created": datetime.now().isoformat(timespec="seconds"),
        **_probe(out),
    }
    info["duration"] = info["frames"] / info["fps"]
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    return info


@app.get("/api/videos")
def list_videos():
    items = [json.loads(p.read_text()) for p in UPLOADS.glob("*/info.json")]
    return sorted(items, key=lambda v: v["created"], reverse=True)


@app.get("/api/videos/{vid}/file")
def video_file(vid: str, request: Request):
    """Serve the video with HTTP Range support: browsers need it to seek."""
    path = _video_path(vid)
    if not path.exists():
        raise HTTPException(404, "Unknown video")
    size = path.stat().st_size
    header = request.headers.get("range")
    if not header or not header.startswith("bytes="):
        return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})

    first, _, last = header[len("bytes="):].split(",")[0].strip().partition("-")
    if first:
        start, end = int(first), int(last) if last else size - 1
    else:  # "bytes=-N": the last N bytes
        start, end = max(size - int(last), 0), size - 1
    end = min(end, size - 1)
    if start > end:
        raise HTTPException(416, "Range not satisfiable")

    def chunks():
        with path.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                data = f.read(min(1 << 20, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(chunks(), status_code=206, media_type="video/mp4", headers={
        "Content-Range": f"bytes {start}-{end}/{size}",
        "Content-Length": str(end - start + 1),
        "Accept-Ranges": "bytes",
    })


@app.delete("/api/videos/{vid}")
def delete_video(vid: str):
    shutil.rmtree(UPLOADS / vid, ignore_errors=True)
    for run in _all_runs():
        if run["video_id"] == vid:
            shutil.rmtree(RUNS / run["id"], ignore_errors=True)
    return {"ok": True}


# ---------------------------------------------------------------------------- runs

class Target(BaseModel):
    name: str
    color: str
    frame: int
    box: list[float]  # x1, y1, x2, y2 in video pixels
    thumb: str | None = None  # data URL (jpeg) of the crop


class RunRequest(BaseModel):
    video_id: str
    targets: list[Target]
    model: str = "yolov8m"
    imgsz: int = 640
    track_buffer: int = 30


class RerunRequest(BaseModel):
    model: str | None = None
    imgsz: int | None = None
    track_buffer: int | None = None


# The worker thread writes run.json while the API reads it; one lock for both, so a
# request never sees a half-written file.
def _save_run(run: dict) -> None:
    with _lock:
        (RUNS / run["id"] / "run.json").write_text(json.dumps(run, indent=2))


def _all_runs() -> list[dict]:
    with _lock:
        items = [json.loads(p.read_text()) for p in RUNS.glob("*/run.json")]
    return sorted(items, key=lambda r: r["created"], reverse=True)


def _create_run(video_id: str, targets: list[dict], settings: dict) -> dict:
    if not _video_path(video_id).exists():
        raise HTTPException(404, "Unknown video")
    if not targets:
        raise HTTPException(400, "Draw at least one box first.")
    rid = datetime.now().strftime("r%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    folder = RUNS / rid
    (folder / "thumbs").mkdir(parents=True)
    clean = []
    for i, t in enumerate(targets):
        thumb = t.get("thumb")
        if thumb and thumb.startswith("data:image"):
            (folder / "thumbs" / f"{i}.jpg").write_bytes(base64.b64decode(thumb.split(",", 1)[1]))
        elif thumb and thumb.startswith("/api/runs/"):  # re-run: copy from the source run
            _, _, _, src_rid, _, idx = thumb.split("/")  # /api/runs/<rid>/thumb/<i>
            src = RUNS / src_rid / "thumbs" / f"{idx}.jpg"
            if src.exists():
                shutil.copy(src, folder / "thumbs" / f"{i}.jpg")
        clean.append({k: t[k] for k in ("name", "color", "frame", "box")}
                     | {"thumb": f"/api/runs/{rid}/thumb/{i}"})
    video = json.loads((UPLOADS / video_id / "info.json").read_text())
    run = {"id": rid, "video_id": video_id, "video_name": video["name"],
           "created": datetime.now().isoformat(timespec="seconds"), "targets": clean,
           "settings": settings, "status": "queued", "stage": "queued", "progress": 0.0,
           "error": None, "summary": None}
    _save_run(run)
    executor.submit(_process_run, run)
    return run


@app.post("/api/runs")
def create_run(req: RunRequest):
    settings = {"model": req.model, "imgsz": req.imgsz, "track_buffer": req.track_buffer,
                "tracker": "bytetrack"}
    return _create_run(req.video_id, [t.model_dump() for t in req.targets], settings)


@app.post("/api/runs/{rid}/rerun")
def rerun(rid: str, req: RerunRequest):
    old = _load_run(rid)
    settings = {**old["settings"], **{k: v for k, v in req.model_dump().items() if v is not None}}
    return _create_run(old["video_id"], old["targets"], settings)


@app.get("/api/runs")
def list_runs(video_id: str | None = None):
    return [r for r in _all_runs() if video_id is None or r["video_id"] == video_id]


def _load_run(rid: str) -> dict:
    path = RUNS / rid / "run.json"
    if not path.exists():
        raise HTTPException(404, "Unknown run")
    with _lock:
        return json.loads(path.read_text())


@app.get("/api/runs/{rid}")
def get_run(rid: str):
    return _load_run(rid)


@app.get("/api/runs/{rid}/result")
def get_result(rid: str):
    path = RUNS / rid / "result.json"
    if not path.exists():
        raise HTTPException(409, "Run not finished")
    return FileResponse(path, media_type="application/json")


@app.get("/api/runs/{rid}/thumb/{i}")
def get_thumb(rid: str, i: int):
    path = RUNS / rid / "thumbs" / f"{i}.jpg"
    if not path.exists():
        raise HTTPException(404, "No thumbnail")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/runs/{rid}")
def delete_run(rid: str):
    shutil.rmtree(RUNS / rid, ignore_errors=True)
    return {"ok": True}


# ---------------------------------------------------------------------------- pipeline

def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def _match_target(
    tracks: pd.DataFrame, frame: int, box: list[float]
) -> tuple[int | None, float, int]:
    """Find the track whose box best overlaps the drawn box, at or near the chosen frame."""
    for df in (0, 1, -1, 2, -2, 3, -3):  # new tracks may start a frame late
        rows = tracks[tracks.frame == frame + df]
        if len(rows):
            ious = _iou(np.asarray(box), rows[["x1", "y1", "x2", "y2"]].to_numpy())
            best = int(ious.argmax())
            if ious[best] >= 0.3:
                return int(rows.track_id.iloc[best]), float(ious[best]), frame + df
    return None, 0.0, frame


def _segments(frames: np.ndarray, max_gap: int) -> list[list[int]]:
    if len(frames) == 0:
        return []
    frames = np.sort(frames)
    breaks = np.flatnonzero(np.diff(frames) > max_gap)
    starts = np.r_[frames[0], frames[breaks + 1]]
    ends = np.r_[frames[breaks], frames[-1]]
    return [[int(s), int(e)] for s, e in zip(starts, ends, strict=True)]


def _process_run(run: dict) -> None:
    def stage(name: str, progress: float) -> None:
        run["stage"], run["progress"] = name, round(progress, 3)
        _save_run(run)

    try:
        run["status"] = "running"
        video = _video_path(run["video_id"])
        info = json.loads((UPLOADS / run["video_id"] / "info.json").read_text())
        s = run["settings"]
        start = time.perf_counter()

        stage("detection", 0.0)
        key = (s["model"], s["imgsz"])
        if key not in _detectors:
            _detectors[key] = PersonDetector(s["model"], s["imgsz"])
        det_dir = run_detection(
            video, _detectors[key], progress=lambda p: stage("detection", p * 0.8)
        )

        stage("tracking", 0.8)
        trk_dir = run_bytetrack(video, det_dir, {"track_buffer": s["track_buffer"]},
                                progress=lambda p: stage("tracking", 0.8 + p * 0.15))
        tracks = pd.read_parquet(trk_dir / "tracks.parquet")

        stage("matching", 0.95)
        targets = []
        for t in run["targets"]:
            tid, iou, at = _match_target(tracks, t["frame"], t["box"])
            if tid is None:
                frames = np.array([], dtype=int)
            else:
                frames = tracks.frame[tracks.track_id == tid].to_numpy()
            segs = _segments(frames, max_gap=2)
            targets.append({
                **t,
                "track_ids": [] if tid is None else [tid],
                "match_iou": round(iou, 3),
                "matched_frame": at,
                "segments": segs,
                "frames_tracked": int(len(frames)),
                "first": segs[0][0] if segs else None,
                "last": segs[-1][1] if segs else None,
            })

        cols = ["track_id", "x1", "y1", "x2", "y2", "score"]
        compact = {}
        for f, g in tracks.groupby("frame"):
            compact[int(f)] = g[cols].round(1).values.tolist()
        result = {"fps": info["fps"], "frames": info["frames"], "width": info["width"],
                  "height": info["height"], "targets": targets, "tracks": compact,
                  "detection_dir": str(det_dir), "tracking_dir": str(trk_dir)}
        (RUNS / run["id"] / "result.json").write_text(json.dumps(result))

        run["summary"] = [{"name": t["name"], "track_ids": t["track_ids"],
                           "seconds_tracked": round(t["frames_tracked"] / info["fps"], 1)}
                          for t in targets]
        run["seconds"] = round(time.perf_counter() - start, 1)
        run["status"] = "done"
        stage("done", 1.0)
    except Exception as e:  # show the error in the UI instead of failing silently
        run["status"], run["error"] = "failed", f"{e}\n{traceback.format_exc()[-1500:]}"
        _save_run(run)


def _mark_interrupted_runs() -> None:
    """Runs that were queued/running when the server stopped can never finish."""
    for run in _all_runs():
        if run["status"] in ("queued", "running"):
            run["status"], run["error"] = "failed", "Interrupted: the server was stopped."
            _save_run(run)


_mark_interrupted_runs()
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")

if __name__ == "__main__":
    print("TraceID Lab -> http://localhost:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765)
