"""TraceID Lab: the local web UI where every stage of the pipeline can be seen.

Run from the repo root:
    uv run python experiments/lab/server.py
then open http://localhost:8765

Flow: upload a video -> pause on any frame -> draw and name boxes around people -> run:

    1 detect    people in every frame                  (cached: cache/<video>/detection/)
    2 track     boxes into short tracklets (ByteTrack)  (cached: cache/<video>/tracking/)
    3 describe  each tracklet: appearance, colour,      (cached: cache/<video>/reid/)
                accessories, entry/exit
    4 link      tracklets into one identity per target  (per run, takes milliseconds)

Each run is saved in cache/runs/<run_id>/ and can be reopened or re-run. Changing only the
linking settings reuses stages 1-3 from the cache, so those re-runs are almost instant.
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
from traceid.metrics.identity import (  # noqa: E402
    identity_scores,
    match_person,
    segments,
    track_boxes,
    tracklet_owners,
)
from traceid.metrics.separation import cue_separation  # noqa: E402
from traceid.reid import embed_detections, run_reid  # noqa: E402
from traceid.stitching import StitchParams, TrackletBank, link_targets  # noqa: E402
from traceid.tracking.bytetrack import TRACKERS, run_tracker  # noqa: E402
from traceid.tracking.split import split_tracklets  # noqa: E402
from traceid.viz.run_video import render_run  # noqa: E402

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
    thumb: str | None = None  # data URL (jpeg) of the crop, or a URL from an earlier run


class RunRequest(BaseModel):
    video_id: str
    targets: list[Target]
    model: str = "yolov8m"
    imgsz: int = 640
    tracker: str = "bytetrack"
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True
    proximity_thresh: float = 0.5
    split_gap_s: float = 1.0  # cut tracklets at holes longer than this; 0 = never
    reid_model: str = "osnet_ain_x1_0"
    accessories: bool = True
    stitching: dict = {}


class RerunRequest(BaseModel):
    model: str | None = None
    imgsz: int | None = None
    tracker: str | None = None
    track_buffer: int | None = None
    match_thresh: float | None = None
    fuse_score: bool | None = None
    proximity_thresh: float | None = None
    split_gap_s: float | None = None
    reid_model: str | None = None
    accessories: bool | None = None
    stitching: dict | None = None


class LabelRequest(BaseModel):
    run_id: str
    target_index: int
    track_ids: list[int]
    person_id: str | None = None  # update this person; otherwise found from the drawn box


# The worker thread writes run.json while the API reads it; one lock for both, so a
# request never sees a half-written file.
def _save_run(run: dict) -> None:
    with _lock:
        (RUNS / run["id"] / "run.json").write_text(json.dumps(run, indent=2))


def _all_runs() -> list[dict]:
    with _lock:
        items = [json.loads(p.read_text()) for p in RUNS.glob("*/run.json")]
    return sorted(items, key=lambda r: r["created"], reverse=True)


def _load_run(rid: str) -> dict:
    path = RUNS / rid / "run.json"
    if not path.exists():
        raise HTTPException(404, "Unknown run")
    with _lock:
        return json.loads(path.read_text())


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
           "stages": {}, "error": None, "summary": None}
    _save_run(run)
    executor.submit(_process_run, run)
    return run


def _checked(settings: dict) -> dict:
    """Fill defaults and reject bad values before the run is queued."""
    if settings.get("tracker", "bytetrack") not in TRACKERS:
        raise HTTPException(400, f"Unknown tracker; choose one of {TRACKERS}")
    try:
        settings["stitching"] = StitchParams.from_dict(settings.get("stitching")).to_dict()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return settings


@app.post("/api/runs")
def create_run(req: RunRequest):
    settings = req.model_dump(exclude={"video_id", "targets"})
    return _create_run(req.video_id, [t.model_dump() for t in req.targets], _checked(settings))


@app.post("/api/runs/{rid}/rerun")
def rerun(rid: str, req: RerunRequest):
    old = _load_run(rid)
    new = {k: v for k, v in req.model_dump().items() if v is not None and k != "stitching"}
    settings = {**old["settings"], **new}
    settings["stitching"] = {**old["settings"].get("stitching", {}), **(req.stitching or {})}
    return _create_run(old["video_id"], old["targets"], _checked(settings))


@app.get("/api/runs")
def list_runs(video_id: str | None = None):
    return [r for r in _all_runs() if video_id is None or r["video_id"] == video_id]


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


@app.get("/api/runs/{rid}/strip/{tid}")
def get_strip(rid: str, tid: int):
    """The gallery crops of one tracklet, side by side (made by the describe stage)."""
    reid_dir = _load_run(rid).get("dirs", {}).get("reid")
    path = Path(reid_dir) / "strips" / f"{tid}.jpg" if reid_dir else None
    if not path or not path.exists():
        raise HTTPException(404, "No crops for this tracklet")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/runs/{rid}")
def delete_run(rid: str):
    shutil.rmtree(RUNS / rid, ignore_errors=True)
    return {"ok": True}


# ---------------------------------------------------------------------------- matching

def _overlaps(box: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU, and containment = how much of *your* box lies inside each track box."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9), inter / area


def _match_target(tracks: pd.DataFrame, frame: int, box: list[float]) -> dict | None:
    """Which track did you draw?

    Two ways to match:
    - overlap: your box and the person's box are about the same (IoU >= 0.45)
    - inside:  your box is mostly inside one person's box (containment >= 0.6), e.g. you
               boxed only their shoes or jacket
    Searches the chosen frame first, then up to 3 frames either side, because a new track
    is only confirmed a frame or two after the person appears.
    """
    for df in (0, 1, -1, 2, -2, 3, -3):
        rows = tracks[tracks.frame == frame + df]
        if not len(rows):
            continue
        iou, inside = _overlaps(np.asarray(box), rows[["x1", "y1", "x2", "y2"]].to_numpy())
        ok = (iou >= 0.45) | (inside >= 0.6)
        if not ok.any():
            continue
        score = np.where(ok, iou + inside, -1.0)
        best = int(score.argmax())
        return {"track_id": int(rows.track_id.iloc[best]), "frame": frame + df,
                "iou": round(float(iou[best]), 3), "inside": round(float(inside[best]), 3),
                "method": "overlap" if iou[best] >= 0.45 else "inside"}
    return None


def _segments(member: dict, frames: np.ndarray) -> list[list]:
    """Continuous on-screen runs of one tracklet, as [start, end, track_id, confidence]."""
    return [[s, e, member["track_id"], member["confidence"]] for s, e in segments(frames)]


# ---------------------------------------------------------------------------- pipeline

TRACKER_NAMES = {"bytetrack": "ByteTrack", "botsort": "BoT-SORT",
                 "botsort_reid": "BoT-SORT + OSNet"}
SOLVER_NAMES = {"greedy": "Greedy chain", "greedy_fill": "Greedy chain + gap filling",
                "global": "Global assignment"}


def _timed(run: dict, name: str, marker: str, fn):
    """Run one stage, recording how long it took and whether it came from the cache."""
    start = time.time()
    out_dir = fn()
    marker_path = Path(out_dir) / marker
    cached = marker_path.exists() and marker_path.stat().st_mtime < start
    run["stages"][name] = {"seconds": round(time.time() - start, 2), "cached": bool(cached)}
    return out_dir


def _process_run(run: dict) -> None:
    def stage(name: str, progress: float) -> None:
        run["stage"], run["progress"] = name, round(progress, 3)
        _save_run(run)

    try:
        run["status"] = "running"
        video = _video_path(run["video_id"])
        info = json.loads((UPLOADS / run["video_id"] / "info.json").read_text())
        s = run["settings"]
        params = StitchParams.from_dict(s.get("stitching"))
        clock = time.perf_counter()

        # 1 detect
        stage("detection", 0.0)
        key = (s["model"], s["imgsz"])
        if key not in _detectors:
            _detectors[key] = PersonDetector(s["model"], s["imgsz"])
        det_dir = _timed(run, "detection", "detections.parquet", lambda: run_detection(
            video, _detectors[key], progress=lambda p: stage("detection", p * 0.55)))

        # 2 track (BoT-SORT + OSNet first embeds every detection)
        stage("tracking", 0.55)
        tracker = s.get("tracker", "bytetrack")
        feats_dir = None
        if tracker == "botsort_reid":
            feats_dir = _timed(run, "track_features", "feats.npy", lambda: embed_detections(
                video, det_dir, {"model": s.get("reid_model", "osnet_ain_x1_0")},
                progress=lambda p: stage("tracking", 0.55 + p * 0.07)))
        track_settings = {"tracker": tracker, "track_buffer": s["track_buffer"],
                          "match_thresh": s.get("match_thresh", 0.8),
                          "fuse_score": s.get("fuse_score", True)}
        if tracker != "bytetrack":
            track_settings["proximity_thresh"] = s.get("proximity_thresh", 0.5)
        # Runs made before splitting existed have no split_gap_s: they keep their tracklets.
        split_gap = float(s.get("split_gap_s", 0.0) or 0.0)
        trk_dir = _timed(run, "tracking", "tracks.parquet", lambda: split_tracklets(
            video, run_tracker(video, det_dir, track_settings, feats_dir=feats_dir,
                               progress=lambda p: stage("tracking", 0.62 + p * 0.03)),
            {"max_gap_s": split_gap}))
        if feats_dir is not None:  # show both as one "track" stage in the header
            feat = run["stages"].pop("track_features")
            trk = run["stages"]["tracking"]
            trk["seconds"] = round(trk["seconds"] + feat["seconds"], 2)
            trk["cached"] = trk["cached"] and feat["cached"]
        tracks = pd.read_parquet(trk_dir / "tracks.parquet")

        # 3 describe
        stage("describe", 0.65)
        reid_dir = _timed(run, "describe", "features.npz", lambda: run_reid(
            video, trk_dir, {"model": s.get("reid_model", "osnet_ain_x1_0"),
                             # reuse the detector's weights; RT-DETR needs its own class
                             "accessory_model": s["model"] if s["model"].startswith("yolo")
                             else "yolov8m",
                             "accessories": s.get("accessories", True)},
            progress=lambda p: stage("describe", 0.65 + p * 0.3)))
        run["dirs"] = {"detection": str(det_dir), "tracking": str(trk_dir), "reid": str(reid_dir)}

        # 4 link
        stage("link", 0.95)
        link_start = time.time()
        bank = TrackletBank(reid_dir, centering=params.appearance_centering)
        frames_by_track = {int(t): g.frame.to_numpy() for t, g in tracks.groupby("track_id")}
        matches = [_match_target(tracks, t["frame"], t["box"]) for t in run["targets"]]
        anchors = [m["track_id"] if m and m["track_id"] in bank.summary else None
                   for m in matches]
        identities = link_targets(bank, anchors, params)
        targets: list[dict] = []
        for t, match, anchor, identity in zip(run["targets"], matches, anchors, identities,
                                              strict=True):
            entry = {**t, "match": match, "identity": identity, "segments": [], "note": None}
            if identity:
                same = next((o["name"] for o in targets if o["identity"] and anchor in
                             {m["track_id"] for m in o["identity"]["members"]}), None)
                if same:
                    entry["note"] = (f"Same person as {same}: this box matched a tracklet "
                                     f"already linked to {same}.")
                for m in identity["members"]:
                    entry["segments"] += _segments(m, frames_by_track[m["track_id"]])
            targets.append(entry)
        run["stages"]["link"] = {"seconds": round(time.time() - link_start, 3), "cached": False}

        # Everything the UI shows. Per-frame boxes are compact lists to keep the file small.
        cols = ["track_id", "x1", "y1", "x2", "y2", "score"]
        compact = {int(f): g[cols].round(1).values.tolist() for f, g in tracks.groupby("frame")}
        keep = ("start_frame", "end_frame", "start_time", "end_time", "frames", "entry_feet",
                "exit_feet", "entry_box", "exit_box", "mean_height", "upper_colors",
                "lower_colors", "accessories", "crops_used", "mean_quality")
        tracklets = {s_["track_id"]: {k: s_[k] for k in keep if k in s_}
                     for s_ in bank.summary.values()}

        def meta(d):
            return json.loads((Path(d) / "meta.json").read_text())

        det_meta, trk_meta, reid_meta = meta(det_dir), meta(trk_dir), meta(reid_dir)
        lengths = tracks.groupby("track_id").size() / info["fps"]
        median_len = round(float(lengths.median()), 1) if len(lengths) else 0.0
        stats = {
            "detection": {"model": s["model"], "imgsz": s["imgsz"],
                          "boxes": det_meta["detections"],
                          "frames": det_meta["frames_processed"],
                          "per_frame": round(det_meta["detections"]
                                             / max(det_meta["frames_processed"], 1), 2),
                          "fps": det_meta["fps"], "key": Path(det_dir).name},
            "tracking": {"tracker": TRACKER_NAMES[tracker], "tracklets": trk_meta["tracks"],
                         "median_seconds": median_len,
                         "track_buffer": s["track_buffer"],
                         "fuse_score": track_settings["fuse_score"],
                         "min_iou": round(1 - track_settings["match_thresh"], 2),
                         "split_gap_s": split_gap,
                         "tracklets_before_split": trk_meta.get("split", {}).get(
                             "tracks_before", trk_meta["tracks"]),
                         "cuts": trk_meta.get("split", {}).get("cuts", []),
                         "key": Path(trk_dir).name},
            "describe": {"model": reid_meta["settings"]["model"],
                         "tracklets": reid_meta["tracklets"],
                         "crops": reid_meta["crops_embedded"],
                         "gallery": reid_meta["settings"]["crops_per_tracklet"],
                         "with_accessories": reid_meta["tracklets_with_accessories"],
                         "key": Path(reid_dir).name},
            "link": {"solver": SOLVER_NAMES[params.solver], "weights": params.weights(),
                     "params": params.to_dict(),
                     "links": sum(len(t["identity"]["links"]) for t in targets
                                  if t["identity"]),
                     "evaluated": sum(st.get("considered", 0) for t in targets if t["identity"]
                                      for st in t["identity"]["steps"])},
        }
        result = {"fps": info["fps"], "frames": info["frames"], "width": info["width"],
                  "height": info["height"], "targets": targets, "tracks": compact,
                  "tracklets": tracklets, "stats": stats, "stages": run["stages"]}
        (RUNS / run["id"] / "result.json").write_text(json.dumps(result))

        run["summary"] = [{"name": t["name"],
                           "track_ids": [m["track_id"] for m in t["identity"]["members"]]
                           if t["identity"] else [],
                           "seconds": t["identity"]["seconds_on_screen"] if t["identity"] else 0}
                          for t in targets]
        run["seconds"] = round(time.perf_counter() - clock, 1)
        run["status"] = "done"
        stage("done", 1.0)
    except Exception as e:  # show the error in the UI instead of failing silently
        run["status"], run["error"] = "failed", f"{e}\n{traceback.format_exc()[-2000:]}"
        _save_run(run)


# ---------------------------------------------------------------------------- ground truth
#
# data/uploads/<video>/labels.json holds, per labelled person, their true box in every frame
# they are visible. Boxes (not track ids) so the labels survive a change of detector or
# tracker. People are made in the lab: open a run, "Label this person", tick the tracklets
# that are them. A run's target is scored against the person under its drawn box.

def _labels_path(vid: str) -> Path:
    return UPLOADS / vid / "labels.json"


def _labels_stamp(vid: str) -> int:
    path = _labels_path(vid)
    return path.stat().st_mtime_ns if path.exists() else 0


def _load_labels(vid: str) -> list[dict]:
    path = _labels_path(vid)
    if not path.exists():
        return []
    with _lock:
        people = json.loads(path.read_text())["people"]
    for p in people:
        p["boxes"] = {int(f): b for f, b in p["boxes"].items()}
    return people


def _save_labels(vid: str, people: list[dict]) -> None:
    data = {"people": [{**p, "boxes": {str(f): b for f, b in sorted(p["boxes"].items())}}
                       for p in people]}
    with _lock:
        _labels_path(vid).write_text(json.dumps(data))


def _public(p: dict) -> dict:
    return {**{k: p.get(k) for k in ("id", "name", "color", "updated", "track_ids",
                                       "tracking")},
            "frames": len(p["boxes"]), "segments": segments(p["boxes"].keys())}


@app.get("/api/videos/{vid}/labels")
def get_labels(vid: str):
    return [_public(p) for p in _load_labels(vid)]


@app.post("/api/videos/{vid}/labels")
def save_label(vid: str, req: LabelRequest):
    run = _load_run(req.run_id)
    if run["video_id"] != vid:
        raise HTTPException(400, "This run belongs to another video.")
    if not 0 <= req.target_index < len(run["targets"]):
        raise HTTPException(400, "Unknown target")
    trk_dir = run.get("dirs", {}).get("tracking")
    if not trk_dir:
        raise HTTPException(409, "This run has no tracking output to label from.")
    target = run["targets"][req.target_index]
    tracks = pd.read_parquet(Path(trk_dir) / "tracks.parquet")
    rows = tracks[tracks.track_id.isin(req.track_ids)].sort_values("score")
    # sorted by score, so where two ticked tracklets share a frame the surer box wins
    boxes = {int(r.frame): [round(float(r.x1), 1), round(float(r.y1), 1),
                            round(float(r.x2), 1), round(float(r.y2), 1)]
             for r in rows.itertuples()}
    if not boxes:
        raise HTTPException(400, "Tick at least one tracklet.")

    people = _load_labels(vid)
    if req.person_id:
        person = next((p for p in people if p["id"] == req.person_id), None)
    else:
        person = match_person(people, target["frame"], target["box"])
    if person is None:
        person = {"id": "p" + uuid.uuid4().hex[:6]}
        people.append(person)
    person.update({"name": target["name"], "color": target["color"], "boxes": boxes,
                   "track_ids": sorted(set(req.track_ids)), "tracking": Path(trk_dir).name,
                   "updated": datetime.now().isoformat(timespec="seconds")})
    _save_labels(vid, people)
    return _public(person)


@app.delete("/api/videos/{vid}/labels/{pid}")
def delete_label(vid: str, pid: str):
    _save_labels(vid, [p for p in _load_labels(vid) if p["id"] != pid])
    return {"ok": True}


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def _evaluate_run(run: dict) -> dict | None:
    """Scores for each target of a finished run against the video's labels (cached)."""
    path = RUNS / run["id"] / "result.json"
    if run.get("status") != "done" or not path.exists():
        return None
    stamp = _labels_stamp(run["video_id"])
    cache = RUNS / run["id"] / "eval.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("labels_stamp") == stamp:
            return cached
    result = json.loads(path.read_text())
    if "stats" not in result:
        return None  # made by an older lab version

    people = _load_labels(run["video_id"])
    boxes = track_boxes(result["tracks"])
    owners = tracklet_owners(boxes, people) if people else {}
    targets = []
    for t in result["targets"]:
        person = match_person(people, t["frame"], t["box"]) if people else None
        entry: dict = {"person_id": None, "person_name": None, "truth_tracklets": [],
                       "scores": None}
        if person:
            members = ({m["track_id"]: boxes.get(m["track_id"], {})
                        for m in t["identity"]["members"]} if t["identity"] else {})
            entry.update({
                "person_id": person["id"], "person_name": person["name"],
                "truth_tracklets": sorted(tid for tid, pid in owners.items()
                                          if pid == person["id"]),
                "scores": identity_scores(members, person["boxes"], result["fps"]),
            })
        targets.append(entry)

    scored = [e["scores"] for e in targets if e["scores"]]
    summary = None
    if scored:
        summary = {"evaluated": len(scored),
                   "idf1": _mean([x["idf1"] for x in scored]),
                   "precision": _mean([x["precision"] for x in scored]),
                   "coverage": _mean([x["coverage"] for x in scored]),
                   "wrong_tracklets": sum(len(x["wrong_tracklets"]) for x in scored),
                   "missed_seconds": round(sum(x["missed_seconds"] for x in scored), 1)}
    out = {"labels_stamp": stamp, "targets": targets, "summary": summary}
    cache.write_text(json.dumps(out))
    return out


@app.get("/api/runs/{rid}/eval")
def get_eval(rid: str):
    out = _evaluate_run(_load_run(rid))
    if out is None:
        raise HTTPException(409, "Run not finished")
    return out


@app.get("/api/videos/{vid}/scores")
def get_scores(vid: str):
    """Every finished run of a video with its scores: the experiment table."""
    rows = []
    for run in _all_runs():
        if run["video_id"] != vid or run["status"] != "done":
            continue
        ev = _evaluate_run(run)
        if ev is None:
            continue
        rows.append({
            "id": run["id"], "created": run["created"], "settings": run["settings"],
            "seconds": run.get("seconds"), "summary": ev["summary"],
            "targets": [{"name": t["name"], "color": t["color"], "scores": e["scores"]}
                        for t, e in zip(run["targets"], ev["targets"], strict=True)],
        })
    return rows


@app.get("/api/runs/{rid}/separation")
def get_separation(rid: str):
    """How well each cue separates same-person from different-person tracklet pairs."""
    run = _load_run(rid)
    reid_dir = run.get("dirs", {}).get("reid")
    result_path = RUNS / rid / "result.json"
    if not reid_dir or not result_path.exists():
        raise HTTPException(409, "Run not finished")
    stamp = _labels_stamp(run["video_id"])
    cache = RUNS / rid / "separation.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("labels_stamp") == stamp:
            return cached
    people = _load_labels(run["video_id"])
    owners = None
    if people:
        owners = tracklet_owners(track_boxes(json.loads(result_path.read_text())["tracks"]),
                                 people)
    out = {**cue_separation(reid_dir, owners), "labels_stamp": stamp}
    cache.write_text(json.dumps(out))
    return out


# ---------------------------------------------------------------------------- video export

# Rendering is CPU work (OpenCV + ffmpeg), so it gets its own worker and never waits
# behind a GPU run. Jobs live in memory; the finished file on disk is the real record.
_renderer = ThreadPoolExecutor(max_workers=1)
_renders: dict[str, dict] = {}  # "<run id>/<file name>" -> status, progress, error


def _render_file(rid: str, others: bool) -> Path:
    return RUNS / rid / ("render_all.mp4" if others else "render.mp4")


def _render_status(rid: str, others: bool) -> dict:
    path = _render_file(rid, others)
    job = _renders.get(f"{rid}/{path.name}")
    if job and job["status"] == "running":
        return job
    if path.exists():
        return {"status": "done", "progress": 1.0,
                "size_mb": round(path.stat().st_size / 2**20, 1),
                "url": f"/api/runs/{rid}/video?others={str(others).lower()}"}
    if job and job["status"] == "failed":
        return job
    return {"status": "none"}


def _render_job(rid: str, others: bool, job: dict) -> None:
    try:
        run = _load_run(rid)
        result = json.loads((RUNS / rid / "result.json").read_text())
        people = [{"name": t["name"], "color": t["color"],
                   "members": {m["track_id"]: m["confidence"]
                               for m in (t["identity"] or {}).get("members", [])}}
                  for t in result["targets"]]
        tracks = {int(f): rows for f, rows in result["tracks"].items()}
        render_run(_video_path(run["video_id"]), tracks, people, _render_file(rid, others),
                   _ffmpeg(), others=others, title=rid,
                   progress=lambda p: job.update(progress=round(p, 3)))
        job.update(status="done", progress=1.0)
    except Exception as e:  # shown in the UI; the full trace goes to the console
        traceback.print_exc()
        job.update(status="failed", error=str(e))


@app.post("/api/runs/{rid}/render")
def start_render(rid: str, others: bool = False):
    """Burn this run's boxes into a video file (made once, then reused)."""
    _load_run(rid)
    if not (RUNS / rid / "result.json").exists():
        raise HTTPException(409, "Run not finished")
    status = _render_status(rid, others)
    if status["status"] in ("running", "done"):
        return status
    job = {"status": "running", "progress": 0.0, "error": None}
    _renders[f"{rid}/{_render_file(rid, others).name}"] = job
    _renderer.submit(_render_job, rid, others, job)
    return job


@app.get("/api/runs/{rid}/render")
def get_render(rid: str, others: bool = False):
    _load_run(rid)
    return _render_status(rid, others)


@app.get("/api/runs/{rid}/video")
def get_render_file(rid: str, others: bool = False):
    run = _load_run(rid)
    path = _render_file(rid, others)
    if not path.exists():
        raise HTTPException(404, "Export the video first")
    name = f"{Path(run['video_name']).stem}-{rid}{'-all-tracks' if others else ''}.mp4"
    return FileResponse(path, media_type="video/mp4", filename=name)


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
