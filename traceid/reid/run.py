"""Stage 3: describe every tracklet (cues 1, 3 and 6).

For each tracklet (one ByteTrack ID) this stage produces:

- **Appearance (cue 1)**: OSNet-AIN embeddings of its best crops. Kept as a small *gallery*
  (up to `crops_per_tracklet` embeddings from different moments, so different views) plus
  one quality-weighted mean.
- **Clothing colour (cue 3)**: upper- and lower-body HSV histograms, quality-weighted.
- **Accessories (cue 3)**: backpack / umbrella / handbag / suitcase, found by running the
  detector on the best crops (enlarged, so small objects are easier to see).
- **Space and time (cue 6)**: first/last frame and time, the box and feet position where
  it enters and leaves, and its speed when it leaves.

Outputs, in cache/<video>/reid/<key>/:
    tracklets.json   one summary per tracklet (readable)
    features.npz     gallery embeddings, mean embeddings, colour histograms
    strips/<id>.jpg  the gallery crops side by side, for the UI
    meta.json
"""

from __future__ import annotations

import heapq
import itertools
import json
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from traceid.cache import stage_dir, stage_key, video_fingerprint
from traceid.io.video import VideoReader
from traceid.reid import color, quality
from traceid.reid.osnet import INPUT_SIZE, Embedder

DEFAULTS = {
    "version": 2,                   # bump when the output changes: part of the cache key
    "model": "osnet_ain_x1_0",
    "crops_per_tracklet": 8,        # gallery size
    "candidates_per_tracklet": 24,  # crops read and scored before choosing the gallery
    "min_quality": 0.25,            # crops below this are not used (unless nothing better)
    "accessories": True,
    "accessory_model": "yolov8m",
    "accessory_crops": 4,
    "accessory_conf": 0.35,
}

ACCESSORY_CLASSES = {24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase"}
STRIP_SIZE = (48, 96)  # width, height of each crop in the UI strip
BATCH = 64


def _select_candidates(rows: pd.DataFrame, q_geo: pd.Series, k: int) -> list[int]:
    """Best crop (by geometric quality) from each of k equal time slices of the tracklet."""
    idx = rows.index.to_numpy()
    return [int(chunk[np.argmax(q_geo.loc[chunk].to_numpy())])
            for chunk in np.array_split(idx, min(k, len(idx))) if len(chunk)]


def _velocity(rows: pd.DataFrame, fps: float, at_end: bool, n: int = 10) -> list[float]:
    """Feet-point speed in pixels per second over the last (or first) n boxes."""
    part = rows.tail(n) if at_end else rows.head(n)
    if len(part) < 2:
        return [0.0, 0.0]
    dt = max((part.frame.iloc[-1] - part.frame.iloc[0]) / fps, 1e-6)
    cx = (part.x1 + part.x2) / 2
    return [round(float((cx.iloc[-1] - cx.iloc[0]) / dt), 2),
            round(float((part.y2.iloc[-1] - part.y2.iloc[0]) / dt), 2)]


def _summary(tid: int, rows: pd.DataFrame, fps: float) -> dict:
    first, last = rows.iloc[0], rows.iloc[-1]

    def box(r):
        return [round(float(r.x1), 1), round(float(r.y1), 1), round(float(r.x2), 1),
                round(float(r.y2), 1)]

    return {
        "track_id": int(tid),  # groupby keys are numpy ints, which json cannot write
        "start_frame": int(first.frame), "end_frame": int(last.frame),
        "start_time": round(float(first.time_s), 3), "end_time": round(float(last.time_s), 3),
        "frames": int(len(rows)),
        "entry_box": box(first), "exit_box": box(last),
        # feet = bottom-centre of the box: where the person stands on the ground
        "entry_feet": [round(float((first.x1 + first.x2) / 2), 1), round(float(first.y2), 1)],
        "exit_feet": [round(float((last.x1 + last.x2) / 2), 1), round(float(last.y2), 1)],
        "entry_velocity": _velocity(rows, fps, at_end=False),
        "exit_velocity": _velocity(rows, fps, at_end=True),
        "mean_height": round(float((rows.y2 - rows.y1).mean()), 1),
        "mean_score": round(float(rows.score.mean()), 3),
    }


def run_reid(
    video: str | Path,
    tracking_dir: str | Path,
    settings: dict | None = None,
    cache_root: str | Path | None = None,
    force: bool = False,
    progress: Callable[[float], None] | None = None,
) -> Path:
    cfg = {**DEFAULTS, **(settings or {})}
    tracking_dir = Path(tracking_dir)
    key = stage_key("reid", cfg, video_fingerprint(video), inputs={"tracking": tracking_dir.name})
    out_dir = stage_dir(video, "reid", key, cache_root)
    if (out_dir / "features.npz").exists() and not force:
        return out_dir
    start_clock = time.perf_counter()

    tracks = pd.read_parquet(tracking_dir / "tracks.parquet")
    tracks = tracks.sort_values(["track_id", "frame"]).reset_index(drop=True)
    reader_info = VideoReader(video).info
    fps = reader_info.fps or 30.0
    W, H = reader_info.width, reader_info.height  # noqa: N806

    # 1. Score every box without pixels, then pick candidate crops spread over each tracklet.
    parts = quality.geometric_parts(tracks, W, H)
    q_geo = quality.geometric_quality(parts)
    groups = dict(tuple(tracks.groupby("track_id")))
    wanted: dict[int, list[int]] = defaultdict(list)  # frame -> row indices
    for rows in groups.values():
        for i in _select_candidates(rows, q_geo, cfg["candidates_per_tracklet"]):
            wanted[int(tracks.frame.iloc[i])].append(i)

    # 2. One pass over the video: crop, score, describe, embed.
    embedder = Embedder(cfg["model"])
    emb = np.zeros((len(tracks), 512), dtype=np.float32)
    has_emb = np.zeros(len(tracks), dtype=bool)
    q_final = np.zeros(len(tracks))
    upper = np.zeros((len(tracks), color.N_BINS))
    lower = np.zeros((len(tracks), color.N_BINS))
    strip_heap: dict[int, list] = defaultdict(list)   # tid -> heap of (q, n, small crop)
    acc_heap: dict[int, list] = defaultdict(list)     # tid -> heap of (q, n, padded crop)
    tiebreak = itertools.count()
    pending_rows: list[int] = []
    pending_crops: list[np.ndarray] = []

    def flush():
        if pending_rows:
            emb[pending_rows] = embedder(pending_crops).numpy()
            has_emb[pending_rows] = True
            pending_rows.clear()
            pending_crops.clear()

    def keep_top(heap, item, k):
        (heapq.heappush if len(heap) < k else heapq.heappushpop)(heap, item)

    frames_needed = set(wanted)
    done = 0
    with VideoReader(video) as reader:
        for frame, _t, image in reader.frames(only=frames_needed):
            for i in wanted.get(frame, []):
                r = tracks.iloc[i]
                x1, y1 = max(int(r.x1), 0), max(int(r.y1), 0)
                x2, y2 = min(int(r.x2), W), min(int(r.y2), H)
                if x2 - x1 < 8 or y2 - y1 < 16:
                    continue
                crop = image[y1:y2, x1:x2]
                q = quality.final_quality(parts.iloc[i], quality.sharpness(crop))
                q_final[i] = q
                upper[i], lower[i] = color.body_colors(crop)
                rgb = cv2.cvtColor(cv2.resize(crop, (INPUT_SIZE[1], INPUT_SIZE[0])),
                                   cv2.COLOR_BGR2RGB)
                pending_rows.append(i)
                pending_crops.append(rgb)
                tid = int(r.track_id)
                keep_top(strip_heap[tid], (q, next(tiebreak), cv2.resize(crop, STRIP_SIZE)),
                         cfg["crops_per_tracklet"])
                if cfg["accessories"]:
                    pad_x, pad_y = int(0.25 * (x2 - x1)), int(0.05 * (y2 - y1))
                    padded = image[max(y1 - pad_y, 0):min(y2 + pad_y, H),
                                   max(x1 - pad_x, 0):min(x2 + pad_x, W)].copy()
                    keep_top(acc_heap[tid], (q, next(tiebreak), padded), cfg["accessory_crops"])
                if len(pending_rows) >= BATCH:
                    flush()
            done += 1
            if progress and done % 10 == 0:
                progress(0.9 * done / max(len(frames_needed), 1))
    flush()

    # 3. Accessories: run the detector on each tracklet's best (padded) crops.
    accessories: dict[int, dict] = {}
    if cfg["accessories"] and acc_heap:
        from ultralytics import YOLO

        from traceid.detection.detector import WEIGHTS_DIR

        det = YOLO(str(WEIGHTS_DIR / f"{cfg['accessory_model']}.pt"))
        items = [(tid, c[2]) for tid, heap in acc_heap.items() for c in heap]
        hits: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        counts: dict[int, int] = defaultdict(int)
        for start in range(0, len(items), 32):
            chunk = items[start:start + 32]
            results = det.predict([c for _, c in chunk], classes=list(ACCESSORY_CLASSES),
                                  conf=cfg["accessory_conf"], imgsz=320, verbose=False)
            for (tid, _), res in zip(chunk, results, strict=True):
                counts[tid] += 1
                seen: dict[str, float] = {}
                for cls, conf in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                     strict=True):
                    name = ACCESSORY_CLASSES[int(cls)]
                    seen[name] = max(seen.get(name, 0.0), conf)
                for name, conf in seen.items():
                    hits[tid][name].append(conf)
        for tid, n in counts.items():
            accessories[tid] = {
                name: {"fraction": round(len(c) / n, 2), "max_conf": round(max(c), 2)}
                for name, c in hits[tid].items()
            }

    # 4. Per tracklet: choose the gallery, average, summarise.
    K = cfg["crops_per_tracklet"]  # noqa: N806
    tids = sorted(int(t) for t in groups)
    gallery = np.zeros((len(tids), K, 512), dtype=np.float32)
    gallery_n = np.zeros(len(tids), dtype=np.int32)
    gallery_frames = np.full((len(tids), K), -1, dtype=np.int32)  # when each crop was seen
    gallery_upper = np.zeros((len(tids), K, color.N_BINS))        # colours of each crop
    gallery_lower = np.zeros((len(tids), K, color.N_BINS))
    mean = np.zeros((len(tids), 512), dtype=np.float32)
    up = np.zeros((len(tids), color.N_BINS))
    lo = np.zeros((len(tids), color.N_BINS))
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for n, tid in enumerate(tids):
        rows = groups[tid]
        idx = [i for i in rows.index if has_emb[i]]
        summary = _summary(tid, rows, fps)
        if idx:
            order = sorted(idx, key=lambda i: q_final[i], reverse=True)
            good = [i for i in order if q_final[i] >= cfg["min_quality"]] or order[:1]
            chosen = good[:K]
            w = np.maximum(q_final[chosen], 1e-3)
            gallery[n, :len(chosen)] = emb[chosen]
            gallery_n[n] = len(chosen)
            gallery_frames[n, :len(chosen)] = tracks.frame.to_numpy()[chosen]
            gallery_upper[n, :len(chosen)] = upper[chosen]
            gallery_lower[n, :len(chosen)] = lower[chosen]
            m = (emb[chosen] * w[:, None]).sum(0)
            mean[n] = m / max(np.linalg.norm(m), 1e-9)
            up[n] = (upper[chosen] * w[:, None]).sum(0) / w.sum()
            lo[n] = (lower[chosen] * w[:, None]).sum(0) / w.sum()
            summary.update({
                "crops_used": len(chosen),
                "mean_quality": round(float(q_final[chosen].mean()), 3),
                "upper_colors": color.top_colors(up[n]),
                "lower_colors": color.top_colors(lo[n]),
            })
        else:
            summary.update({"crops_used": 0, "mean_quality": 0.0,
                            "upper_colors": [], "lower_colors": []})
        summary["accessories"] = accessories.get(tid, {})
        heap = sorted(strip_heap.get(tid, []), reverse=True)
        if heap:
            cv2.imwrite(str(strips_dir / f"{tid}.jpg"), np.hstack([c[2] for c in heap]))
        summaries.append(summary)

    np.savez_compressed(out_dir / "features.npz", track_ids=np.array(tids), gallery=gallery,
                        gallery_n=gallery_n, gallery_frames=gallery_frames,
                        gallery_upper=gallery_upper, gallery_lower=gallery_lower,
                        mean=mean, upper=up, lower=lo)
    (out_dir / "tracklets.json").write_text(json.dumps(summaries))
    (out_dir / "meta.json").write_text(json.dumps({
        "settings": cfg, "tracking": str(tracking_dir), "tracklets": len(tids),
        "crops_embedded": int(has_emb.sum()), "embedding_dim": 512,
        "frame_size": [W, H], "fps": fps,
        "tracklets_with_accessories": sum(1 for a in accessories.values() if a),
        "seconds": round(time.perf_counter() - start_clock, 2),
    }, indent=2))
    if progress:
        progress(1.0)
    return out_dir
