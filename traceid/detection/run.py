"""Run the detector over a whole video and cache the result.

Output: <cache>/<video>/detection/<key>/detections.parquet  with one row per box:
    frame, time_s, x1, y1, x2, y2, score
plus meta.json (video info, settings, speed).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from traceid.cache import stage_dir, stage_key, video_fingerprint
from traceid.detection.detector import PersonDetector
from traceid.io.video import VideoReader

COLUMNS = ["frame", "time_s", "x1", "y1", "x2", "y2", "score"]


def run_detection(
    video: str | Path,
    detector: PersonDetector,
    stride: int = 1,
    batch_size: int = 16,
    cache_root: str | Path | None = None,
    force: bool = False,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Detect people in every `stride`-th frame. Returns the output folder.

    If the same video was already processed with the same settings, the cached result
    is returned without running the detector again (unless `force=True`).
    """
    settings = {**detector.settings(), "stride": stride}  # batch_size only changes speed
    key = stage_key("detection", settings, video_fingerprint(video))
    out_dir = stage_dir(video, "detection", key, cache_root)
    if (out_dir / "detections.parquet").exists() and not force:
        print(f"Cached: {out_dir}")
        return out_dir

    rows = []
    n_frames = 0
    start = time.perf_counter()
    with VideoReader(video, stride=stride) as reader:
        total = reader.info.frame_count_estimate // stride or None
        with tqdm(total=total, unit="frame", desc="detect") as bar:
            for batch in reader.batches(batch_size):
                for frame, t, dets in zip(batch.frame_indices, batch.times_s,
                                          detector(batch.images), strict=True):
                    rows.extend((frame, t, *d) for d in dets.tolist())
                n_frames += len(batch.images)
                bar.update(len(batch.images))
                if progress and total:
                    progress(min(n_frames / total, 1.0))
    elapsed = time.perf_counter() - start

    df = pd.DataFrame(rows, columns=COLUMNS).astype(
        {"frame": "int32", "x1": "float32", "y1": "float32", "x2": "float32",
         "y2": "float32", "score": "float32"}
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "detections.parquet", index=False)
    meta = {
        "video": vars(reader.info),
        "settings": settings,
        "frames_processed": n_frames,
        "detections": len(df),
        "seconds": round(elapsed, 2),
        "fps": round(n_frames / elapsed, 1) if elapsed else None,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def load_detections(out_dir: str | Path, min_score: float = 0.0,
                    min_height: float = 0.0) -> pd.DataFrame:
    """Load cached detections, optionally filtered. Filtering here is free: no re-run."""
    df = pd.read_parquet(Path(out_dir) / "detections.parquet")
    keep = (df.score >= min_score) & ((df.y2 - df.y1) >= min_height)
    return df[keep].reset_index(drop=True)
