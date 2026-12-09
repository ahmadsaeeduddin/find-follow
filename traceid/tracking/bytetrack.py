"""Baseline short-term tracker: Ultralytics' ByteTrack, fed from our cached detections.

This is the *off-the-shelf baseline* (experiment E001). Your own SORT goes in
`traceid/tracking/sort.py` with the same output format, so the two can be compared.

Output (tracks.parquet): one row per tracked box
    frame, time_s, track_id, x1, y1, x2, y2, score
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from traceid.cache import stage_dir, stage_key, video_fingerprint

DEFAULTS = {
    "track_high_thresh": 0.25,  # first association uses boxes above this
    "track_low_thresh": 0.1,    # second association uses boxes between low and high
    "new_track_thresh": 0.25,   # unmatched boxes above this start a new track
    "track_buffer": 30,         # frames a lost track is kept before it is removed
    "match_thresh": 0.8,        # max IoU distance (1 - IoU) for a match
    "fuse_score": True,
}


class _Dets:
    """Minimal stand-in for Ultralytics' Boxes: what BYTETracker.update() reads."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = np.zeros(len(conf), dtype=np.float32)

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> _Dets:
        return _Dets(self.xyxy[mask], self.conf[mask])


def run_bytetrack(
    video: str | Path,
    detection_dir: str | Path,
    settings: dict | None = None,
    cache_root: str | Path | None = None,
    force: bool = False,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Track people using the cached detections in `detection_dir`. Returns the output folder."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    cfg = {**DEFAULTS, **(settings or {})}
    detection_dir = Path(detection_dir)
    key = stage_key("tracking", {"tracker": "bytetrack", **cfg}, video_fingerprint(video),
                    inputs={"detection": detection_dir.name})
    out_dir = stage_dir(video, "tracking", key, cache_root)
    if (out_dir / "tracks.parquet").exists() and not force:
        return out_dir

    dets = pd.read_parquet(detection_dir / "detections.parquet")
    meta = json.loads((detection_dir / "meta.json").read_text())
    stride = meta["settings"]["stride"]
    fps = meta["video"]["fps"] or 30.0
    # Note: track_buffer counts *processed* frames, so with stride > 1 it covers more real time.
    tracker = BYTETracker(IterableSimpleNamespace(tracker_type="bytetrack", **cfg))

    by_frame = dict(tuple(dets.groupby("frame")))
    times = dets.groupby("frame").time_s.first().to_dict()
    frames = range(0, meta["video"]["frame_count_estimate"] + stride, stride)
    rows = []
    for i, frame in enumerate(frames):
        g = by_frame.get(frame)
        if g is None:
            d = _Dets(np.zeros((0, 4)), np.zeros(0))
        else:
            d = _Dets(g[["x1", "y1", "x2", "y2"]].to_numpy(), g.score.to_numpy())
        out = tracker.update(d)
        t = times.get(frame, frame / fps)
        for x1, y1, x2, y2, tid, score, *_ in out.tolist():
            rows.append((frame, t, int(tid), x1, y1, x2, y2, score))
        if progress and i % 50 == 0:
            progress(i / len(frames))

    df = pd.DataFrame(rows, columns=["frame", "time_s", "track_id", "x1", "y1", "x2", "y2",
                                     "score"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "tracks.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps({
        "tracker": "bytetrack", "settings": cfg, "detection": str(detection_dir),
        "tracks": int(df.track_id.nunique()) if len(df) else 0, "rows": len(df),
    }, indent=2))
    return out_dir
