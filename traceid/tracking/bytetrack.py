"""Short-term trackers from Ultralytics, fed from our cached detections.

| tracker      | links boxes frame to frame by                                          |
|--------------|------------------------------------------------------------------------|
| bytetrack    | overlap (IoU) with a Kalman prediction, in two passes (high, then low  |
|              | score boxes). The off-the-shelf baseline (experiment E001).            |
| botsort      | the same, with a Kalman state that models width and height separately  |
| botsort_reid | BoT-SORT + OSNet appearance: when boxes overlap enough                 |
|              | (IoU >= proximity_thresh), a good appearance match can win over overlap |

Why `fuse_score` matters (vtest #3 -> #27): with it on, the overlap is multiplied by the
detection score before matching. A person half hidden behind a sign gets a low score, so a
real overlap of 0.26 became ~0.13 and fell below the match threshold: a new ID was born.

Your own SORT goes in `traceid/tracking/sort.py` with the same output format (E002).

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

TRACKERS = ("bytetrack", "botsort", "botsort_reid")

DEFAULTS = {
    "track_high_thresh": 0.25,  # first association uses boxes above this
    "track_low_thresh": 0.1,    # second association uses boxes between low and high
    "new_track_thresh": 0.25,   # unmatched boxes above this start a new track
    "track_buffer": 30,         # frames a lost track is kept before it is removed
    "match_thresh": 0.8,        # max IoU distance (1 - IoU) for a match
    "fuse_score": True,         # multiply IoU by detection score before matching
}
BOTSORT_DEFAULTS = {
    "gmc_method": "none",       # camera-motion compensation; our test videos are static
    "proximity_thresh": 0.5,    # appearance is only used when IoU is at least this
    "appearance_thresh": 0.8,   # see traceid/reid/detections.py for what this gate means
}


class _Dets:
    """Minimal stand-in for Ultralytics' Boxes: what the trackers' update() reads."""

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


def run_tracker(
    video: str | Path,
    detection_dir: str | Path,
    settings: dict | None = None,
    feats_dir: str | Path | None = None,
    cache_root: str | Path | None = None,
    force: bool = False,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Track people using the cached detections in `detection_dir`. Returns the output folder.

    `settings["tracker"]` picks the tracker (default bytetrack). `botsort_reid` needs
    `feats_dir` from traceid.reid.detections.embed_detections.
    """
    from ultralytics.utils import IterableSimpleNamespace

    settings = dict(settings or {})
    name = settings.pop("tracker", "bytetrack")
    if name not in TRACKERS:
        raise ValueError(f"Unknown tracker {name!r}; choose one of {TRACKERS}")
    cfg = {k: settings.get(k, v) for k, v in DEFAULTS.items()}
    inputs = {"detection": Path(detection_dir).name}
    if name != "bytetrack":
        cfg.update({k: settings.get(k, v) for k, v in BOTSORT_DEFAULTS.items()})
    if name == "botsort_reid":
        if feats_dir is None:
            raise ValueError("botsort_reid needs per-detection features (feats_dir)")
        inputs["detfeat"] = Path(feats_dir).name

    detection_dir = Path(detection_dir)
    key = stage_key("tracking", {"tracker": name, **cfg}, video_fingerprint(video),
                    inputs=inputs)
    out_dir = stage_dir(video, "tracking", key, cache_root)
    if (out_dir / "tracks.parquet").exists() and not force:
        return out_dir

    dets = pd.read_parquet(detection_dir / "detections.parquet").reset_index(drop=True)
    meta = json.loads((detection_dir / "meta.json").read_text())
    stride = meta["settings"]["stride"]
    fps = meta["video"]["fps"] or 30.0
    feats = np.load(Path(feats_dir) / "feats.npy").astype(np.float32) if feats_dir else None

    if name == "bytetrack":
        from ultralytics.trackers.byte_tracker import BYTETracker
        tracker = BYTETracker(IterableSimpleNamespace(tracker_type="bytetrack", **cfg))
    else:
        from ultralytics.trackers.bot_sort import BOTSORT
        tracker = BOTSORT(IterableSimpleNamespace(
            tracker_type="botsort", with_reid=name == "botsort_reid", model="auto", **cfg))

    # Note: track_buffer counts *processed* frames, so with stride > 1 it covers more real time.
    by_frame = dict(tuple(dets.groupby("frame")))
    times = dets.groupby("frame").time_s.first().to_dict()
    frames = range(0, meta["video"]["frame_count_estimate"] + stride, stride)
    rows = []
    for i, frame in enumerate(frames):
        g = by_frame.get(frame)
        if g is None:
            d, f = _Dets(np.zeros((0, 4)), np.zeros(0)), None
        else:
            d = _Dets(g[["x1", "y1", "x2", "y2"]].to_numpy(), g.score.to_numpy())
            f = feats[g.index.to_numpy()] if feats is not None else None
        out = tracker.update(d, None, f) if f is not None else tracker.update(d)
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
        "tracker": name, "settings": cfg, "detection": str(detection_dir),
        "detfeat": str(feats_dir) if feats_dir else None,
        "tracks": int(df.track_id.nunique()) if len(df) else 0, "rows": len(df),
    }, indent=2))
    return out_dir


def run_bytetrack(video, detection_dir, settings=None, cache_root=None, force=False,
                  progress=None) -> Path:
    """The baseline (kept so earlier code and notes still work)."""
    return run_tracker(video, detection_dir, {**(settings or {}), "tracker": "bytetrack"},
                       cache_root=cache_root, force=force, progress=progress)
