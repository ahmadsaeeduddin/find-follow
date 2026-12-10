"""Cut tracklets wherever the tracker bridged a long hole (journal E007).

A tracker keeps a lost track for `track_buffer` frames. If a box then appears where the
lost track was predicted to be, the tracker gives it the old number. That is a linking
decision made from box overlap alone, with no appearance, and it goes wrong when two
people cross behind something: on vtest, #27 was hidden for 17 frames and came back on a
different man, while the real person reappeared as #42. The linker cannot see or undo a
mistake made inside a tracklet, and here it was worse: #42 now overlapped #27 in time,
so the rule "one person can't be in two places" ruled the real continuation out.

The fix: wherever a tracklet has a hole longer than `max_gap_s`, cut it in two. The
tracker's blind guess becomes a link decision, made with appearance, colour, time and
movement. Short holes (a missed detection or two) are left alone, since those guesses
are almost always right and cutting them only creates work for the linker.

The first piece keeps the old number; each later piece gets a new number above every
existing one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from traceid.cache import stage_dir, stage_key, video_fingerprint

DEFAULTS = {"max_gap_s": 1.0}  # 0 turns splitting off


def split_at_gaps(tracks: pd.DataFrame, max_gap_frames: int) -> tuple[pd.DataFrame, list[dict]]:
    """Cut every tracklet where consecutive frames are more than `max_gap_frames` apart.

    Returns the new tracks and one record per cut:
    {"track_id": original id, "new_id": id of the piece after the cut,
     "last_frame": last frame before the hole, "next_frame": first frame after it}.
    """
    if max_gap_frames <= 0 or tracks.empty:
        return tracks.copy(), []
    tracks = tracks.sort_values(["track_id", "frame"]).reset_index(drop=True)
    ids = tracks.track_id.to_numpy().copy()
    frames = tracks.frame.to_numpy()
    next_id = int(ids.max()) + 1
    cuts: list[dict] = []

    for tid, idx in tracks.groupby("track_id").indices.items():
        f = frames[idx]
        holes = np.flatnonzero(np.diff(f) > max_gap_frames)  # a hole after these positions
        bounds = np.concatenate([[0], holes + 1, [len(idx)]])
        for a, b in zip(bounds[1:-1], bounds[2:], strict=True):  # every piece but the first
            ids[idx[a:b]] = next_id
            cuts.append({"track_id": int(tid), "new_id": next_id,
                         "last_frame": int(f[a - 1]), "next_frame": int(f[a])})
            next_id += 1

    out = tracks.assign(track_id=ids).sort_values(["frame", "track_id"]).reset_index(drop=True)
    return out, cuts


def split_tracklets(
    video: str | Path,
    tracking_dir: str | Path,
    settings: dict | None = None,
    cache_root: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Cut the tracker's tracklets at long holes. Returns a folder shaped like the
    tracking stage's (tracks.parquet + meta.json), or `tracking_dir` itself when off."""
    cfg = {k: (settings or {}).get(k, v) for k, v in DEFAULTS.items()}
    tracking_dir = Path(tracking_dir)
    if not cfg["max_gap_s"] or cfg["max_gap_s"] <= 0:
        return tracking_dir

    key = stage_key("split", cfg, video_fingerprint(video),
                    inputs={"tracking": tracking_dir.name})
    out_dir = stage_dir(video, "split", key, cache_root)
    if (out_dir / "tracks.parquet").exists() and not force:
        return out_dir

    tracks = pd.read_parquet(tracking_dir / "tracks.parquet")
    trk_meta = json.loads((tracking_dir / "meta.json").read_text())
    det_meta = json.loads((Path(trk_meta["detection"]) / "meta.json").read_text())
    fps = det_meta["video"]["fps"] or 30.0
    stride = det_meta["settings"]["stride"]
    # holes are measured in real frames; never cut a normal step between processed frames
    max_gap_frames = max(stride, int(round(cfg["max_gap_s"] * fps)))

    out, cuts = split_at_gaps(tracks, max_gap_frames)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "tracks.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps({
        **trk_meta,  # tracker, its settings, detection folder: unchanged
        "split": {**cfg, "max_gap_frames": max_gap_frames, "cuts": cuts,
                  "tracks_before": int(tracks.track_id.nunique()), "from": str(tracking_dir)},
        "tracks": int(out.track_id.nunique()) if len(out) else 0, "rows": len(out),
    }, indent=2))
    return out_dir
