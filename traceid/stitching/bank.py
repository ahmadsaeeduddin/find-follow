"""Everything the describe stage produced, indexed by track id, ready for linking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class TrackletBank:
    """Galleries, colours and summaries of every tracklet in one video.

    centering: subtract the video's mean embedding before comparing. OSNet features are all
    >= 0, so any two people already look ~70% similar; the shared part ("a person, seen by
    this camera, in this light") hides the part that differs between people. Removing the
    mean spreads similarities out again. This is a classic fix when a ReID model meets a new
    camera (domain shift), and it costs nothing.
    """

    def __init__(self, reid_dir: str | Path, centering: bool = False):
        reid_dir = Path(reid_dir)
        meta = json.loads((reid_dir / "meta.json").read_text())
        self.frame_size = tuple(meta["frame_size"])
        self.fps = meta["fps"]
        f = np.load(reid_dir / "features.npz")
        self.tids = [int(t) for t in f["track_ids"]]
        self.index = {t: i for i, t in enumerate(self.tids)}
        self._gallery_n = f["gallery_n"]
        raw = f["gallery"].astype(np.float32)
        self.upper, self.lower = f["upper"], f["lower"]
        self.gallery_frames = f["gallery_frames"] if "gallery_frames" in f.files else None
        self.gallery_upper = f["gallery_upper"] if "gallery_upper" in f.files else None
        self.gallery_lower = f["gallery_lower"] if "gallery_lower" in f.files else None
        self.summary = {s["track_id"]: s for s in json.loads(
            (reid_dir / "tracklets.json").read_text())}

        valid = np.arange(raw.shape[1])[None, :] < self._gallery_n[:, None]
        self.mean_embedding = (raw[valid].mean(0) if valid.any()
                               else np.zeros(raw.shape[2], dtype=np.float32))
        self.raw_gallery = raw
        self.centered_gallery = _normalize(raw - self.mean_embedding) * valid[..., None]
        self.centered = centering
        self._gallery = self.centered_gallery if centering else raw

    def gallery(self, tid: int, centered: bool | None = None) -> np.ndarray:
        i = self.index[tid]
        g = self._gallery if centered is None else (
            self.centered_gallery if centered else self.raw_gallery)
        return g[i, : self._gallery_n[i]]

    def weight(self, tid: int) -> float:
        return float(max(self.summary[tid].get("crops_used", 0), 1))

    def colors_of(self, tids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Crop-count-weighted colour histograms of a group of tracklets."""
        w = np.array([self.weight(t) for t in tids])
        idx = [self.index[t] for t in tids]
        up = (self.upper[idx] * w[:, None]).sum(0) / w.sum()
        lo = (self.lower[idx] * w[:, None]).sum(0) / w.sum()
        return up, lo

    def gallery_of(self, tids: list[int]) -> np.ndarray:
        parts = [g for g in (self.gallery(t) for t in tids) if len(g)]
        return np.vstack(parts) if parts else np.zeros((0, self.raw_gallery.shape[2]),
                                                       dtype=np.float32)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
