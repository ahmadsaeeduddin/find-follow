"""Crop quality: which crops of a tracklet are worth describing.

A tracklet can have hundreds of boxes. Many are poor: half hidden behind someone, cut off
by the frame edge, tiny, or blurred by motion. Describing a person from bad crops gives a
bad description, so each crop gets a quality score in [0, 1] and only the best are used.

Parts of the score:
- size:      taller boxes have more detail (full marks at 128 px tall)
- detector:  the detector's own confidence
- occlusion: how much of the box is covered by *other* people's boxes
- aspect:    a standing person is ~1.5-4.5x taller than wide; other shapes are usually
             truncated or two people merged into one box
- edge:      boxes touching the frame edge are usually cut off
- shape:     a box much taller or wider than the same tracklet's boxes around it is
             usually two people merged into one box (vtest #3 at frame 156: 112 px tall
             while the person is ~81 px). Its crop describes two people, so it is penalised.
- sharpness: variance of the Laplacian (edge strength); low = motion blur or out of focus
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd


def occlusion(tracks: pd.DataFrame) -> np.ndarray:
    """For each row: the largest fraction of its box covered by another box in the same frame."""
    out = np.zeros(len(tracks))
    boxes_all = tracks[["x1", "y1", "x2", "y2"]].to_numpy()
    for idx in tracks.groupby("frame").indices.values():
        if len(idx) < 2:
            continue
        b = boxes_all[idx]
        x1 = np.maximum(b[:, None, 0], b[None, :, 0])
        y1 = np.maximum(b[:, None, 1], b[None, :, 1])
        x2 = np.minimum(b[:, None, 2], b[None, :, 2])
        y2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        ioa = inter / np.maximum(area[:, None], 1e-6)   # covered fraction of row i by box j
        np.fill_diagonal(ioa, 0.0)
        out[idx] = ioa.max(axis=1)
    return out


def shape_consistency(tracks: pd.DataFrame, window: int = 31) -> np.ndarray:
    """1 for a normal box; lower when the box is unlike its tracklet's boxes around it.

    Compared with a rolling median (not the tracklet's overall median), because a person
    walking towards the camera grows steadily; a merge is a sudden jump.
    Expects `tracks` sorted by track_id, then frame.
    """
    sizes = pd.DataFrame({"track_id": tracks.track_id,
                          "h": (tracks.y2 - tracks.y1).clip(lower=1),
                          "w": (tracks.x2 - tracks.x1).clip(lower=1)}, index=tracks.index)

    def rolling_median(s: pd.Series) -> pd.Series:
        return s.rolling(window, center=True, min_periods=1).median()

    g = sizes.groupby("track_id")
    rh = sizes.h / g.h.transform(rolling_median)
    rw = sizes.w / g.w.transform(rolling_median)
    merged = (rh > 1.2) | (rw > 1.35)
    truncated = rh < 0.8
    return np.where(merged, 0.3, np.where(truncated, 0.6, 1.0))


def geometric_parts(tracks: pd.DataFrame, width: int, height: int) -> pd.DataFrame:
    """Quality parts that need only the boxes (no pixels)."""
    w = (tracks.x2 - tracks.x1).clip(lower=1)
    h = (tracks.y2 - tracks.y1).clip(lower=1)
    aspect = h / w
    margin = 2
    at_edge = ((tracks.x1 <= margin) | (tracks.y1 <= margin)
               | (tracks.x2 >= width - margin) | (tracks.y2 >= height - margin))
    return pd.DataFrame({
        "q_size": (h / 128.0).clip(0, 1),
        "q_det": tracks.score.clip(0, 1),
        "q_occ": 1.0 - pd.Series(occlusion(tracks), index=tracks.index).clip(0, 1),
        "q_aspect": np.where((aspect >= 1.5) & (aspect <= 4.5), 1.0, 0.6),
        "q_edge": np.where(at_edge, 0.6, 1.0),
        "q_shape": shape_consistency(tracks),
    }, index=tracks.index)


def geometric_quality(parts: pd.DataFrame) -> pd.Series:
    """Used to pre-select candidate crops before reading any pixels."""
    return (parts.q_occ * parts.q_aspect * parts.q_edge * parts.q_shape
            * (0.5 * parts.q_size + 0.5 * parts.q_det))


def sharpness(crop_bgr: np.ndarray) -> float:
    """0..1 from the variance of the Laplacian, measured at a fixed size so scale is fair."""
    gray = cv2.cvtColor(cv2.resize(crop_bgr, (64, 128)), cv2.COLOR_BGR2GRAY)
    var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(np.clip((np.log10(var + 1.0) - 1.0) / 2.0, 0.0, 1.0))  # 10 -> 0, 1000 -> 1


def final_quality(row_parts: pd.Series, sharp: float) -> float:
    p = row_parts
    return float(p.q_occ * p.q_aspect * p.q_edge * p.q_shape
                 * (0.4 * p.q_size + 0.3 * p.q_det + 0.3 * sharp))
