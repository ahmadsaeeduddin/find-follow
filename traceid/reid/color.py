"""Clothing colour (cue 3): HSV colour histograms of the upper and lower body.

Why HSV and not RGB: in HSV, *hue* (which colour) is separated from *value* (how bright).
A red coat in sunlight and in shade has roughly the same hue but different brightness, so
hue is more stable under lighting changes than raw RGB.

The catch: hue is meaningless for dark or washed-out pixels (black, grey, white clothing,
which is very common). Those pixels go into separate "achromatic" bins instead of a hue bin.
Brown is also separated out: it is dark orange, and naming it "orange" would be wrong.

Bins (16): 12 hues (30 deg each) + brown + black + grey + white.
"""

from __future__ import annotations

import cv2
import numpy as np

HUE_NAMES = ["red", "orange", "yellow", "lime", "green", "teal",
             "cyan", "sky blue", "blue", "purple", "magenta", "pink"]
NAMES = HUE_NAMES + ["brown", "black", "grey", "white"]
N_BINS = len(NAMES)

# Display colours for the UI swatches (hex), one per bin.
SWATCHES = ["#d23c3c", "#e08a2e", "#e5cf3a", "#9bd13b", "#3fae52", "#2f9e8a",
            "#38c1d6", "#4a9be0", "#3a5fd0", "#8a4fd0", "#c94ac7", "#e87fae",
            "#7a5232", "#1c1c1c", "#8c8c8c", "#efefef"]

# Body regions as fractions of the box: skip the head, the feet and the box sides
# (which are mostly background).
UPPER = (0.18, 0.50)
LOWER = (0.52, 0.85)
SIDE_MARGIN = 0.2


def _region(crop_bgr: np.ndarray, y_range: tuple[float, float]) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    y0, y1 = int(h * y_range[0]), max(int(h * y_range[1]), int(h * y_range[0]) + 1)
    x0, x1 = int(w * SIDE_MARGIN), max(int(w * (1 - SIDE_MARGIN)), int(w * SIDE_MARGIN) + 1)
    return crop_bgr[y0:y1, x0:x1]


def color_histogram(region_bgr: np.ndarray) -> np.ndarray:
    """16-bin colour histogram (sums to 1) of an image region."""
    if region_bgr.size == 0:
        return np.full(N_BINS, 1.0 / N_BINS)
    hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    h = hsv[:, 0] * 2.0          # OpenCV stores hue as 0..179; convert to degrees 0..358
    s = hsv[:, 1] / 255.0
    v = hsv[:, 2] / 255.0

    bins = np.empty(len(h), dtype=np.int64)
    achromatic = (s < 0.25) | (v < 0.22)
    hue_bin = (((h + 15.0) % 360.0) // 30.0).astype(np.int64)  # bin 0 = red, centred on 0 deg
    brown = ~achromatic & (h >= 10) & (h < 45) & (v < 0.55)
    bins[:] = hue_bin
    bins[brown] = NAMES.index("brown")
    bins[achromatic & (v < 0.30)] = NAMES.index("black")
    bins[achromatic & (v >= 0.30) & (v <= 0.75)] = NAMES.index("grey")
    bins[achromatic & (v > 0.75)] = NAMES.index("white")

    hist = np.bincount(bins, minlength=N_BINS).astype(np.float64)
    return hist / max(hist.sum(), 1.0)


def body_colors(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(upper, lower) histograms for one person crop."""
    return color_histogram(_region(crop_bgr, UPPER)), color_histogram(_region(crop_bgr, LOWER))


def bhattacharyya(p: np.ndarray, q: np.ndarray) -> float:
    """Distance between two histograms: 0 = identical, 1 = no overlap at all."""
    bc = float(np.sum(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None))))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def top_colors(hist: np.ndarray, k: int = 3, min_frac: float = 0.08) -> list[dict]:
    """Readable summary, e.g. [{'name': 'red', 'frac': 0.61, 'hex': '#d23c3c'}, ...]."""
    order = np.argsort(hist)[::-1][:k]
    return [{"name": NAMES[i], "frac": round(float(hist[i]), 3), "hex": SWATCHES[i]}
            for i in order if hist[i] >= min_frac]
