"""An OSNet embedding for every detection, so the tracker itself can use appearance.

ByteTrack links boxes frame to frame by overlap only. BoT-SORT can also compare how the
person looks, which helps when two people cross and their boxes overlap. Ultralytics'
BoT-SORT accepts per-detection features (`feats=`), so we compute them once and cache them.

Features are centred on the video's mean and re-normalised (see stitching/bank.py for why).
BoT-SORT only trusts appearance when cosine similarity is >= 2 * appearance_thresh - 1
(0.6 with the default 0.8). Raw OSNet features of *different* people often reach 0.6, so
without centring that gate would let almost everyone through.

Output (cache/<video>/detfeat/<key>/):
    feats.npy   float16 [n_detections, 512], row i = row i of detections.parquet
                (zeros for detections below min_score, which the tracker ignores anyway)
    meta.json
"""

from __future__ import annotations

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
from traceid.reid.osnet import INPUT_SIZE, Embedder

DEFAULTS = {"model": "osnet_ain_x1_0", "min_score": 0.1, "center": True}
BATCH = 128


def embed_detections(video: str | Path, detection_dir: str | Path,
                     settings: dict | None = None, cache_root: str | Path | None = None,
                     force: bool = False,
                     progress: Callable[[float], None] | None = None) -> Path:
    cfg = {**DEFAULTS, **(settings or {})}
    detection_dir = Path(detection_dir)
    key = stage_key("detfeat", cfg, video_fingerprint(video),
                    inputs={"detection": detection_dir.name})
    out_dir = stage_dir(video, "detfeat", key, cache_root)
    if (out_dir / "feats.npy").exists() and not force:
        return out_dir
    start = time.perf_counter()

    dets = pd.read_parquet(detection_dir / "detections.parquet").reset_index(drop=True)
    keep = dets[dets.score >= cfg["min_score"]]
    rows_by_frame: dict[int, list[int]] = defaultdict(list)
    for i, f in zip(keep.index, keep.frame, strict=True):
        rows_by_frame[int(f)].append(int(i))
    boxes = dets[["x1", "y1", "x2", "y2"]].to_numpy()

    embedder = Embedder(cfg["model"])
    feats = np.zeros((len(dets), 512), dtype=np.float32)
    pending_rows: list[int] = []
    pending: list[np.ndarray] = []

    def flush():
        if pending_rows:
            feats[pending_rows] = embedder(pending).numpy()
            pending_rows.clear()
            pending.clear()

    done = 0
    with VideoReader(video) as reader:
        H, W = reader.info.height, reader.info.width  # noqa: N806
        for frame, _t, image in reader.frames(only=set(rows_by_frame)):
            for i in rows_by_frame.get(frame, []):
                x1, y1, x2, y2 = boxes[i]
                x1, y1 = int(np.clip(x1, 0, W - 2)), int(np.clip(y1, 0, H - 2))
                x2, y2 = int(np.clip(x2, x1 + 2, W)), int(np.clip(y2, y1 + 2, H))
                crop = cv2.resize(image[y1:y2, x1:x2], (INPUT_SIZE[1], INPUT_SIZE[0]))
                pending_rows.append(i)
                pending.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if len(pending_rows) >= BATCH:
                    flush()
            done += 1
            if progress and done % 20 == 0:
                progress(done / max(len(rows_by_frame), 1))
    flush()

    used = np.zeros(len(dets), dtype=bool)
    used[keep.index.to_numpy()] = True
    if cfg["center"] and used.any():
        centred = feats[used] - feats[used].mean(0)
        feats[used] = centred / np.maximum(np.linalg.norm(centred, axis=1, keepdims=True), 1e-9)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "feats.npy", feats.astype(np.float16))
    (out_dir / "meta.json").write_text(json.dumps({
        "settings": cfg, "detection": str(detection_dir), "embedded": int(used.sum()),
        "seconds": round(time.perf_counter() - start, 2)}, indent=2))
    if progress:
        progress(1.0)
    return out_dir
