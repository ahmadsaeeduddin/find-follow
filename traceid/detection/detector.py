"""Person detector: a thin wrapper around Ultralytics YOLO / RT-DETR.

Output format for every frame: a float32 array of shape (N, 5) = x1, y1, x2, y2, score,
in pixel coordinates of the original frame. Every later stage depends only on this
format, not on Ultralytics, so the detector can be swapped freely.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

WEIGHTS_DIR = Path("weights")
PERSON_CLASS = 0  # COCO class id for "person"


class PersonDetector:
    def __init__(
        self,
        model: str = "yolov8m",
        imgsz: int = 640,
        conf: float = 0.05,   # low on purpose: keep weak boxes, filter later (see docs)
        iou: float = 0.7,     # NMS overlap; lower values delete partly hidden people
        device: str | None = None,
    ):
        from ultralytics import RTDETR, YOLO

        WEIGHTS_DIR.mkdir(exist_ok=True)
        weights = WEIGHTS_DIR / f"{model}.pt"
        model_cls = RTDETR if model.startswith("rtdetr") else YOLO
        self.model = model_cls(str(weights))

        self.name = model
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.half = self.device.startswith("cuda")  # fp16 on GPU: ~2x faster, same boxes

    def settings(self) -> dict:
        """Everything that changes the detector's output. Used for the cache key."""
        import ultralytics

        return {
            "model": self.name,
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "half": self.half,
            "ultralytics": ultralytics.__version__,
        }

    def __call__(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """Detect people in a batch of BGR frames. Returns one (N, 5) array per frame."""
        results = self.model.predict(
            images,
            classes=[PERSON_CLASS],
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            quantize="fp16" if self.half else None,
            verbose=False,
        )
        out = []
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()[:, None]
            out.append(np.hstack([boxes, scores]).astype(np.float32))
        return out
