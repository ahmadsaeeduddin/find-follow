"""Draw detections on video so you can see what the detector actually found."""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from traceid.io.video import VideoReader


def score_color(score: float) -> tuple[int, int, int]:
    """BGR colour from red (low score) to green (high score)."""
    s = max(0.0, min(1.0, score))
    return (0, int(255 * s), int(255 * (1 - s)))


def render_detections(video: str | Path, detections: pd.DataFrame, out_path: str | Path,
                      stride: int = 1) -> Path:
    """Write a video of the processed frames with every box and its score drawn on it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_frame = {f: g for f, g in detections.groupby("frame")}

    with VideoReader(video, stride=stride) as reader:
        info = reader.info
        fps = (info.fps or 30.0) / stride
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (info.width, info.height))
        total = info.frame_count_estimate // stride or None
        for frame, t, image in tqdm(reader.frames(), total=total, unit="frame", desc="render"):
            boxes = by_frame.get(frame)
            n = 0 if boxes is None else len(boxes)
            if boxes is not None:
                for b in boxes.itertuples():
                    color = score_color(b.score)
                    p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
                    cv2.rectangle(image, p1, p2, color, 2)
                    cv2.putText(image, f"{b.score:.2f}", (p1[0], max(p1[1] - 5, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            cv2.putText(image, f"frame {frame}  t={t:.2f}s  boxes={n}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(image)
        writer.release()
    return out_path
