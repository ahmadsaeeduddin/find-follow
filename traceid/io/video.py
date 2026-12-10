"""Video reading with frame stride and batching.

Things that bite in practice (worth knowing before trusting any timestamp):

- **Phone videos are often variable frame rate (VFR).** `CAP_PROP_FPS` is then only an
  average, and `frame_index / fps` drifts from the real time. We record each frame's own
  timestamp (`CAP_PROP_POS_MSEC`) instead of computing it.
- **`CAP_PROP_FRAME_COUNT` is an estimate** read from the container header. It can be
  wrong by a few frames, so never index arrays by it; count frames as you read.
- **Rotation.** Phones store portrait video as landscape + a rotation flag. OpenCV 4.5+
  applies it automatically (`CAP_PROP_ORIENTATION_AUTO`), so width/height below are
  taken from the first decoded frame, not the header.
- **Frame stride.** Skipped frames are `grab()`-bed (advanced) but not converted to
  images, which is cheaper than full decoding into numpy arrays.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float               # container's average FPS (approximate for VFR video)
    frame_count_estimate: int

    @property
    def duration_estimate_s(self) -> float:
        return self.frame_count_estimate / self.fps if self.fps > 0 else 0.0


@dataclass
class FrameBatch:
    frame_indices: list[int]  # index in the full video (0-based), not in the strided sequence
    times_s: list[float]      # each frame's own timestamp in seconds
    images: list[np.ndarray]  # BGR uint8, H x W x 3


class VideoReader:
    """Sequential reader. Use as a context manager.

    >>> with VideoReader("data/raw/v01.mp4", stride=2) as reader:
    ...     for batch in reader.batches(32):
    ...         ...
    """

    def __init__(self, path: str | Path, stride: int = 1):
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.stride = stride
        self._cap: cv2.VideoCapture | None = None
        self.info = self._probe()

    def _probe(self) -> VideoInfo:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise OSError(f"OpenCV could not open {self.path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"No frames could be decoded from {self.path}")
            h, w = frame.shape[:2]
        finally:
            cap.release()
        return VideoInfo(str(self.path), w, h, fps, count)

    def __enter__(self) -> VideoReader:
        self._cap = cv2.VideoCapture(str(self.path))
        return self

    def __exit__(self, *exc) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def frames(self, only: set[int] | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (frame_index, time_s, image) for every `stride`-th frame.

        With `only`, yield just those frame indices (other frames are skipped cheaply), and
        stop after the last one.
        """
        if self._cap is None:
            raise RuntimeError("Use VideoReader as a context manager: `with VideoReader(...)`")
        cap = self._cap
        last = max(only) if only else None
        index = 0
        while True:
            if last is not None and index > last:
                break
            if not cap.grab():
                break
            wanted = (index in only) if only is not None else (index % self.stride == 0)
            if wanted:
                # POS_MSEC after grab() is the timestamp of the grabbed frame.
                time_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                ok, image = cap.retrieve()
                if not ok:
                    break
                yield index, time_s, image
            index += 1

    def batches(self, batch_size: int) -> Iterator[FrameBatch]:
        """Group `frames()` into batches for the GPU."""
        batch = FrameBatch([], [], [])
        for index, time_s, image in self.frames():
            batch.frame_indices.append(index)
            batch.times_s.append(time_s)
            batch.images.append(image)
            if len(batch.images) == batch_size:
                yield batch
                batch = FrameBatch([], [], [])
        if batch.images:
            yield batch
