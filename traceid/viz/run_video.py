"""Burn a run's result into a video file: each person's boxes, names, track numbers and
confidence, as the lab shows them.

The lab normally draws boxes live in the browser over the one shared video, so no video
is saved per run. This makes a file on request, to share or keep with a journal entry.

Frames are drawn with OpenCV and piped as raw pixels into ffmpeg, which encodes H.264:
OpenCV's own writer only offers codecs (mp4v) that browsers and most players won't play.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from traceid.io.video import VideoReader

GREY = (145, 156, 160)  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def _ascii(text: str) -> str:
    """OpenCV's built-in fonts only draw ASCII."""
    return text.encode("ascii", "replace").decode()


def _label(image: np.ndarray, text: str, x: int, y: int, bg, scale: float = 0.45) -> None:
    """Text on a filled tag above (x, y), kept inside the frame."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x = int(min(max(x, 0), image.shape[1] - w - 6))
    top = y - h - base - 4
    if top < 0:  # no room above the box: put the tag inside it
        top = y
    cv2.rectangle(image, (x, top), (x + w + 6, top + h + base + 4), bg, -1)
    light = sum(bg) / 3 > 140
    cv2.putText(image, text, (x + 3, top + h + 2), FONT, scale,
                (20, 20, 20) if light else (240, 240, 240), 1, cv2.LINE_AA)


def _panel(image: np.ndarray, lines: list[tuple[str, tuple | None]]) -> None:
    """Semi-transparent box in the top-left corner: one line per entry, with a colour chip."""
    scale, step = 0.45, 18
    width = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in lines) + 34
    height = step * len(lines) + 8
    overlay = image.copy()
    cv2.rectangle(overlay, (6, 6), (6 + width, 6 + height), (24, 22, 20), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, dst=image)
    for i, (text, chip) in enumerate(lines):
        y = 6 + step * (i + 1)
        if chip is not None:
            cv2.rectangle(image, (14, y - 10), (24, y), chip, -1)
        cv2.putText(image, text, (30 if chip is not None else 14, y), FONT, scale,
                    (235, 231, 221), 1, cv2.LINE_AA)


def render_run(
    video: str | Path,
    tracks: dict[int, list[list[float]]],
    people: list[dict],
    out_path: str | Path,
    ffmpeg: str,
    others: bool = False,
    title: str = "",
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Write `out_path` (H.264 mp4).

    tracks: frame -> [[track_id, x1, y1, x2, y2, score], ...]
    people: [{"name", "color" (hex), "members": {track_id: confidence}}]
    others: also draw every other tracked person, thin and grey.
    """
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.stem + ".part.mp4")  # never serve a half-written file
    owner = {int(tid): (i, conf) for i, p in enumerate(people)
             for tid, conf in p["members"].items()}

    with VideoReader(video) as reader:
        info = reader.info
        fps = info.fps or 30.0
        total = max(info.frame_count_estimate, 1)
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{info.width}x{info.height}", "-r", f"{fps:.6f}", "-i", "-",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(tmp)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for frame, t, image in reader.frames():
                seen: dict[int, str] = {}
                for tid, x1, y1, x2, y2, *_ in tracks.get(frame, []):
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    own = owner.get(int(tid))
                    if own:
                        i, conf = own
                        color = hex_to_bgr(people[i]["color"])
                        cv2.rectangle(image, p1, p2, color, 2)
                        _label(image, _ascii(f"{people[i]['name']} #{int(tid)} {conf:.0%}"),
                               p1[0], p1[1], color)
                        seen[i] = f"#{int(tid)} ({conf:.0%})"
                    elif others:
                        cv2.rectangle(image, p1, p2, GREY, 1)
                        cv2.putText(image, f"#{int(tid)}", (p1[0], max(p1[1] - 4, 10)), FONT,
                                    0.38, GREY, 1, cv2.LINE_AA)
                minutes, seconds = divmod(t, 60)
                lines = [(_ascii(f"{title}  frame {frame}  {int(minutes):02d}:{seconds:04.1f}"
                                 .strip()), None)]
                lines += [(_ascii(f"{p['name']}: {seen.get(i, 'not seen')}"),
                           hex_to_bgr(p["color"])) for i, p in enumerate(people)]
                _panel(image, lines)
                proc.stdin.write(np.ascontiguousarray(image).tobytes())
                if progress and frame % 25 == 0:
                    progress(min(frame / total, 0.99))
            proc.stdin.close()
            err = proc.stderr.read().decode(errors="replace")
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {err[-500:]}")
        except BaseException:
            proc.kill()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(out_path)
    return out_path
