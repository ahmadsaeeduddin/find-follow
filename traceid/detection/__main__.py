"""Run person detection on a video from the command line.

    uv run python -m traceid.detection --video data/raw/v01.mp4 --render

Prints a summary and, with --render, writes a video with all boxes drawn
(red = low score, green = high score) next to the cached detections.
"""

from __future__ import annotations

import argparse
import json

from traceid.detection.detector import PersonDetector
from traceid.detection.run import load_detections, run_detection
from traceid.viz.draw import render_detections


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--model", default="yolov8m", help="yolov8n/s/m/l/x, yolo11m, rtdetr-l, ...")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--render", action="store_true", help="write detections.mp4 with boxes drawn")
    p.add_argument("--render-min-score", type=float, default=0.25)
    p.add_argument("--force", action="store_true", help="ignore the cache and re-run")
    args = p.parse_args()

    detector = PersonDetector(args.model, args.imgsz, args.conf, args.iou)
    out_dir = run_detection(args.video, detector, args.stride, args.batch, force=args.force)

    meta = json.loads((out_dir / "meta.json").read_text())
    df = load_detections(out_dir)
    per_frame = df.groupby("frame").size().reindex(
        range(0, meta["video"]["frame_count_estimate"], args.stride), fill_value=0)
    heights = df.y2 - df.y1

    print(f"\nOutput:      {out_dir}")
    print(f"Frames:      {meta['frames_processed']}   speed: {meta['fps']} frames/s")
    print(f"Boxes:       {len(df)}   per frame: mean {per_frame.mean():.1f}, "
          f"max {per_frame.max()}, frames with none: {(per_frame == 0).sum()}")
    print("Score:       " + "  ".join(f"p{q}={df.score.quantile(q / 100):.2f}"
                                       for q in (10, 25, 50, 75, 90)))
    for t in (0.1, 0.25, 0.5):
        print(f"  score >= {t:<4}: {(df.score >= t).sum():>7} boxes")
    print("Box height:  " + "  ".join(f"p{q}={heights.quantile(q / 100):.0f}px"
                                       for q in (10, 50, 90)))

    if args.render:
        shown = load_detections(out_dir, min_score=args.render_min_score)
        path = render_detections(args.video, shown, out_dir / "detections.mp4", args.stride)
        print(f"Rendered:    {path}  (boxes with score >= {args.render_min_score})")


if __name__ == "__main__":
    main()
