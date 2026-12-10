"""How well was one person followed? Compare a run's answer with hand-made ground truth.

Ground truth is stored as boxes per frame (not track ids), so it stays valid when the
detector or tracker changes and every track id changes with it.

Two views of the same answer, because they reward different things:

| metric        | counts                         | a 10 s wrong tracklet costs        |
|---------------|--------------------------------|------------------------------------|
| IDF1          | frames (box IoU >= 0.5)        | 10 s worth of frames               |
| precision     | correct frames / frames shown  | "how much of what I see is right"  |
| coverage      | correct frames / true frames   | "how much of the person I found"   |
| wrong links   | tracklets, whatever their size | 1                                  |

IDF1 = 2·IDTP / (2·IDTP + IDFP + IDFN) (Ristani et al., 2016), here for one identity.
A short wrong tracklet barely moves IDF1 but is still a mistake a reviewer must catch,
which is why the tracklet count is reported too.
"""

from __future__ import annotations

import numpy as np


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def box_inside(inner, outer) -> float:
    """Fraction of `inner` that lies inside `outer`."""
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return float(inter / area) if area > 0 else 0.0


def segments(frames, max_gap: int = 2) -> list[list[int]]:
    """Sorted frame numbers -> [[start, end], ...] runs (gaps up to max_gap are bridged)."""
    frames = np.sort(np.asarray(list(frames), dtype=int))
    if not len(frames):
        return []
    breaks = np.flatnonzero(np.diff(frames) > max_gap)
    starts = np.r_[frames[0], frames[breaks + 1]]
    ends = np.r_[frames[breaks], frames[-1]]
    return [[int(s), int(e)] for s, e in zip(starts, ends, strict=True)]


def track_boxes(tracks_compact: dict) -> dict[int, dict[int, list[float]]]:
    """result.json's {frame: [[tid, x1, y1, x2, y2, score], ...]} -> {tid: {frame: box}}."""
    out: dict[int, dict[int, list[float]]] = {}
    for frame, rows in tracks_compact.items():
        for tid, x1, y1, x2, y2, *_ in rows:
            out.setdefault(int(tid), {})[int(frame)] = [x1, y1, x2, y2]
    return out


def match_person(people: list[dict], frame: int, box) -> dict | None:
    """The labelled person under a drawn box (same rule as the lab's box matching)."""
    best, best_score = None, -1.0
    for df in (0, 1, -1, 2, -2, 3, -3):
        for p in people:
            gt = p["boxes"].get(frame + df)
            if gt is None:
                continue
            iou, inside = box_iou(box, gt), box_inside(box, gt)
            if (iou >= 0.45 or inside >= 0.6) and iou + inside > best_score:
                best, best_score = p, iou + inside
        if best is not None:
            return best
    return None


def tracklet_owners(boxes_by_tid: dict[int, dict[int, list[float]]], people: list[dict],
                    min_fraction: float = 0.6, iou_thr: float = 0.5) -> dict[int, str]:
    """Which labelled person each tracklet belongs to (if >= min_fraction of its frames
    match that person's true box)."""
    owners: dict[int, str] = {}
    for tid, boxes in boxes_by_tid.items():
        for p in people:
            hits = sum(1 for f, b in boxes.items()
                       if f in p["boxes"] and box_iou(b, p["boxes"][f]) >= iou_thr)
            if hits >= min_fraction * len(boxes):
                owners[tid] = p["id"]
                break
    return owners


def identity_scores(member_boxes: dict[int, dict[int, list[float]]],
                    truth: dict[int, list[float]], fps: float,
                    iou_thr: float = 0.5) -> dict:
    """Score one identity. member_boxes: {tid: {frame: box}} of the tracklets it linked."""
    pred: dict[int, list[float]] = {}
    for boxes in member_boxes.values():
        pred.update(boxes)
    correct = {f for f, b in pred.items() if f in truth and box_iou(b, truth[f]) >= iou_thr}
    tp, fp, fn = len(correct), len(pred) - len(correct), len(truth) - len(correct)

    wrong, right = [], []
    for tid, boxes in member_boxes.items():
        ok = sum(1 for f in boxes if f in correct)
        (right if ok >= 0.5 * len(boxes) else wrong).append(tid)
    missed = [f for f in truth if f not in correct]

    return {
        "idf1": round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else 0.0,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
        "coverage": round(tp / (tp + fn), 3) if tp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "correct_tracklets": sorted(right),
        "wrong_tracklets": sorted(wrong),
        "wrong_seconds": round(sum(len(member_boxes[t]) for t in wrong) / fps, 1),
        "missed_seconds": round(len(missed) / fps, 1),
        "missed_segments": segments(missed),
        "truth_segments": segments(truth),
    }
