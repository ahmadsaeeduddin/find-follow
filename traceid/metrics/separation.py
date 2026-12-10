"""Can a cue tell people apart? Compare its distances for same-person and different-person
pairs of tracklets in one video.

Labels for free, without annotating anything:
- different person: two tracklets on screen at the same time (one person cannot be in two
  places at once). Caveat: a tracker that duplicates a person breaks this, rarely.
- same person (within a tracklet): the early crops of a tracklet vs its late crops. Easy
  pairs (same minute, similar pose and light), so this is an *optimistic* view.
- same person (labelled): different tracklets you marked as one person in the lab. These
  are the pairs linking actually has to solve: across a gap, after an occlusion.

For each cue the result holds both histograms, the AUC (the chance that a random
same-person pair is closer than a random different-person pair: 0.5 = useless, 1 = perfect)
and the threshold that best separates them (max of TPR - FPR, Youden's J).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np

from traceid.stitching.bank import TrackletBank
from traceid.stitching.cues import appearance_distance, color_distance

BINS = np.linspace(0.0, 1.0, 21)
CUES = {
    "appearance_raw": "Appearance (raw OSNet)",
    "appearance_centered": "Appearance (centred on the video mean)",
    "color": "Clothing colour",
}


def cue_separation(reid_dir: str | Path, owners: dict[int, str] | None = None,
                   min_overlap_frames: int = 5, max_pairs: int = 3000, k: int = 3,
                   seed: int = 0) -> dict:
    bank = TrackletBank(reid_dir)
    rng = np.random.default_rng(seed)
    S = bank.summary  # noqa: N806
    tids = [t for t in bank.tids if bank._gallery_n[bank.index[t]] > 0]

    def pair_dists(a: int, b: int) -> dict[str, float]:
        ia, ib = bank.index[a], bank.index[b]
        return {
            "appearance_raw": appearance_distance(bank.gallery(a, False),
                                                  bank.gallery(b, False), k),
            "appearance_centered": appearance_distance(bank.gallery(a, True),
                                                       bank.gallery(b, True), k, centered=True),
            "color": color_distance(bank.upper[ia], bank.lower[ia],
                                    bank.upper[ib], bank.lower[ib]),
        }

    # different person: overlapping in time
    diff_pairs = []
    for a, b in combinations(tids, 2):
        overlap = min(S[a]["end_frame"], S[b]["end_frame"]) - max(S[a]["start_frame"],
                                                                   S[b]["start_frame"])
        if overlap >= min_overlap_frames:
            diff_pairs.append((a, b))
    if len(diff_pairs) > max_pairs:
        diff_pairs = [diff_pairs[i] for i in rng.choice(len(diff_pairs), max_pairs, replace=False)]
    groups: dict[str, list[dict]] = {"different": [pair_dists(a, b) for a, b in diff_pairs]}

    # same person: early vs late crops of one tracklet
    split = []
    if bank.gallery_frames is not None:
        for t in tids:
            i = bank.index[t]
            n = int(bank._gallery_n[i])
            if n < 4:
                continue
            order = np.argsort(bank.gallery_frames[i, :n])
            early, late = order[: n // 2], order[n // 2:]
            raw, cen = bank.raw_gallery[i, :n], bank.centered_gallery[i, :n]
            up, lo = bank.gallery_upper[i, :n], bank.gallery_lower[i, :n]
            split.append({
                "appearance_raw": appearance_distance(raw[early], raw[late], k),
                "appearance_centered": appearance_distance(cen[early], cen[late], k,
                                                           centered=True),
                "color": color_distance(_norm(up[early].mean(0)), _norm(lo[early].mean(0)),
                                        _norm(up[late].mean(0)), _norm(lo[late].mean(0))),
            })
    groups["same_split"] = split

    # same person: labelled tracklets of one person, not overlapping in time
    labelled = []
    if owners:
        by_person: dict[str, list[int]] = {}
        for t, pid in owners.items():
            if t in bank.index and bank._gallery_n[bank.index[t]] > 0:
                by_person.setdefault(pid, []).append(t)
        for members in by_person.values():
            for a, b in combinations(members, 2):
                apart = (S[a]["end_frame"] < S[b]["start_frame"]
                         or S[b]["end_frame"] < S[a]["start_frame"])
                if apart:
                    labelled.append(pair_dists(a, b))
    groups["same_labels"] = labelled

    reference = "same_labels" if len(labelled) >= 5 else "same_split"
    cues = {}
    for cue, label in CUES.items():
        values = {g: np.array([p[cue] for p in pairs]) for g, pairs in groups.items()}
        entry = {"label": label, "reference": reference,
                 "hist": {g: _hist(v) for g, v in values.items()},
                 "median": {g: round(float(np.median(v)), 3) if len(v) else None
                            for g, v in values.items()}}
        entry.update(_separability(values[reference], values["different"]))
        cues[cue] = entry
    return {"bins": [round(float(b), 2) for b in BINS],
            "counts": {g: len(p) for g, p in groups.items()},
            "reference": reference, "cues": cues}


def _norm(h: np.ndarray) -> np.ndarray:
    return h / max(float(h.sum()), 1e-9)


def _hist(v: np.ndarray) -> list[float]:
    if not len(v):
        return [0.0] * (len(BINS) - 1)
    counts, _ = np.histogram(np.clip(v, 0, 1), bins=BINS)
    return [round(float(c) / len(v), 4) for c in counts]


def _separability(same: np.ndarray, diff: np.ndarray) -> dict:
    if len(same) < 2 or len(diff) < 2:
        return {"auc": None, "threshold": None, "tpr": None, "fpr": None}
    # AUC = P(same < different), ties count half (Mann-Whitney U)
    less = (same[:, None] < diff[None, :]).mean()
    ties = (same[:, None] == diff[None, :]).mean()
    grid = np.linspace(0, 1, 101)
    tpr = (same[None, :] <= grid[:, None]).mean(1)   # same-person pairs accepted
    fpr = (diff[None, :] <= grid[:, None]).mean(1)   # different-person pairs accepted
    best = int(np.argmax(tpr - fpr))
    return {"auc": round(float(less + 0.5 * ties), 3), "threshold": round(float(grid[best]), 2),
            "tpr": round(float(tpr[best]), 3), "fpr": round(float(fpr[best]), 3)}
