"""Global stitching: link every tracklet in the video at once (successor assignment).

Each tracklet may get at most one successor and one predecessor. Build a cost matrix
C[i, j] = cost of "j continues i" for every pair where j starts after i ends and no hard rule
is broken. Then solve one assignment problem (the Hungarian / Jonker-Volgenant algorithm)
that minimises the *total* cost, where leaving a tracklet without a successor costs the link
threshold. Chains of successors are identities; your target is the chain holding its anchor.

Why this can beat greedy: greedy decides one link at a time and never revisits it. Here a
tracklet is only linked to #64 if that is best *for the whole video*: if #27 is a better
successor for #3, and #64 a better successor for someone else, both happen.

Its weakness: costs are pairwise (one tracklet vs one tracklet), so it cannot use the
growing multi-view gallery that greedy builds, and it only links neighbours in time.
"""

from __future__ import annotations

import numpy as np

from traceid.stitching.cues import StitchParams, evaluate, link_confidence
from traceid.stitching.identity import build_identity, link_record, rank, summarize_reasons

NO_LINK = 1e5


def solve_global(bank, params: StitchParams) -> dict:
    """Successor assignment over all tracklets. Returns successors and every evaluation."""
    from ultralytics.trackers.utils.matching import linear_assignment

    S = bank.summary  # noqa: N806
    tids = bank.tids
    n = len(tids)
    cost = np.full((n, n), NO_LINK)
    evals: dict[tuple[int, int], dict] = {}
    for i, a in enumerate(tids):
        gal, cols = bank.gallery(a), bank.colors_of([a])
        for j, b in enumerate(tids):
            if S[b]["start_frame"] <= S[a]["end_frame"]:
                continue
            if S[b]["start_time"] - S[a]["end_time"] > params.max_gap_seconds:
                continue
            e = evaluate(bank, S[a], S[b], b, gal, cols, params)
            evals[(a, b)] = e
            if e["status"] == "ok":
                cost[i, j] = e["cost"]

    matches, _, _ = linear_assignment(cost, thresh=params.link_threshold)
    successor = {tids[i]: tids[j] for i, j in matches if cost[i, j] <= params.link_threshold}
    return {"successor": successor,
            "predecessor": {b: a for a, b in successor.items()},
            "evals": evals}


def identity_from_global(bank, anchor: int, solution: dict, params: StitchParams) -> dict:
    succ, pred, evals = solution["successor"], solution["predecessor"], solution["evals"]
    members, links, steps = [anchor], [], []

    for direction, nxt in (("forward", succ), ("backward", pred)):
        t = anchor
        while True:
            if direction == "forward":
                cands = [dict(e) for (a, _), e in evals.items() if a == t]
            else:
                # evaluated as "b continues a"; show the earlier tracklet a as the candidate
                cands = [dict(e, track_id=a, start_frame=bank.summary[a]["start_frame"],
                              end_frame=bank.summary[a]["end_frame"])
                         for (a, b), e in evals.items() if b == t]
            ranked = rank(cands)
            step = {"direction": direction, "from_track": t, "considered": len(cands),
                    "reasons": summarize_reasons(cands), "candidates": ranked[:6]}
            chosen = nxt.get(t)
            if chosen is None:
                step["stop"] = _why_unlinked(ranked, t, direction, solution, params)
                steps.append(step)
                break
            for c in step["candidates"]:
                if c["track_id"] == chosen:
                    c["status"] = "linked"
            e = evals[(t, chosen)] if direction == "forward" else evals[(chosen, t)]
            earlier, later = (t, chosen) if direction == "forward" else (chosen, t)
            links.append(link_record(e, earlier, later, direction,
                                     link_confidence(e["cost"], params)))
            step["chosen"] = chosen
            steps.append(step)
            members.append(chosen)
            t = chosen

    return build_identity(bank, anchor, members, links, steps)


def _why_unlinked(ranked: list[dict], t: int, direction: str, solution: dict,
                  params: StitchParams) -> str:
    edge = "later" if direction == "forward" else "earlier"
    if not ranked:
        return f"no tracklets {edge} in the video within the longest gap"
    best = next((e for e in ranked if e["status"] == "ok"), None)
    if best is None:
        near = next((e for e in ranked if e["status"] == "above threshold"), None)
        if near:
            return (f"best candidate #{near['track_id']} costs {near['cost']:.2f}, "
                    f"above the threshold {params.link_threshold:.2f}")
        return "every candidate breaks a hard rule"
    owner = (solution["predecessor"] if direction == "forward"
             else solution["successor"]).get(best["track_id"])
    if owner is not None:
        return (f"best candidate #{best['track_id']} was given to #{owner}, "
                f"which made the whole video's total cost lower")
    return "leaving this end open made the whole video's total cost lower"
