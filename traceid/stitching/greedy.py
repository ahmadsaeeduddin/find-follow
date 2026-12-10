"""Greedy chain stitching: grow one person's identity from the tracklet you picked.

Starting from the *anchor* tracklet (the one your box matched), repeatedly look for the
best next tracklet after the chain ends (forward) and the best one before it starts
(backward). Stop when no candidate is below the link threshold.

Every decision is a local "best next step", which is easy to inspect in the lab. Its known
weakness: a choice cannot be undone. On vtest it jumped from #3 to #64 (41 s later) and
skipped #27, which started 0.2 s after #3 ended; everything in between became unreachable,
because the forward search only looks after the chain's end.

`fill=True` adds a repair pass: after the chain is built, unclaimed tracklets that fit
inside a gap between two members (and link well to both) are inserted, cheapest first,
until nothing fits. It cannot undo a wrong link, but it recovers the skipped ones.

The chain's appearance is the union of its members' galleries, so the identity's memory
grows as it links more views of the person (front, back, side).
"""

from __future__ import annotations

from traceid.stitching.cues import StitchParams, evaluate, link_confidence
from traceid.stitching.identity import build_identity, link_record, rank, summarize_reasons


def stitch_target(bank, anchor: int, params: StitchParams, claimed: set[int],
                  fill: bool = False) -> dict:
    """Grow an identity from `anchor`. Tracklets in `claimed` belong to other targets."""
    members = [anchor]
    links: list[dict] = []
    steps: list[dict] = []
    S = bank.summary  # noqa: N806

    def first() -> dict:
        return min((S[t] for t in members), key=lambda s: s["start_frame"])

    def last() -> dict:
        return max((S[t] for t in members), key=lambda s: s["end_frame"])

    for direction in ("forward", "backward"):
        frontier = anchor
        for _ in range(len(bank.tids)):
            if direction == "forward":
                end = last()["end_frame"]
                pool = [t for t in bank.tids if S[t]["start_frame"] > end]
            else:
                start = first()["start_frame"]
                pool = [t for t in bank.tids if S[t]["end_frame"] < start]
            pool = [t for t in pool if t not in claimed and t not in members]
            step = {"direction": direction, "from_track": frontier, "considered": len(pool)}
            if not pool:
                step["stop"] = ("no tracklets later in the video" if direction == "forward"
                                else "no tracklets earlier in the video")
                steps.append(step)
                break

            gal, cols = bank.gallery_of(members), bank.colors_of(members)
            if direction == "forward":
                ref = last()
                evals = [evaluate(bank, ref, S[t], t, gal, cols, params) for t in pool]
            else:
                ref = first()
                evals = [evaluate(bank, S[t], ref, t, gal, cols, params) for t in pool]
            ranked = rank(evals)
            best = next((e for e in ranked if e["status"] == "ok"), None)
            step["reasons"] = summarize_reasons(evals)
            step["candidates"] = ranked[:6]

            if best is None:
                step["stop"] = _stop_reason(ranked, params)
                steps.append(step)
                break

            best["status"] = "linked"
            tid = best["track_id"]
            earlier, later = (frontier, tid) if direction == "forward" else (tid, frontier)
            links.append(link_record(best, earlier, later, direction,
                                     link_confidence(best["cost"], params)))
            step["chosen"] = tid
            steps.append(step)
            members.append(tid)
            frontier = tid

    if fill:
        _fill_gaps(bank, members, links, steps, params, claimed)

    claimed.update(members)
    return build_identity(bank, anchor, members, links, steps)


def _stop_reason(ranked: list[dict], params: StitchParams) -> str:
    near = next((e for e in ranked if e["status"] == "above threshold"), None)
    if near:
        return (f"best candidate #{near['track_id']} costs {near['cost']:.2f}, "
                f"above the threshold {params.link_threshold:.2f}")
    return "every candidate breaks a hard rule"


def _fill_gaps(bank, members: list[int], links: list[dict], steps: list[dict],
               params: StitchParams, claimed: set[int]) -> None:
    """Insert unclaimed tracklets that fit inside the chain's gaps (in place)."""
    S = bank.summary  # noqa: N806
    for _ in range(len(bank.tids)):
        order = sorted(members, key=lambda t: S[t]["start_frame"])
        gal, cols = bank.gallery_of(members), bank.colors_of(members)
        options = []  # (worse of the two costs, a, b, candidate, eval a->c, eval c->b)
        considered = 0
        for a, b in zip(order, order[1:], strict=False):
            inside = [t for t in bank.tids
                      if t not in claimed and t not in members
                      and S[t]["start_frame"] > S[a]["end_frame"]
                      and S[t]["end_frame"] < S[b]["start_frame"]]
            considered += len(inside)
            for c in inside:
                e1 = evaluate(bank, S[a], S[c], c, gal, cols, params)
                e2 = evaluate(bank, S[c], S[b], c, gal, cols, params)
                if e1["status"] == "ok" and e2["status"] == "ok":
                    options.append((max(e1["cost"], e2["cost"]), a, b, c, e1, e2))
        if not options:
            if considered:
                steps.append({"direction": "fill", "from_track": None,
                              "considered": considered,
                              "stop": "no tracklet inside a gap links well to both sides"})
            return

        worst_cost, a, b, c, e1, e2 = min(options, key=lambda o: o[0])
        links[:] = [lk for lk in links if (lk["from_track"], lk["to_track"]) != (a, b)]
        links.append(link_record(e1, a, c, "fill", link_confidence(e1["cost"], params)))
        links.append(link_record(e2, c, b, "fill", link_confidence(e2["cost"], params)))
        members.append(c)
        cand = {**e1, "cost": round(worst_cost, 3), "status": "linked"}
        steps.append({"direction": "fill", "from_track": a, "to_track": b,
                      "considered": considered, "reasons": {},
                      "candidates": [cand], "chosen": c})
