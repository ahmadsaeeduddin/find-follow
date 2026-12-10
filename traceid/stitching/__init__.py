"""Stage 4: link tracklets into whole-video identities (the core contribution).

cues.py     pairwise cost between an identity and a candidate tracklet (cues 1, 3, 6)
bank.py     the describe stage's output, indexed by track id (with optional centering)
greedy.py   grow one identity from the tracklet you picked, one best step at a time
assign.py   link every tracklet at once (successor assignment)
identity.py turn any solver's chain into an identity with confidences
"""

from __future__ import annotations

from traceid.stitching.assign import identity_from_global, solve_global
from traceid.stitching.bank import TrackletBank
from traceid.stitching.cues import StitchParams
from traceid.stitching.greedy import stitch_target


def link_targets(bank: TrackletBank, anchors: list[int | None],
                 params: StitchParams) -> list[dict | None]:
    """One identity per anchor tracklet (None where a target matched no tracklet)."""
    if params.solver == "global":
        solution = solve_global(bank, params)
        return [identity_from_global(bank, a, solution, params) if a is not None else None
                for a in anchors]
    claimed: set[int] = set()
    return [stitch_target(bank, a, params, claimed, fill=params.solver == "greedy_fill")
            if a is not None else None for a in anchors]


__all__ = ["StitchParams", "TrackletBank", "link_targets", "stitch_target"]
