"""Turn a solver's answer (member tracklets + links between neighbours) into an identity.

Shared by every solver, so their outputs look the same in the lab and can be compared.

Confidence: link_conf = 1 - cost / link_threshold. A tracklet's confidence is the weakest
link on the path from the anchor (the tracklet you picked) to it. Members are ordered in
time and every solver links neighbours, so the path is just the chain.
"""

from __future__ import annotations

from traceid.reid.color import top_colors


def build_identity(bank, anchor: int, members: list[int], links: list[dict],
                   steps: list[dict]) -> dict:
    members = sorted(set(members), key=lambda t: bank.summary[t]["start_frame"])
    by_pair = {(lk["from_track"], lk["to_track"]): lk for lk in links}
    conf = {anchor: 1.0}
    k = members.index(anchor)
    for i in range(k + 1, len(members)):          # after the anchor
        lk = by_pair.get((members[i - 1], members[i]))
        conf[members[i]] = min(conf[members[i - 1]], lk["confidence"] if lk else 0.0)
    for i in range(k - 1, -1, -1):                # before the anchor
        lk = by_pair.get((members[i], members[i + 1]))
        conf[members[i]] = min(conf[members[i + 1]], lk["confidence"] if lk else 0.0)

    up, lo = bank.colors_of(members)
    frames_on = sum(bank.summary[t]["frames"] for t in members)
    accessories: dict[str, dict] = {}
    for t in members:
        for name, a in bank.summary[t].get("accessories", {}).items():
            acc = accessories.setdefault(name, {"tracklets": 0, "max_fraction": 0.0})
            acc["tracklets"] += 1
            acc["max_fraction"] = max(acc["max_fraction"], a["fraction"])

    anchor_s = bank.summary[anchor]
    return {
        "anchor": anchor,
        "members": [{**{k: bank.summary[t][k] for k in (
            "track_id", "start_frame", "end_frame", "start_time", "end_time", "frames")},
            "confidence": round(conf[t], 3),
            "side": "anchor" if t == anchor else (
                "after" if bank.summary[t]["start_frame"] > anchor_s["end_frame"]
                else "before")} for t in members],
        "links": [by_pair[(a, b)] for a, b in zip(members, members[1:], strict=False)
                  if (a, b) in by_pair],
        "steps": steps,
        "first_frame": bank.summary[members[0]]["start_frame"],
        "last_frame": max(bank.summary[t]["end_frame"] for t in members),
        "seconds_on_screen": round(frames_on / bank.fps, 1),
        "min_confidence": round(min(conf.values()), 3),
        "upper_colors": top_colors(up),
        "lower_colors": top_colors(lo),
        "accessories": accessories,
    }


def link_record(e: dict, earlier: int, later: int, direction: str, confidence: float) -> dict:
    """The part of an evaluation that is kept for a link that was made."""
    keep = ("gap_s", "d_app", "d_color", "c_time", "c_motion", "distance_bh", "reach_bh",
            "surprise_bh", "sigma_bh", "edge_reentry", "contributions", "cost")
    return {**{k: e[k] for k in keep}, "from_track": earlier, "to_track": later,
            "direction": direction, "confidence": round(confidence, 3)}


def summarize_reasons(evals: list[dict]) -> dict[str, int]:
    reasons: dict[str, int] = {}
    for e in evals:
        if e["status"] not in ("ok", "linked"):
            key = e["reason"] if e["status"] == "rejected" else "above threshold"
            reasons[key] = reasons.get(key, 0) + 1
    return reasons


def rank(evals: list[dict]) -> list[dict]:
    """Possible candidates first, cheapest first; then the rejected ones."""
    return sorted(evals, key=lambda e: (e["status"] == "rejected", e["cost"]))
