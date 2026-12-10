"""Pairwise cues between an identity-so-far and a candidate tracklet, and the link cost.

cost = w_app * d_app + w_color * d_color + w_time * c_time + w_motion * c_motion
(weights normalised to sum to 1, every term in [0, 1], so cost is in [0, 1])

| term     | cue | meaning                                                                     |
|----------|-----|-----------------------------------------------------------------------------|
| d_app    | 1   | 1 - similarity of OSNet embeddings (best matches across both galleries)    |
| d_color  | 3   | Bhattacharyya distance of upper- and lower-body colour histograms           |
| c_time   | 6   | how long the gap is: 1 - exp(-gap / time_scale_s)                           |
| c_motion | 6   | how surprising the reappearance point is, given where they were heading    |

Why these shapes (experiment E005, the #3 -> #27 failure on vtest):
- A *linear* time cost over 10 minutes made a 41 s gap cost almost nothing (0.07). The
  exponential cost rises fast for the first seconds and then saturates: 0.2 s -> 0.02,
  10 s -> 0.63, 41 s -> 0.98. Short gaps are clearly preferred, long ones are all "long".
- The old motion cost was distance / reachable distance. Reach grows with the gap, so
  long gaps looked *cheaper*. Motion is now a surprise: predict where the person should be
  (walking on at their exit velocity for a moment), and compare with where they appear,
  with an uncertainty that grows with the gap. After a long gap any place is equally
  plausible, so motion says ~nothing, and the time cost carries the penalty.
The old forms are kept (`time_cost="linear"`, `motion_cost="reach"`) for ablations.

Hard rules (the candidate is rejected outright, whatever the other cues say):
- it overlaps the chain in time (one person cannot be in two places at once)
- the gap is longer than max_gap_seconds
- it is too far away to have walked there in the gap (unless it is a re-entry at the
  frame edge, where the person may have walked around outside the camera's view)
- its appearance distance is above max_appearance_distance
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

from traceid.reid.color import bhattacharyya

SOLVERS = ("greedy", "greedy_fill", "global")


@dataclass
class StitchParams:
    # cue weights (normalised to sum to 1)
    appearance_weight: float = 0.5
    color_weight: float = 0.15
    temporal_weight: float = 0.15
    motion_weight: float = 0.2
    # decision
    link_threshold: float = 0.45         # a link is made only if cost is below this
    max_appearance_distance: float = 0.5
    max_gap_seconds: float = 600.0
    solver: str = "greedy_fill"          # greedy | greedy_fill | global
    # cue 1: appearance
    top_k_similarities: int = 3
    appearance_centering: bool = True    # subtract the video's mean embedding first
    # cue 6: time
    time_cost: str = "exp"               # exp | linear (old, for ablation)
    time_scale_s: float = 10.0
    # cue 6: motion
    motion_cost: str = "surprise"        # surprise | reach (old, for ablation)
    max_speed_bh: float = 1.5            # body heights per second (~2.5 m/s, a brisk walk)
    reach_slack_bh: float = 0.5          # allowance for box jitter, in body heights
    motion_sigma_bh: float = 0.3         # position uncertainty right after the gap starts
    motion_sigma_growth: float = 0.5     # ... growing by this many body heights per second
    velocity_horizon_s: float = 1.5      # how long the exit velocity is trusted
    edge_margin: float = 0.04            # fraction of the frame counted as "at the edge"
    edge_reentry_cost: float = 0.2       # motion cost for leaving and re-entering at edges
    min_edge_gap_seconds: float = 1.0

    @classmethod
    def from_dict(cls, d: dict | None) -> StitchParams:
        out = cls()
        for f in fields(cls):
            if d and f.name in d and d[f.name] is not None:
                default = getattr(out, f.name)
                value = d[f.name]
                if isinstance(default, bool):
                    value = value if isinstance(value, bool) else str(value).lower() == "true"
                elif isinstance(default, (int, float)):
                    value = type(default)(value)
                else:
                    value = str(value)
                setattr(out, f.name, value)
        if out.solver not in SOLVERS:
            raise ValueError(f"Unknown solver {out.solver!r}; choose one of {SOLVERS}")
        return out

    def weights(self) -> dict[str, float]:
        raw = {"appearance": self.appearance_weight, "color": self.color_weight,
               "time": self.temporal_weight, "motion": self.motion_weight}
        total = sum(max(v, 0.0) for v in raw.values()) or 1.0
        return {k: max(v, 0.0) / total for k, v in raw.items()}

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------- single cues

def appearance_distance(gallery_a: np.ndarray, gallery_b: np.ndarray, k: int,
                        centered: bool = False) -> float:
    """Distance from the k highest cosine similarities between any crop of A and any of B.

    Using the *best* matches (not the average of all) lets a front view match a front view
    even when each gallery also holds back views: that is the point of keeping a gallery.

    Raw OSNet features are all >= 0 (the network ends in a ReLU), so similarities live in
    [0, 1] and distance = 1 - sim. Centred features can point anywhere, sim is in [-1, 1],
    and distance = (1 - sim) / 2 maps it back to [0, 1].
    """
    sims = (gallery_a @ gallery_b.T).ravel()
    if sims.size == 0:
        return 1.0
    top = float(np.sort(sims)[-min(k, sims.size):].mean())
    d = (1.0 - top) / 2.0 if centered else 1.0 - top
    return float(np.clip(d, 0.0, 1.0))


def color_distance(upper_a, lower_a, upper_b, lower_b) -> float:
    return 0.5 * (bhattacharyya(upper_a, upper_b) + bhattacharyya(lower_a, lower_b))


def time_cost(gap_s: float, p: StitchParams) -> float:
    gap = max(gap_s, 0.0)
    if p.time_cost == "linear":
        return min(gap / p.max_gap_seconds, 1.0)
    return 1.0 - math.exp(-gap / max(p.time_scale_s, 1e-6))


def near_edge(box: list[float], frame_size: tuple[int, int], margin: float) -> bool:
    w, h = frame_size
    mx, my = margin * w, margin * h
    x1, y1, x2, y2 = box
    return x1 <= mx or y1 <= my or x2 >= w - mx or y2 >= h - my


def _capped(velocity, body: float, p: StitchParams) -> tuple[float, float]:
    """Exit/entry velocity in px/s, capped at max walking speed (box jitter is noisy)."""
    vx, vy = velocity or (0.0, 0.0)
    speed = math.hypot(vx, vy)
    top = p.max_speed_bh * body
    if speed > top > 0:
        vx, vy = vx * top / speed, vy * top / speed
    return vx, vy


def motion(before: dict, after: dict, gap_s: float, frame_size, p: StitchParams) -> dict:
    """Could the person in `before` (ends first) reappear as `after` (starts later)?

    `before` and `after` are tracklet summaries (from the describe stage).
    """
    body = max((before["mean_height"] + after["mean_height"]) / 2.0, 1.0)
    ex, ey = before["exit_feet"]
    nx, ny = after["entry_feet"]
    gap = max(gap_s, 0.0)
    dist_bh = math.hypot(nx - ex, ny - ey) / body
    reach_bh = p.max_speed_bh * gap + p.reach_slack_bh
    out = {"distance_bh": round(dist_bh, 2), "reach_bh": round(reach_bh, 2),
           "surprise_bh": None, "sigma_bh": None, "edge_reentry": False,
           "reachable": bool(dist_bh <= reach_bh)}

    if (gap >= p.min_edge_gap_seconds
            and near_edge(before["exit_box"], frame_size, p.edge_margin)
            and near_edge(after["entry_box"], frame_size, p.edge_margin)):
        return {**out, "c_motion": p.edge_reentry_cost, "edge_reentry": True,
                "reachable": True}

    if p.motion_cost == "reach":
        return {**out, "c_motion": float(min(dist_bh / reach_bh, 1.0))}

    # Surprise: walk the earlier tracklet forward, and the later one backward, along their
    # velocities for a short horizon; how far is each prediction from the other's point?
    h = min(gap, p.velocity_horizon_s)
    vx1, vy1 = _capped(before.get("exit_velocity"), body, p)
    vx2, vy2 = _capped(after.get("entry_velocity"), body, p)
    forward = math.hypot(nx - (ex + vx1 * h), ny - (ey + vy1 * h))
    backward = math.hypot(ex - (nx - vx2 * h), ey - (ny - vy2 * h))
    surprise = 0.5 * (forward + backward) / body
    sigma = p.motion_sigma_bh + p.motion_sigma_growth * gap
    c = 1.0 - math.exp(-(surprise ** 2) / (2.0 * sigma ** 2))
    return {**out, "c_motion": float(c), "surprise_bh": round(surprise, 2),
            "sigma_bh": round(sigma, 2)}


# ---------------------------------------------------------------------------- full cost

def evaluate(bank, before: dict, after: dict, candidate: int, ref_gallery: np.ndarray,
             ref_colors: tuple[np.ndarray, np.ndarray], p: StitchParams) -> dict:
    """Cost of linking `candidate` to a reference identity (a chain, or one tracklet).

    `before`/`after` are the summaries on either side of the gap (one of them is the
    candidate's); `ref_gallery`/`ref_colors` describe the reference identity.
    """
    gap = after["start_time"] - before["end_time"]
    mo = motion(before, after, gap, bank.frame_size, p)
    cand_gallery = bank.gallery(candidate)
    d_app = (appearance_distance(cand_gallery, ref_gallery, p.top_k_similarities, bank.centered)
             if len(cand_gallery) and len(ref_gallery) else 1.0)
    i = bank.index[candidate]
    d_color = color_distance(bank.upper[i], bank.lower[i], *ref_colors)
    c_time = time_cost(gap, p)

    w = p.weights()
    contributions = {
        "appearance": w["appearance"] * d_app,
        "color": w["color"] * d_color,
        "time": w["time"] * c_time,
        "motion": w["motion"] * mo["c_motion"],
    }
    cost = float(sum(contributions.values()))

    status, reason = "ok", None
    if after["start_frame"] <= before["end_frame"]:
        status, reason = "rejected", "on screen at the same time"
    elif gap > p.max_gap_seconds:
        status, reason = "rejected", "gap too long"
    elif not mo["reachable"]:
        status, reason = "rejected", "too far to walk there in time"
    elif d_app > p.max_appearance_distance:
        status, reason = "rejected", "looks too different"
    elif cost > p.link_threshold:
        status, reason = "above threshold", f"cost {cost:.2f} > {p.link_threshold:.2f}"

    s = bank.summary[candidate]
    return {
        "track_id": candidate,
        "start_frame": s["start_frame"], "end_frame": s["end_frame"],
        "start_time": s["start_time"], "end_time": s["end_time"],
        "gap_s": round(gap, 2),
        "d_app": round(d_app, 3), "d_color": round(d_color, 3),
        "c_time": round(c_time, 3), "c_motion": round(mo["c_motion"], 3),
        "distance_bh": mo["distance_bh"], "reach_bh": mo["reach_bh"],
        "surprise_bh": mo["surprise_bh"], "sigma_bh": mo["sigma_bh"],
        "edge_reentry": mo["edge_reentry"],
        "contributions": {k: round(v, 3) for k, v in contributions.items()},
        "cost": round(cost, 3),
        "status": status, "reason": reason,
    }


def link_confidence(cost: float, p: StitchParams) -> float:
    return float(np.clip(1.0 - cost / p.link_threshold, 0.0, 1.0))
