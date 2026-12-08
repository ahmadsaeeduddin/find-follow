# TraceID Architecture

This document describes how TraceID works internally: the pipeline stages, the data each stage produces, the tracklet stitching algorithm, and the appearance report.

For a short overview, see the [main README](../README.md). For every config option, see [configuration.md](configuration.md).

---

## Contents

1. [Design goals](#design-goals)
2. [Pipeline overview](#pipeline-overview)
3. [Data model](#data-model)
4. [Stage 1: Detection](#stage-1-detection)
5. [Stage 2: Short-term tracking](#stage-2-short-term-tracking)
6. [Stage 3: Appearance embeddings](#stage-3-appearance-embeddings)
7. [Stage 4: Tracklet stitching](#stage-4-tracklet-stitching)
8. [Stage 5: Query matching](#stage-5-query-matching)
9. [Stage 6: Activity understanding](#stage-6-activity-understanding)
10. [Stage 7: Output generation](#stage-7-output-generation)
11. [Stage 8: Appearance report](#stage-8-appearance-report)
12. [Human-in-the-loop correction](#human-in-the-loop-correction)
13. [Run directory and caching](#run-directory-and-caching)
14. [Module map](#module-map)
15. [Open design questions](#open-design-questions)

---

## Design goals

1. **Long-term identity, not frame-to-frame tracking.** The system must keep one identity for a person across occlusions, exits, and re-entries minutes apart.
2. **Face-optional.** Must work with backs turned, masks, and low resolution. Face similarity is an optional extra signal.
3. **Process once, query many times.** Expensive work (detection, tracking, embeddings, stitching) is cached per video. Queries run against the cache in seconds.
4. **Measurable.** Every component can be switched off so its contribution can be measured in ablations.
5. **Honest outputs.** Every match carries a confidence score; low-confidence results are flagged, never silently presented as certain.

---

## Pipeline overview

```
                 ┌──────────────────── PROCESS (once per video) ────────────────────┐
 Input video ──► │ [1] Detection ─► [2] Tracking ─► [3] Embeddings ─► [4] Stitching │ ──► cache
                 └──────────────────────────────────────────────────────────────────┘
                                                                                      │
                 ┌──────────────────── QUERY (many times) ──────────────────────────┐ │
 click/photo/ ─► │ [5] Query matching ─► [6] Activity (opt.) ─► [7] Outputs ─► [8] Report │ ◄┘
 text            └──────────────────────────────────────────────────────────────────┘
```

| Stage | Input | Output | Cached |
|---|---|---|---|
| 1 Detection | Video frames | Person boxes per frame | Yes |
| 2 Tracking | Boxes | Tracklets (short, reliable ID runs) | Yes |
| 3 Embeddings | Tracklets + frames | One ReID descriptor per tracklet | Yes |
| 4 Stitching | Tracklet descriptors + timing + positions | Global identities | Yes (re-run on correction) |
| 5 Query | Click / photo / text | Target global identity + score | Per query |
| 6 Activity | Target's appearance segments | Action labels / captions | Per query |
| 7 Outputs | Target identity | Video, timeline, clips, trajectory, JSON | Per query |
| 8 Report | All of the above | PDF / HTML report + evidence frames | Per query |

---

## Data model

```python
Detection:
    frame: int
    bbox: (x1, y1, x2, y2)       # pixels
    score: float                 # detector confidence

Tracklet:
    tracklet_id: int
    detections: list[Detection]  # consecutive, same short-term track
    start_frame, end_frame: int
    embedding: float[D]          # L2-normalised ReID descriptor
    crop_quality: list[float]    # per-sampled crop
    entry_point, exit_point: (x, y)  # box centre at first / last frame

GlobalIdentity:
    identity_id: int
    tracklet_ids: list[int]
    embedding: float[D]          # aggregate of member tracklets

Appearance:                      # one continuous on-screen segment of the target
    index: int
    start_frame, end_frame: int
    tracklet_ids: list[int]
    confidence: float            # identity confidence for this segment
    keyframe: Detection
    activity: list[(label, score)] | None
    caption: str | None
    review_status: "auto" | "confirmed" | "corrected"
```

---

## Stage 1: Detection

- Detector: Ultralytics YOLOv8/11 or RT-DETR, `person` class only.
- Frames are read with PyAV/OpenCV and processed in batches (`performance.batch_size`).
- `performance.frame_stride` skips frames for speed; the tracker interpolates between processed frames.
- Every person box down to `detector.conf_floor` (0.05) is saved. Later stages filter when loading (e.g. the tracker's score thresholds, ReID's crop quality), so nothing is lost at this stage and thresholds can be tuned without re-running the detector. Small boxes are kept for tracking continuity; ReID skips them via crop quality.

## Stage 2: Short-term tracking

- ByteTrack (default) or BoT-SORT links detections frame-to-frame.
- Output is a set of **tracklets**: short, high-precision runs. We prefer the tracker to *break* a track rather than *swap* identities, because stitching can repair breaks but not swaps.
- Practical rule: keep `tracker.max_age` short and the match threshold strict.

## Stage 3: Appearance embeddings

For each tracklet:

1. **Score every crop for quality**: sharpness (Laplacian variance), box size, aspect ratio, overlap with other boxes (occlusion), detector score. Combined into `crop_quality` in [0, 1].
2. **Sample** the top `reid.crops_per_tracklet` crops above `reid.min_crop_quality`, spread across the tracklet's duration.
3. **Embed** each crop with the ReID model (OSNet by default) and L2-normalise.
4. **Aggregate** into one descriptor (quality-weighted mean, re-normalised).

Embeddings are cached to disk so queries and re-stitching never recompute them.

## Stage 4: Tracklet stitching

This is the core contribution. Tracklets are merged into global identities.

### Pairwise cost

For tracklets *i* (earlier) and *j* (later):

```
cost(i, j) = w_a · d_app(i, j) + w_t · c_time(i, j) + w_m · c_motion(i, j) [+ w_f · d_face(i, j)]
```

| Term | Definition |
|---|---|
| `d_app` | Cosine distance between tracklet embeddings |
| `c_time` | Normalised gap length: `gap / max_gap_seconds` |
| `c_motion` | How implausible the jump from *i*'s exit point to *j*'s entry point is, given the gap. Distance divided by (max plausible speed × gap), clipped to [0, 1]. Re-entry through a frame edge or a known doorway is cheap. |
| `d_face` | Face embedding distance when both tracklets have usable faces (disabled by default) |

Weights come from `stitching.appearance_weight`, `temporal_weight`, `motion_weight` (and `face_weight` when faces are on). They are normalised to sum to 1 when the config loads, so a finite cost is always in [0, 1].

### Hard constraints (cost = ∞)

- **Temporal overlap**: two tracklets that exist in the same frame cannot be the same person.
- **Gap too long**: `gap > max_gap_seconds`.
- **Appearance too different**: `d_app > stitching.max_appearance_distance`.

### Solvers

Both are implemented so they can be compared in ablations.

- **Hungarian (successor assignment).** Each tracklet links to at most one successor and one predecessor. Solve a minimum-cost assignment over the constrained cost matrix with a "no link" option at cost `stitching.link_threshold`. Chains of links form identities. Fast and good for clean scenes.
- **Agglomerative clustering.** Average-linkage clustering on appearance distance with cannot-link constraints from temporal overlap. Can merge non-adjacent tracklets and handles many re-entries better; slower on very long videos. It also supports must-link constraints (must-linked tracklets are merged before clustering starts) and cannot-link constraints from corrections.

`stitching.method` chooses the solver for the **first pass** over the whole video. Re-stitching after a correction always uses the agglomerative solver (see [Human-in-the-loop correction](#human-in-the-loop-correction)). Hungarian only links neighbours in time, so it cannot enforce a must-link or cannot-link between tracklets that are far apart in time.

### Identity confidence

Each link stores its cost. Confidence is computed in three steps.

**1. Link confidence.** Weights are normalised to sum to 1, and every term is in [0, 1], so a finite cost is in [0, 1]. A link is only made when its cost is below `stitching.link_threshold`. Link confidence maps that accepted range onto [0, 1]:

```
link_conf(i, j) = clip(1 - cost(i, j) / link_threshold, 0, 1)
```

A perfect match scores 1.0; a link just under the threshold scores close to 0. Must-link edges from corrections score 1.0.

**2. Tracklet confidence (weakest link).** Within the target identity, build a graph of its member tracklets with an edge for every finite-cost pair, and take its maximum spanning tree on `link_conf`. A tracklet's confidence is the lowest `link_conf` on the tree path from the **anchor** tracklet to it (the bottleneck). The spanning tree gives each tracklet the strongest chain of evidence available, whichever solver produced the identity. A tracklet with no finite-cost path to the anchor gets confidence 0 and is always flagged "Needs review".

**3. Appearance confidence.** The lowest tracklet confidence among the tracklets in that appearance, multiplied by the anchor confidence.

| Query mode | Anchor tracklet | Anchor confidence |
|---|---|---|
| Click | The clicked tracklet | 1.0 |
| Photo | The member tracklet most similar to the photo | 1.0 if the user confirmed the candidate, otherwise its cosine similarity |
| Text | The member tracklet with the highest CLIP score | 1.0 (text matches always need user confirmation) |

This number feeds the timeline, the highlighted video, and the report. It is a **ranking score, not a calibrated probability**: 0.9 does not yet mean 90% precision. `report.min_confidence` is tuned on the custom long-occlusion set, and calibration remains an open question (see [Open design questions](#open-design-questions)).

## Stage 5: Query matching

| Mode | How |
|---|---|
| Click | `(frame, x, y)` → the detection whose box contains the point (nearest centre if several) → its tracklet → its global identity. Confidence 1.0 for the clicked tracklet. |
| Photo | Detect the person in the photo, embed with the same ReID model, rank global identities by cosine similarity. Return the top match plus the runners-up for the UI. |
| Text | CLIP text embedding vs. CLIP image embeddings of each identity's best crops. Return the ranked list; the user confirms one. Least precise mode. |

## Stage 6: Activity understanding

Optional and off by default (`activity.enabled: false`).

- **Action recognition**: for each appearance, take a person-centred clip around the target's box and run SlowFast / VideoMAE trained on AVA (person-level actions). Output: top-k labels with scores, per segment.
- **Captioning**: send short clips to a vision-language model for a free-text description. Slowest and least reliable; used only when `activity.captioning: true`.
- Long appearances are split into windows (`activity.window_seconds`) so a 3-minute appearance can contain several actions.

Activity output is always labelled as a model estimate.

## Stage 7: Output generation

- `highlighted.mp4`: target box + identity confidence drawn. Other people are blurred by default (`output.privacy_mode: blur_others`).
- `timeline.json`: list of appearances with start/end time, frames, confidence, activity.
- `trajectory.png`: target's box-centre path over a representative background frame.
- `clips/appearance_NNN.mp4`: one clip per appearance (with `output.clip_padding_seconds`).
- `tracks.json`: every detection, tracklet ID, identity ID, and score.

## Stage 8: Appearance report

A self-contained, reviewable record of when and where the target appears, with a frame image for each appearance.

### Key-frame selection

Per appearance, choose the frame with the best combined score of crop quality, box size, and identity confidence. Optionally also save the entry and exit frames. Each key frame is saved twice in `evidence/`: the full frame with the target's box drawn, and a zoomed crop.

### Report contents

**Header**
- Source file name, duration, resolution, FPS
- SHA-256 hash of the source video
- Query used (clicked frame + position, reference photo thumbnail, or text)
- Processing date, TraceID version, model names and versions, full config snapshot

**Summary**
- Number of appearances, total time on screen, first seen, last seen
- Timeline bar across the whole video
- Trajectory map

**One entry per appearance**

| Field | Example |
|---|---|
| Appearance # | 3 |
| Start / end time | 00:04:12.40 to 00:04:31.08 |
| Start / end frame | 7572 to 8132 |
| Key frame | Full frame with the target's box drawn, plus a zoomed crop |
| Extra frames | Entry and exit frame thumbnails (optional) |
| Location in frame | Entered from left edge, exited top-right |
| Identity confidence | 0.91 (high) |
| Match source | Stitched from tracklets #41 and #57 after a 6 s occlusion |
| Activity (optional) | *walking* (0.82); caption: "carries a backpack toward the exit" |
| Review status | Auto / Confirmed by reviewer / Corrected |
| Clip | `clips/appearance_003.mp4` |

**Footer**
- Limitations statement (see [ethics.md](ethics.md))
- Count of entries flagged "Needs review"

### Reliability rules

- Entries below `report.min_confidence` are marked **Needs review** and are never shown as confirmed.
- Review status comes from the correction workflow; the report never claims a human reviewed something they did not.
- Activity labels are always shown with their scores and the "model estimate" label.

### Rendering

Jinja2 templates in `traceid/report/templates/` render HTML; WeasyPrint converts HTML to PDF. The HTML version embeds images by relative path to `evidence/` so the results folder can be zipped and shared.

---

## Human-in-the-loop correction

A reviewer can:

- **Reject** an appearance ("this is not the target") → adds a *cannot-link* constraint between that tracklet and the target identity.
- **Accept** an appearance → adds a *must-link* constraint and marks it `confirmed`.
- **Add** a missed appearance by clicking the person → adds a *must-link* constraint.

Stitching re-runs only for the identities touched by the constraint, using cached embeddings, so a correction propagates through the whole video in seconds. Re-stitching always uses the constrained **agglomerative** solver, even if the first pass used Hungarian. The tracklets of the touched identities are re-clustered with:

- every must-link merged up front,
- every cannot-link enforced,
- the usual hard constraints still applied.

The first pass's links between those tracklets are thrown away. The rest of the video keeps the first-pass result.

Corrections are stored in `corrections.json` and replayed on every re-run.

---

## Run directory and caching

```
runs/<run_id>/
├── meta.json               # video info, SHA-256, config snapshot, model versions
├── detections.parquet
├── tracklets.parquet
├── embeddings.npy          # one row per tracklet
├── identities.json         # stitching result
├── corrections.json
└── queries/
    └── <query_id>/         # e.g. q_01, q_02 ... numbered in order
        ├── query.json      # mode, inputs (click / photo path / text), anchor tracklet, target identity
        └── results/        # outputs of this query
            ├── highlighted.mp4
            ├── timeline.json
            ├── trajectory.png
            ├── tracks.json
            ├── clips/
            ├── evidence/
            ├── report.pdf
            └── report.html
```

Each query keeps its own folder, so making a new query never overwrites an earlier query's outputs or report. The CLI's `report` command and the API's `results` and `report` endpoints take a query ID and use the latest query when it is not given. After a correction, the affected query's outputs are regenerated in place.

Cache is invalidated per stage when the relevant config section or model changes (hash of config section stored in `meta.json`).

---

## Module map

| Package | Responsibility |
|---|---|
| `traceid/detection/` | Detector wrappers (YOLO, RT-DETR) behind one interface |
| `traceid/tracking/` | ByteTrack / BoT-SORT integration, tracklet building |
| `traceid/reid/` | ReID models, crop quality scoring, embedding aggregation |
| `traceid/stitching/` | Cost matrix, constraints, Hungarian and agglomerative solvers |
| `traceid/query/` | Click, photo, and text matching |
| `traceid/activity/` | Action recognition and captioning |
| `traceid/output/` | Video rendering, timeline, clips, trajectory, JSON |
| `traceid/report/` | Key-frame selection, report templates, PDF/HTML rendering |
| `traceid/correction/` | Must-link / cannot-link constraints, partial re-stitching |
| `traceid/pipeline.py` | End-to-end orchestration and caching |
| `traceid/cli.py` | `process`, `query`, `report`, `correct` commands |

---

## Open design questions

Record decisions here as they are made, and log them in [plan.md](plan.md).

- Successor-assignment Hungarian vs. global min-cost flow for stitching on very long videos.
- Whether to learn the stitching weights from the custom long-occlusion set instead of hand-tuning.
- How to calibrate identity confidence so that 0.9 really means ~90% precision. (The uncalibrated formula is decided, see [Identity confidence](#identity-confidence).)
- Scene-aware motion constraint (doorways, frame edges) vs. a simple speed limit.
