# TraceID Evaluation

How TraceID is benchmarked: datasets, metrics, ablations, speed tests, and failure analysis. All result tables live here; only the headline table is copied to the [main README](../README.md).

> Fill every table with measured numbers. Do not leave TBD in the final version. Record each finished experiment in [docs/plan.md](../docs/plan.md).

---

## Layout

```
eval/
├── datasets/           # download and prep scripts
├── metrics/            # HOTA, IDF1, MOTA wrappers (TrackEval)
├── ablations/          # ablation experiment configs
├── failure_analysis/   # identity-loss reports with example frames
├── run_benchmark.py
└── README.md
```

---

## Datasets

| Purpose | Dataset | Notes |
|---|---|---|
| Tracking benchmark | MOT17, MOT20 | Crowded pedestrian scenes |
| Tracking benchmark | DanceTrack | Similar appearance, lots of crossing; hard for ReID |
| ReID benchmark | Market-1501, MSMT17 | For choosing and checking the ReID model |
| Long-occlusion test | Custom set: 10 hand-annotated videos | Long gaps, exits and re-entries; the main target of this project |

Check each dataset's licence before downloading; most are research-only.

### Preparing data

```bash
python eval/datasets/prepare.py --dataset mot17
python eval/datasets/prepare.py --dataset dancetrack
python eval/datasets/prepare.py --dataset market1501
```

Data is written to `data/<dataset>/` (git-ignored).

### Custom long-occlusion set

- 10 videos, each with at least one target that leaves and re-enters or is occluded for 5+ seconds.
- Annotation format: MOT-style `gt.txt` (`frame, id, x, y, w, h, 1, -1, -1, -1`), with **consistent IDs across gaps**.
- For each video, a `targets.json` lists the target ID(s) and the query (click frame + point) used in evaluation.
- Annotation tool: CVAT, exported as MOT 1.1.

---

## Metrics

| Metric | Measures |
|---|---|
| HOTA | Balanced detection + association accuracy |
| IDF1 | How long identities are kept correctly; the most relevant metric here |
| MOTA | Detection-heavy overall accuracy |
| ID switches | Number of identity changes |
| Target recall | Fraction of the target's ground-truth frames found (custom set) |
| Target precision | Fraction of returned frames that really are the target (custom set) |
| Identity losses / video | Times the target's identity was lost and not recovered (custom set) |
| FPS / real-time factor | Speed |

Computed with [TrackEval](https://github.com/JonathonLuiten/TrackEval) wrappers in `eval/metrics/`.

---

## Running

```bash
# Main benchmark
python eval/run_benchmark.py --config configs/accurate.yaml --dataset dancetrack

# All ablations
python eval/ablations/run_all.py

# Failure analysis for one run
python eval/failure_analysis/report.py --run runs/demo
```

Each run writes `eval/outputs/<date>_<name>/metrics.json` plus the config used. Log runs to Weights & Biases or MLflow.

---

## Results

### Main results

| Method | HOTA | IDF1 | ID Switches | FPS |
|---|---|---|---|---|
| ByteTrack baseline | TBD | TBD | TBD | TBD |
| + ReID matching | TBD | TBD | TBD | TBD |
| + Tracklet stitching | TBD | TBD | TBD | TBD |
| **TraceID (full)** | TBD | TBD | TBD | TBD |

Dataset: TBD. Hardware: TBD.

### Ablations

| Variant | IDF1 | Identity losses / video |
|---|---|---|
| No ReID | TBD | TBD |
| ReID, no stitching | TBD | TBD |
| Stitching without motion constraint | TBD | TBD |
| Stitching without temporal constraint | TBD | TBD |
| OSNet vs transformer ReID | TBD | TBD |
| Hungarian vs agglomerative | TBD | TBD |

### Report accuracy (custom set)

Checks whether the appearance report can be trusted.

| Measure | Value |
|---|---|
| Appearances correctly reported | TBD |
| False appearances (not the target) | TBD |
| Missed appearances | TBD |
| % of false appearances flagged "Needs review" | TBD |
| Start/end time error (median, seconds) | TBD |

### Activity recognition (optional)

| Model | Dataset | mAP / accuracy | Notes |
|---|---|---|---|
| VideoMAE (AVA) | AVA v2.2 val | TBD | |

### Speed

| Video length | Hardware | Processing time | Real-time factor |
|---|---|---|---|
| 10 min | TBD | TBD | TBD |
| 1 hour | TBD | TBD | TBD |

### Headline comparison

> On `<video name>`, the baseline tracker lost the target **N** times; TraceID lost them **M** times.

---

## Failure analysis

`eval/failure_analysis/report.py` finds every point where the target's identity was lost or swapped and produces a report with:

- Frame number and time of the failure
- Frames just before and after, with boxes drawn
- Cause category: occlusion, exit/re-entry, similar clothing, low resolution, lighting/angle change
- Stitching costs of the wrong and correct links

Copy representative failures (with frames) into the **Known limitations** section of the main README.
