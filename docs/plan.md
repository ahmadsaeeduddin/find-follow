# TraceID Build Plan and Progress

The live tracker for the project. **Update this file whenever something is done, started, or changed**: tick the deliverable, set the status, fill in the result, and add a line to the [changelog](#changelog).

**Status legend:** ⬜ Not started · 🟨 In progress · ✅ Done · ⏸️ Blocked · ❌ Dropped

---

## Overview

| # | Milestone | Status | Started | Finished |
|---|---|---|---|---|
| 0 | Project setup and documentation | 🟨 In progress | 2026-12-08 | |
| 1 | Detection + ByteTrack baseline | 🟨 In progress | 2026-12-08 | |
| 2 | ReID embeddings and appearance matcher | ⬜ Not started | | |
| 3 | Tracklet stitching + DanceTrack/MOT evaluation | ⬜ Not started | | |
| 4 | Query modes (click, photo, text) and web UI | ⬜ Not started | | |
| 5 | Appearance report + optional activity recognition | ⬜ Not started | | |
| 6 | Optimization, full ablations, final docs | ⬜ Not started | | |

---

## Milestone 0: Project setup and documentation

**Goal:** a repo that someone else could pick up and understand.

| Deliverable | Status | Notes |
|---|---|---|
| README with vision, features, pipeline, roadmap | ✅ | |
| Appearance report feature designed and documented | ✅ | See [architecture.md](architecture.md#stage-8-appearance-report) |
| `docs/architecture.md` | ✅ | |
| `docs/configuration.md` | ✅ | Planned schema |
| `docs/ethics.md` | ✅ | |
| `docs/plan.md` (this file) | ✅ | |
| `api/README.md`, `web/README.md`, `eval/README.md` | ✅ | |
| `LICENSE` file (MIT) | ⬜ | README already links to it |
| `pyproject.toml`, package skeleton (`traceid/…`) | ✅ | uv project; CUDA PyTorch via `tool.uv.sources` |
| `.gitignore` (`runs/`, `data/`, weights, videos) | ✅ | Also `cache/`, `experiments/*/outputs/` |
| `git init` + first commit | ⬜ | |
| pytest + ruff set up, CI workflow | ⬜ | |

**Done when:** `pip install -e .` works, `pytest` and `ruff check .` pass on an empty skeleton.

---

## Milestone 1: Detection + ByteTrack baseline

**Goal:** a working baseline and its numbers, so every later improvement can be measured against it.

| Deliverable | Status | Notes |
|---|---|---|
| Video reader (PyAV/OpenCV) with frame stride and batching | ✅ | `traceid/io/video.py` (OpenCV), per-frame timestamps for VFR video |
| Detector wrapper (YOLO, RT-DETR) behind one interface | ✅ | `traceid/detection/`; first run: yolov8m fp16, ~39 frames/s on RTX 4060 (vtest.avi) |
| ByteTrack integration → tracklets | 🟨 | `traceid/tracking/bytetrack.py`: Ultralytics BYTETracker fed from cached detections; not yet run |
| Lab UI: upload, draw/name targets, run, saved runs | 🟨 | `experiments/lab/`; written, not yet run |
| BoT-SORT integration | ⬜ | |
| Run directory + caching (`detections.parquet`, `tracklets.parquet`) | 🟨 | Detection cached under `cache/<video>/detection/<key>/`; tracklets pending |
| `traceid process` CLI command | ⬜ | For now: `python -m traceid.detection` |
| Debug render: all tracks drawn on video | 🟨 | Detections render done (`--render`); tracks pending |
| Tests for video reader, cache, detection | ⬜ | |
| TrackEval wrapper (HOTA, IDF1, MOTA, ID switches) | ⬜ | |
| MOT17 / DanceTrack data prep scripts | ⬜ | |
| **Baseline metrics recorded** in [eval/README.md](../eval/README.md) | ⬜ | |

**Done when:** baseline row of the main results table is filled with real numbers.

**Results:**
- HOTA: –
- IDF1: –
- ID switches: –
- FPS: –

---

## Milestone 2: ReID embeddings and appearance matcher

| Deliverable | Status | Notes |
|---|---|---|
| Crop quality scoring (sharpness, size, occlusion, score) | ⬜ | |
| OSNet embedding via torchreid | ⬜ | |
| Quality-weighted aggregation per tracklet | ⬜ | |
| Embedding cache (`embeddings.npy`) | ⬜ | |
| Market-1501 evaluation of the ReID model (mAP, Rank-1) | ⬜ | |
| Optional transformer ReID model | ⬜ | |
| "+ ReID matching" row of results table | ⬜ | |

**Done when:** ReID score on Market-1501 recorded and "+ ReID matching" row filled.

**Results:**
- Market-1501 mAP / Rank-1: –

---

## Milestone 3: Tracklet stitching (core contribution)

| Deliverable | Status | Notes |
|---|---|---|
| Pairwise cost: appearance + temporal + motion | ⬜ | |
| Hard constraints (overlap, max gap, max appearance distance) | ⬜ | |
| Hungarian successor-assignment solver | ⬜ | |
| Agglomerative clustering solver with cannot-links | ⬜ | |
| Identity confidence per link / appearance | ⬜ | `1 - cost/link_threshold`, weakest link on max spanning tree from anchor; see [architecture.md](architecture.md#identity-confidence) |
| Custom long-occlusion set: 10 annotated videos | ⬜ | CVAT, MOT 1.1 export |
| "+ Tracklet stitching" row of results table | ⬜ | |
| First ablation table | ⬜ | |
| Failure analysis script with example frames | ⬜ | |

**Done when:** stitching beats the ReID-only row on IDF1 and identity losses / video, measured on the custom set.

**Results:**
- IDF1 (custom set): baseline – → TraceID –
- Identity losses / video: baseline – → TraceID –

---

## Milestone 4: Query modes and web UI

| Deliverable | Status | Notes |
|---|---|---|
| Click query | ⬜ | |
| Photo query | ⬜ | |
| Text query (OpenCLIP) | ⬜ | |
| `traceid query` CLI command | ⬜ | Each query gets an ID and its own `queries/<query_id>/` folder |
| Outputs: highlighted video, timeline, clips, trajectory, tracks.json | ⬜ | |
| Privacy mode (blur others / blur target) | ⬜ | Default `blur_others` |
| Human-in-the-loop correction (accept / reject / add) + partial re-stitching | ⬜ | Re-stitching always uses the constrained agglomerative solver |
| FastAPI app + Celery worker + Redis | ⬜ | See [api/README.md](../api/README.md) |
| Next.js web app: upload, query, review, timeline | ⬜ | See [web/README.md](../web/README.md) |
| Docker + docker-compose | ⬜ | |

**Done when:** upload → click a person → review timeline → correct one mistake works end to end in the browser.

---

## Milestone 5: Appearance report + activity recognition

| Deliverable | Status | Notes |
|---|---|---|
| Appearance segmentation (group detections into on-screen segments) | ⬜ | |
| Key-frame selection + annotated frame and crop saved to `evidence/` | ⬜ | |
| Entry / exit frame thumbnails | ⬜ | |
| SHA-256 of source video + config/model snapshot in header | ⬜ | |
| HTML report template (Jinja2) | ⬜ | |
| PDF export (WeasyPrint) | ⬜ | |
| "Needs review" flag + review status from corrections | ⬜ | |
| Limitations statement in every report | ⬜ | |
| `traceid report` CLI command | ⬜ | |
| Report API endpoints + web report page | ⬜ | |
| Action recognition (VideoMAE / SlowFast, AVA) per appearance window | ⬜ | Optional |
| VLM captioning per clip | ⬜ | Optional |
| Report accuracy table on custom set | ⬜ | See [eval/README.md](../eval/README.md#report-accuracy-custom-set) |

**Done when:** a report for a test video lists every appearance with a correct key frame, time, and confidence, and every false appearance in the test is flagged "Needs review".

---

## Milestone 6: Optimization, ablations, final docs

| Deliverable | Status | Notes |
|---|---|---|
| Profiling and speed-up (batching, stride, caching, fp16) | ⬜ | |
| Speed table (10 min, 1 hour videos) | ⬜ | |
| Full ablation table | ⬜ | |
| Known limitations with real failure frames in README | ⬜ | |
| Demo GIF (`docs/assets/demo.gif`) and demo video | ⬜ | |
| All TBDs removed from README and eval/README | ⬜ | |
| Headline comparison sentence filled | ⬜ | |

**Done when:** no TBD left anywhere; a new user can reproduce the main results from the README.

---

## Stretch goals

| Goal | Status | Notes |
|---|---|---|
| Multi-camera tracking across several videos | ⬜ | |
| SAM 2 pixel-accurate segmentation of the target | ⬜ | |
| Online (streaming) mode for live video | ⬜ | |
| Gait or pose features as an extra identity cue | ⬜ | |
| Learned stitching weights | ⬜ | |
| Calibrated identity confidence | ⬜ | |

---

## Decisions

Record design decisions so they are not re-argued later.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-08 | Appearance report is a "review aid", always showing confidence and review status | Matches are probabilistic; avoid presenting them as proof |
| 2026-12-08 | Activity recognition is optional and off by default | Slow and less reliable than identity tracking |
| 2026-12-08 | Identity confidence: `link_conf = clip(1 - cost/link_threshold, 0, 1)`; appearance confidence = weakest link on the max spanning tree path from the anchor tracklet × anchor confidence; stitching weights normalised to sum to 1 | The "Needs review" flag needs a defined score. The spanning tree works for both solvers. Uncalibrated for now; `min_confidence` is tuned on the custom set |
| 2026-12-08 | `output.privacy_mode` defaults to `blur_others` everywhere (CLI, API, web review page) | The config said `none` and the web docs said blur. Blurring by default is the safer choice |
| 2026-12-08 | Each query keeps its outputs in `runs/<run_id>/queries/<query_id>/`; CLI and API take a query ID (default: latest) | A single `results/` folder let a new query overwrite an earlier query's report |
| 2026-12-08 | Use uv for environments and running (`uv sync`, `uv run`) | Reproducible lockfile; CUDA PyTorch pinned via the PyTorch index |
| 2026-12-08 | Detector saves every person box down to score 0.05; thresholds are applied when loading. NMS IoU 0.7 instead of 0.5 | ByteTrack's second pass needs low-score boxes; thresholds can be tuned without re-running YOLO; low NMS IoU deletes partly hidden people |
| 2026-12-08 | `stitching.method` picks the first-pass solver only; re-stitching after a correction always uses constrained agglomerative clustering | Hungarian only links neighbours in time, so it cannot enforce must-link or cannot-link between tracklets far apart in time |

---

## Changelog

Newest first. One line per meaningful change.

| Date | Change |
|---|---|
| 2026-12-08 | Added `learning/` notes (setup, video I/O, detection, caching, ByteTrack, lab UI); fixed lab UI box drawing (`[hidden]` CSS) and ruff errors |
| 2026-12-08 | Lab UI (`experiments/lab/`: FastAPI + HTML/CSS/JS) for selecting targets by box, tracking with the ByteTrack baseline, and saving/reopening runs in `cache/runs/`; ByteTrack stage on cached detections |
| 2026-12-08 | Project skeleton (uv, `traceid/` stage packages, `.gitignore`); detection component (video reader, YOLO wrapper, cached run, render, CLI); first run on `vtest.avi` |
| 2026-12-08 | Added `docs/journal.md` (experiment log, failure taxonomy, E001–E004 planned) and `docs/research-papers.md` (reading list by stage); added `experiments/` and `data/` to the repo layout |
| 2026-12-08 | Doc review fixes: defined identity confidence formula, privacy default `blur_others`, per-query output folders, agglomerative re-stitching for corrections, fixed `api/main.py` typo |
| 2026-12-08 | Split docs out of README: architecture, configuration, ethics, plan, api/web/eval READMEs |
| 2026-12-08 | Added appearance report (key frames, timestamps, confidence) and optional activity recognition to the design |
| 2026-12-08 | Initial README with vision, pipeline, and roadmap |
