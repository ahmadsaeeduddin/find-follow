# TraceID: Find and Follow Anyone in Any Video

> Upload a video, pick a person (by click, reference photo, or text description), and TraceID finds them across the **entire** video, including after long occlusions, exits, and re-entries.

![status](https://img.shields.io/badge/status-in%20development-orange)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-red)
![license](https://img.shields.io/badge/license-MIT-green)

<!-- Replace with a real GIF/video once you have one -->
![demo](docs/assets/demo.gif)

---

## Table of Contents

1. [Why this project](#why-this-project)
2. [Features](#features)
3. [How it works](#how-it-works)
4. [Appearance report](#appearance-report)
5. [Tech stack](#tech-stack)
6. [Repository structure](#repository-structure)
7. [Installation](#installation)
8. [Usage](#usage)
9. [Configuration](#configuration)
10. [Results](#results)
11. [Roadmap](#roadmap)
12. [Known limitations](#known-limitations)
13. [Ethics and privacy](#ethics-and-privacy)
14. [Documentation](#documentation)
15. [License](#license)

---

## Why this project

Off-the-shelf trackers (YOLO + ByteTrack) work well frame to frame, but **lose identity** when a person:

- is occluded by an object or another person,
- leaves the frame and comes back minutes later,
- walks through a crowd of similarly dressed people,
- changes viewing angle or lighting.

TraceID targets this **long-term identity problem**. It combines detection, short-term tracking, appearance re-identification (ReID), and tracklet stitching to maintain one consistent identity for the whole video, and measures exactly how much each component helps.

---

## Features

**Query modes**
- Click a person in any frame
- Upload a reference photo
- Describe them in text ("man in red jacket with a backpack")

**Outputs**
- Video with only the target highlighted
- Appearance timeline (when they enter and leave)
- Trajectory map across the scene
- Auto-exported clips of every appearance
- JSON of all detections, track IDs, and confidence scores
- **Appearance report (PDF/HTML)**: every appearance of the target with timestamp, frame number, annotated key-frame image, confidence score, and an optional description of the activity. See [Appearance report](#appearance-report).

**Engineering highlights**
- Long-term tracklet stitching with appearance, time, and motion constraints
- Face-optional design: works with backs turned, masks, or low resolution; face recognition is an optional boost
- Efficient long-video processing via embedding caching, batching, and frame sampling
- Human-in-the-loop correction: fix one wrong match and the correction propagates through the video
- Failure analysis report showing where and why identity was lost
- Full benchmark and ablation suite

---

## How it works

```
 Input video
     |
     v
 [1] Person Detection (YOLO / RT-DETR)
     |
     v
 [2] Short-term Tracking (ByteTrack / BoT-SORT)  -->  tracklets
     |
     v
 [3] Appearance Embeddings (OSNet / transformer ReID)  -->  per-tracklet fingerprint
     |
     v
 [4] Long-term Tracklet Stitching
     |   - appearance similarity
     |   - temporal plausibility (gap length)
     |   - motion / location plausibility
     v
 [5] Query Matching (click / photo / text via CLIP)
     |
     v
 [6] Activity Understanding (optional: action recognition / VLM captions)
     |
     v
 [7] Output Generation (video, timeline, clips, trajectory, JSON)
     |
     v
 [8] Appearance Report (key frames + timestamps + confidence -> PDF/HTML)
```

1. **Detection**: find every person in each frame.
2. **Short-term tracking**: link detections into short, reliable tracklets.
3. **Appearance embeddings**: one ReID fingerprint per tracklet from its best crops.
4. **Tracklet stitching** (core contribution): merge tracklets into whole-video identities using appearance, time, and motion constraints, solved with Hungarian assignment or constrained clustering.
5. **Query matching**: map the click, photo, or text to one identity.
6. **Activity understanding** (optional): label what the target is doing in each appearance.
7. **Output generation**: highlighted video, timeline, clips, trajectory, JSON.
8. **Appearance report**: a PDF/HTML record of every appearance with frame images.

Stages 1–4 run once per video and are cached; stages 5–8 run per query in seconds. Full details: [docs/architecture.md](docs/architecture.md).

---

## Appearance report

A reviewable, self-contained record of **when and where the target appears**, with a frame image for every appearance:

- **Header**: source video details, SHA-256 hash of the video, the query used, model versions and config
- **Summary**: number of appearances, time on screen, first/last seen, timeline bar, trajectory map
- **Per appearance**: start/end time and frame, annotated key frame + zoomed crop, entry/exit location, identity confidence, optional activity label/caption, review status, link to clip
- **Reliability**: low-confidence entries are flagged **"Needs review"**; every report ends with a limitations statement

Full specification: [docs/architecture.md → Stage 8](docs/architecture.md#stage-8-appearance-report).

---

## Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch, torchvision |
| Detection | Ultralytics YOLO, RT-DETR |
| Tracking | ByteTrack, BoT-SORT |
| ReID | torchreid (OSNet), optional transformer-based ReID |
| Text/image matching | OpenCLIP |
| Segmentation (optional) | SAM 2 |
| Action recognition (optional) | SlowFast / VideoMAE (PyTorchVideo, Hugging Face Transformers) |
| Clip captioning (optional) | Vision-language model (e.g. Qwen2-VL, LLaVA-Video) |
| Report generation | Jinja2 (HTML), WeasyPrint (PDF) |
| Video I/O | OpenCV, FFmpeg, PyAV |
| Clustering/optimization | SciPy, scikit-learn |
| Backend | FastAPI, Celery, Redis |
| Frontend | Next, Tailwind, video timeline scrubber |
| Experiment tracking | Weights & Biases or MLflow |
| Packaging | Docker, docker-compose |
| Testing | pytest |

---

## Repository structure

```
traceid/
├── README.md
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── configs/
│   ├── default.yaml
│   ├── fast.yaml
│   └── accurate.yaml
├── traceid/
│   ├── detection/          # detector wrappers
│   ├── tracking/           # ByteTrack / BoT-SORT integration
│   ├── reid/               # embedding models, crop quality scoring
│   ├── stitching/          # tracklet association (core logic)
│   ├── query/              # click, photo, text matching
│   ├── activity/           # action recognition and clip captioning (optional)
│   ├── output/             # video render, timeline, clips, JSON
│   ├── report/             # key-frame selection, PDF/HTML appearance report
│   │   └── templates/      # Jinja2 report templates
│   ├── correction/         # human-in-the-loop propagation
│   ├── pipeline.py         # end-to-end orchestration
│   └── cli.py
├── api/                    # FastAPI app and job queue workers (see api/README.md)
├── web/                    # Next frontend (see web/README.md)
├── eval/                   # benchmarks, ablations, failure analysis (see eval/README.md)
├── experiments/            # one folder per journal experiment (E001-..., E002-...), plus lab/ UI
├── learning/               # per-component learning notes (concepts, decisions, pitfalls)
├── data/                   # git-ignored: raw videos, annotations, external datasets
├── notebooks/              # exploration and visualization
├── tests/
└── docs/
    ├── assets/
    ├── architecture.md     # how the pipeline works in detail
    ├── configuration.md    # every config option
    ├── ethics.md           # responsible use and safeguards
    ├── plan.md             # build plan and live progress tracker
    ├── journal.md          # research journal: experiments and lessons
    └── research-papers.md  # reading list and paper notes
```

---

## Installation

### Requirements
- Python 3.10+
- NVIDIA GPU with CUDA recommended (CPU works but is slow)
- FFmpeg installed and on your PATH

### Local (uv)

```bash
uv sync                      # creates .venv with CUDA PyTorch (see pyproject.toml), ultralytics, dev tools
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Run detection on a video (boxes are cached under `cache/<video>/detection/<key>/`):

```bash
uv run python -m traceid.detection --video data/raw/v01.mp4 --render
```

### Docker

```bash
docker-compose up --build
# Frontend: http://localhost:3000
# API docs: http://localhost:8000/docs
```

---

## Usage

### Command line

**1. Process a video (one-time, caches tracklets and embeddings):**
```bash
traceid process --video input.mp4 --config configs/default.yaml --out runs/demo
```

**2. Query by click (frame number and pixel coordinates):**
```bash
traceid query --run runs/demo --click 120 640 360
```

**3. Query by reference photo:**
```bash
traceid query --run runs/demo --photo person.jpg
```

**4. Query by text:**
```bash
traceid query --run runs/demo --text "man in red jacket with a backpack"
```

**5. Generate the appearance report (after a query):**
```bash
traceid report --run runs/demo --format pdf            # or html
traceid report --run runs/demo --format pdf --activity # include action labels / captions
traceid report --run runs/demo --query q_01            # a specific query (default: latest)
```

Each query gets an ID (`q_01`, `q_02`, ...) and its own folder, so earlier results are kept. **Outputs** are written to `runs/demo/queries/<query_id>/results/`:

```
highlighted.mp4
timeline.json
trajectory.png
clips/
tracks.json
report.pdf          # appearance report
report.html
evidence/           # annotated key frames and crops used in the report
  appearance_001_keyframe.jpg
  appearance_001_crop.jpg
  ...
```

### Web app

1. Start the stack with `docker-compose up`.
2. Upload a video.
3. Click the person, upload a photo, or type a description.
4. Scrub the timeline, review matches, and correct any mistakes. Corrections re-propagate automatically.
5. Click **Generate report** to download the PDF/HTML appearance report.

Details: [web/README.md](web/README.md). REST API: [api/README.md](api/README.md).

---

## Configuration

Key options in `configs/default.yaml`:

```yaml
detector:
  model: yolov8m
tracker:
  type: bytetrack          # bytetrack | botsort
reid:
  model: osnet_x1_0
stitching:
  method: hungarian        # hungarian | agglomerative
  max_gap_seconds: 600
activity:
  enabled: false
report:
  format: pdf
  min_confidence: 0.6      # below this, entries are flagged "Needs review"
```

Every option, with defaults and presets: [docs/configuration.md](docs/configuration.md).

---

## Results

> Fill with measured numbers. Full tables (ablations, speed, report accuracy) and how to reproduce them: [eval/README.md](eval/README.md).

| Method | HOTA | IDF1 | ID Switches | FPS |
|---|---|---|---|---|
| ByteTrack baseline | TBD | TBD | TBD | TBD |
| + ReID matching | TBD | TBD | TBD | TBD |
| + Tracklet stitching | TBD | TBD | TBD | TBD |
| **TraceID (full)** | TBD | TBD | TBD | TBD |

> On `<video name>`, the baseline tracker lost the target **N** times; TraceID lost them **M** times.

---

## Roadmap

| Sr | Goal | Deliverable |
|---|---|---|
| 1 | Detection + ByteTrack baseline | Baseline metrics, ID switch count |
| 2 | ReID embeddings and appearance matcher | Embedding cache, Market-1501 score |
| 3 | Tracklet stitching, DanceTrack/MOT evaluation | Stitching module, first ablation table |
| 4 | Query modes (click, photo, text) and web UI | Working end-to-end demo |
| 5 | Appearance report with key frames; optional activity recognition | `report.pdf` with annotated frames, timestamps, confidence |
| 6 | Optimization, full ablations, docs | Final README, benchmark tables, demo video |

**Stretch goals:** multi-camera tracking, SAM 2 segmentation, online (streaming) mode, gait/pose features.

Detailed deliverables and live progress: [docs/plan.md](docs/plan.md).

---

## Known limitations

- Heavily similar clothing (uniforms) reduces appearance discrimination.
- Very low resolution or extreme camera angle changes degrade ReID.
- Text queries are less precise than click or photo queries.
- Long videos with thousands of people increase stitching cost.
- Activity labels and captions are model estimates; they are often wrong for subtle, short, or partly occluded actions.
- The appearance report shows model matches, not verified identity. Unreviewed low-confidence entries can be wrong.

Document actual failure cases you observe here, with example frames.

---

## Ethics and privacy

Person re-identification can be misused for surveillance. This project is intended for research, education, and consented use cases such as personal footage, sports analysis, and film editing.

- Do not use it on footage of people without a lawful basis and appropriate consent.
- Face recognition is **disabled by default** and must be explicitly enabled.
- Privacy mode blurs non-target individuals and is **on by default**.
- The appearance report is a review aid, not proof of identity or behaviour.

Full policy, safeguards, and legal notes: [docs/ethics.md](docs/ethics.md).

---

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline internals, stitching algorithm, report specification, data model |
| [docs/configuration.md](docs/configuration.md) | Every config option with defaults |
| [docs/ethics.md](docs/ethics.md) | Intended uses, safeguards, data handling, legal notes |
| [docs/plan.md](docs/plan.md) | Build plan, deliverables, progress, decisions, changelog |
| [docs/journal.md](docs/journal.md) | Research journal: experiments, hypotheses, results, failure taxonomy, lessons |
| [docs/research-papers.md](docs/research-papers.md) | Reading list by pipeline stage, with guiding questions and paper notes |
| [learning/README.md](learning/README.md) | Per-component learning notes: what each part uses, concepts, decisions, pitfalls, self-checks |
| [api/README.md](api/README.md) | REST API endpoints, payloads, running the backend |
| [web/README.md](web/README.md) | Web app pages, components, running the frontend |
| [eval/README.md](eval/README.md) | Datasets, metrics, benchmarks, ablations, failure analysis |

---

## License

MIT License. See [LICENSE](LICENSE). Model weights and datasets are subject to their own licenses.

---

## Contributing

Issues and pull requests are welcome. Please run `pytest` and `ruff check .` before submitting, and update [docs/plan.md](docs/plan.md) when you finish a deliverable.
