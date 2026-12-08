# Configuration Reference

TraceID is configured with YAML files in `configs/`. Every option is listed here with its default and meaning.

> Status: this is the **planned** schema. Update this file whenever an option is added, renamed, or its default changes.

---

## Presets

| File | Use it for |
|---|---|
| `configs/default.yaml` | Balanced speed and accuracy |
| `configs/fast.yaml` | Long videos, CPU, quick previews (smaller detector, higher frame stride) |
| `configs/accurate.yaml` | Benchmarks and final reports (larger models, stride 1, agglomerative stitching) |

Select one with `--config`:

```bash
traceid process --video input.mp4 --config configs/accurate.yaml --out runs/demo
```

Override single values on the command line (planned):

```bash
traceid process --video input.mp4 --config configs/default.yaml --set stitching.method=agglomerative
```

---

## `detector`

| Key | Type | Default | Description |
|---|---|---|---|
| `model` | str | `yolov8m` | Detector weights: `yolov8n/s/m/l/x`, `yolo11*`, `rtdetr-l` |
| `conf_floor` | float | `0.05` | Lowest score saved to the cache. Kept low on purpose: the tracker and ReID apply their own thresholds when loading, so thresholds can be tuned without re-running the detector |
| `iou_threshold` | float | `0.7` | NMS IoU threshold. Lower values delete people who are partly hidden behind someone else |
| `imgsz` | int | `640` | Inference resolution. Larger helps small, distant people but is slower |
| `device` | str | `auto` | `auto`, `cuda`, `cuda:0`, `cpu` |

## `tracker`

| Key | Type | Default | Description |
|---|---|---|---|
| `type` | str | `bytetrack` | `bytetrack` or `botsort` |
| `max_age` | int | `30` | Frames a lost track is kept before ending the tracklet |
| `match_threshold` | float | `0.8` | Association threshold; stricter = fewer ID swaps, more breaks |

## `reid`

| Key | Type | Default | Description |
|---|---|---|---|
| `model` | str | `osnet_x1_0` | ReID model (torchreid name) or a transformer ReID checkpoint |
| `crops_per_tracklet` | int | `8` | Crops sampled per tracklet |
| `min_crop_quality` | float | `0.5` | Crops below this quality score are skipped |
| `aggregation` | str | `quality_weighted_mean` | `mean` or `quality_weighted_mean` |

## `stitching`

See [architecture.md](architecture.md#stage-4-tracklet-stitching) for the cost formula. The weights are normalised to sum to 1 when the config loads, so only their ratios matter.

| Key | Type | Default | Description |
|---|---|---|---|
| `method` | str | `hungarian` | `hungarian` or `agglomerative`. Solver for the first pass only. Re-stitching after a correction always uses `agglomerative` |
| `appearance_weight` | float | `0.6` | Weight of appearance distance |
| `temporal_weight` | float | `0.2` | Weight of gap length |
| `motion_weight` | float | `0.2` | Weight of exit/entry implausibility |
| `max_gap_seconds` | float | `600` | Tracklets further apart than this are never linked |
| `max_appearance_distance` | float | `0.5` | Hard cut-off on cosine distance |
| `link_threshold` | float | `0.45` | Cost above which "no link" is preferred |
| `use_face` | bool | `false` | Add face similarity to the cost (see [ethics.md](ethics.md)) |
| `face_weight` | float | `0.2` | Used only when `use_face: true` |

## `query`

| Key | Type | Default | Description |
|---|---|---|---|
| `clip_model` | str | `ViT-B-32` | OpenCLIP model for text queries |
| `top_k` | int | `5` | Candidate identities returned for photo and text queries |

## `activity`

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `false` | Run action recognition on the target's appearances |
| `model` | str | `videomae_base_ava` | Action recognition model |
| `window_seconds` | float | `4.0` | Long appearances are split into windows of this length |
| `top_k` | int | `3` | Action labels kept per window |
| `captioning` | bool | `false` | Also generate free-text captions with a VLM (slow) |
| `caption_model` | str | `qwen2-vl-2b` | VLM used when `captioning: true` |

## `output`

| Key | Type | Default | Description |
|---|---|---|---|
| `render_video` | bool | `true` | Write `highlighted.mp4` |
| `privacy_mode` | str | `blur_others` | `blur_others`, `blur_target`, `none`. Applies to the rendered video, clips, and report key frames. The web review page uses the same default (see [ethics.md](ethics.md)) |
| `export_clips` | bool | `true` | Write one clip per appearance |
| `clip_padding_seconds` | float | `1.0` | Extra time before and after each clip |

## `report`

| Key | Type | Default | Description |
|---|---|---|---|
| `format` | str | `pdf` | `pdf` or `html` |
| `min_confidence` | float | `0.6` | Entries below this are flagged "Needs review". The confidence is uncalibrated (see [architecture.md](architecture.md#identity-confidence)); tune this value on the custom long-occlusion set |
| `keyframes_per_appearance` | int | `1` | Key frames saved per appearance |
| `include_entry_exit_frames` | bool | `true` | Also include entry and exit thumbnails |
| `include_crops` | bool | `true` | Include zoomed crops of the target |
| `hash_source_video` | bool | `true` | Put the video's SHA-256 in the report header |

## `performance`

| Key | Type | Default | Description |
|---|---|---|---|
| `frame_stride` | int | `2` | Process every Nth frame |
| `batch_size` | int | `32` | Batch size for detector and ReID |
| `cache_embeddings` | bool | `true` | Reuse cached tracklets and embeddings across queries |
| `num_workers` | int | `4` | Frame decoding workers |

---

## Full default file

```yaml
detector:
  model: yolov8m
  conf_floor: 0.05
  iou_threshold: 0.7
  imgsz: 640
  device: auto

tracker:
  type: bytetrack
  max_age: 30
  match_threshold: 0.8

reid:
  model: osnet_x1_0
  crops_per_tracklet: 8
  min_crop_quality: 0.5
  aggregation: quality_weighted_mean

stitching:
  method: hungarian
  appearance_weight: 0.6
  temporal_weight: 0.2
  motion_weight: 0.2
  max_gap_seconds: 600
  max_appearance_distance: 0.5
  link_threshold: 0.45
  use_face: false
  face_weight: 0.2

query:
  clip_model: ViT-B-32
  top_k: 5

activity:
  enabled: false
  model: videomae_base_ava
  window_seconds: 4.0
  top_k: 3
  captioning: false
  caption_model: qwen2-vl-2b

output:
  render_video: true
  privacy_mode: blur_others
  export_clips: true
  clip_padding_seconds: 1.0

report:
  format: pdf
  min_confidence: 0.6
  keyframes_per_appearance: 1
  include_entry_exit_frames: true
  include_crops: true
  hash_source_video: true

performance:
  frame_stride: 2
  batch_size: 32
  cache_embeddings: true
  num_workers: 4
```

---

## Cache invalidation

Each stage stores a hash of its config section in `runs/<run_id>/meta.json`. Changing a section re-runs that stage and every later stage; earlier stages are reused. For example, changing `stitching.method` re-runs stitching only; changing `reid.model` re-runs embeddings and stitching.
