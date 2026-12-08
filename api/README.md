# TraceID API

FastAPI service that exposes the TraceID pipeline over HTTP. Long-running work (processing, report generation) runs in Celery workers with Redis as the broker.

> Status: planned. Update this file when endpoints or payloads change. FastAPI also serves live, auto-generated docs at `http://localhost:8000/docs`.

---

## Architecture

```
 Web app ──HTTP──► FastAPI (api/main.py) ──enqueue──► Redis ──► Celery worker(s)
                         │                                         │
                         └──────── reads/writes ──► runs/ storage ◄┘
```

- **FastAPI**: validates requests, stores uploads, enqueues jobs, serves results.
- **Celery workers**: run `traceid.pipeline` (GPU). One job per video at a time.
- **Redis**: job queue and progress reporting.
- **Storage**: local `runs/` directory (same layout as the CLI, see [architecture.md](../docs/architecture.md#run-directory-and-caching)).

### Layout

```
api/
├── main.py           # FastAPI app and routers
├── routes/           # videos, queries, corrections, reports
├── schemas.py        # Pydantic request/response models
├── tasks.py          # Celery tasks wrapping traceid.pipeline
├── storage.py        # upload and results file handling
└── settings.py       # environment configuration
```

---

## Running

### With Docker (recommended)

```bash
docker-compose up --build
# API docs: http://localhost:8000/docs
```

### Locally

```bash
redis-server
uvicorn api.main:app --reload --port 8000
celery -A api.tasks worker --loglevel=info --concurrency=1
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `TRACEID_RUNS_DIR` | `./runs` | Where uploads and results are stored |
| `TRACEID_CONFIG` | `configs/default.yaml` | Default pipeline config |
| `REDIS_URL` | `redis://localhost:6379/0` | Celery broker and result backend |
| `MAX_UPLOAD_MB` | `2048` | Maximum upload size |
| `RETENTION_DAYS` | `7` | Uploads and results are deleted after this many days (see [ethics.md](../docs/ethics.md)) |
| `CORS_ORIGINS` | `http://localhost:3000` | Allowed frontend origins |

---

## Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/videos` | Upload a video and start processing |
| GET | `/api/v1/videos/{id}/status` | Processing progress |
| POST | `/api/v1/videos/{id}/query` | Query by click, photo, or text |
| POST | `/api/v1/videos/{id}/correct` | Submit a correction |
| GET | `/api/v1/videos/{id}/results` | List or download outputs |
| POST | `/api/v1/videos/{id}/report` | Generate the appearance report |
| GET | `/api/v1/videos/{id}/report` | Download the generated report |
| DELETE | `/api/v1/videos/{id}` | Delete the video and all derived data |

### POST `/api/v1/videos`

Multipart upload.

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | file | yes | Video file (mp4, mov, mkv, avi) |
| `config` | str | no | Preset name: `default`, `fast`, `accurate` |

Response `202 Accepted`:

```json
{ "id": "vid_8f3a2c", "status": "queued" }
```

### GET `/api/v1/videos/{id}/status`

```json
{
  "id": "vid_8f3a2c",
  "status": "processing",
  "stage": "embeddings",
  "progress": 0.62,
  "error": null
}
```

`status` is one of `queued`, `processing`, `ready`, `failed`. `stage` is one of `detection`, `tracking`, `embeddings`, `stitching`.

### POST `/api/v1/videos/{id}/query`

One of three bodies:

```json
{ "mode": "click", "frame": 120, "x": 640, "y": 360 }
```

```json
{ "mode": "text", "text": "man in red jacket with a backpack" }
```

Photo query is multipart: `mode=photo` and `file=<image>`.

Response:

```json
{
  "query_id": "q_01",
  "target_identity": 14,
  "candidates": [
    { "identity_id": 14, "score": 0.91, "thumbnail_url": "/api/v1/videos/vid_8f3a2c/thumbs/14.jpg" },
    { "identity_id": 3,  "score": 0.62, "thumbnail_url": "/api/v1/videos/vid_8f3a2c/thumbs/3.jpg" }
  ],
  "appearances": [
    { "index": 1, "start_time": 12.4, "end_time": 31.0, "confidence": 0.97, "review_status": "auto" }
  ]
}
```

### POST `/api/v1/videos/{id}/correct`

```json
{ "query_id": "q_01", "action": "reject", "appearance_index": 4 }
```

`action` is `accept`, `reject`, or `add`. For `add`, send `frame`, `x`, `y` instead of `appearance_index`. Returns the updated appearance list.

### POST `/api/v1/videos/{id}/report`

```json
{ "query_id": "q_01", "format": "pdf", "activity": false }
```

Response `202 Accepted` with a job ID; poll `/status` or `GET /report?query_id=q_01` (returns `409` until ready).

### GET `/api/v1/videos/{id}/report`

`?query_id=q_01` selects the query's report; without it, the latest query is used.

### GET `/api/v1/videos/{id}/results`

Each query keeps its own outputs (see [architecture.md](../docs/architecture.md#run-directory-and-caching)), so results are addressed by query.

| Parameter | Description |
|---|---|
| `query_id` | Which query's outputs to return. Defaults to the latest query. |
| `file` | A file name from the list, e.g. `timeline.json`. Without it, returns the JSON list of available files. |

---

## Errors

| Code | When |
|---|---|
| `400` | Invalid body, unsupported file type |
| `404` | Unknown video, query, or file |
| `409` | Video not ready yet, or report still generating |
| `413` | Upload too large |
| `500` | Pipeline failure (details in `/status` → `error`) |

---

## Testing

```bash
pytest tests/api
```
