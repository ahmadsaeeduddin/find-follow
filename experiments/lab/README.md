# TraceID Lab

A small local web UI for experimenting: pick people in a video, track them, and keep every run so it can be reopened or re-run with different settings.

## Run it

From the repo root:

```bash
uv sync                                   # installs the lab group (fastapi, uvicorn, ffmpeg)
uv run python experiments/lab/server.py   # then open http://localhost:8765
```

## How it works

1. **Upload** a video. It is re-encoded to H.264 at a constant frame rate (bundled ffmpeg) so the browser can play it and frame numbers match exactly. Stored in `data/uploads/<id>/`.
2. **Select targets**: pause on any frame, drag a box around a person, name it. Add as many as you want, on any frames.
3. **Run tracking**: detection (cached in `cache/<video>/detection/`), then ByteTrack (cached in `cache/<video>/tracking/`). Each drawn box is matched to the track that overlaps it most (IoU ≥ 0.3) on that frame.
4. **Results**: the video shows each target's box and track ID, a timeline shows when each target was followed, and "show all tracks" draws every other track ID too.
5. **Runs** are saved in `cache/runs/<run_id>/` (`run.json`, `result.json`, thumbnails). Open one to review it, or **Re-run** it with the current settings. Detection is reused from the cache when the detector settings are unchanged, so re-runs that only change tracking are fast.

## What to look for

The tracker here is the **off-the-shelf baseline**: a target is followed only while its ByteTrack ID survives. Turn on "show all tracks" and watch what happens after an occlusion or a re-entry: the person usually gets a **new** ID, and the target's timeline ends. Each of those moments is a failure for the journal's failure taxonomy (E001).

## Files

| File | What it does |
|---|---|
| `server.py` | FastAPI server: uploads, runs pipeline in a background worker, serves results |
| `static/index.html` | Page layout |
| `static/style.css` | Theme |
| `static/app.js` | Player, frame stepping, box drawing, runs, timeline |
