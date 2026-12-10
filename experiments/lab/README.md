# TraceID Lab

The local web UI where every stage of the pipeline can be seen: pick people in a video, follow them through the whole video, and see *why* each piece of their identity was linked. Every run is kept, so it can be reopened or re-run with other settings.

## Run it

From the repo root:

```bash
uv sync                                   # installs the lab group (fastapi, uvicorn, ffmpeg)
uv run python experiments/lab/server.py   # then open http://localhost:8765
```

The first run downloads the OSNet-AIN weights (about 9 MB, checksum verified) into `weights/`.

## The four stages

| # | Stage | What it does | Code | Cached in |
|---|---|---|---|---|
| 1 | Detect | YOLO finds every person in every frame | `traceid/detection/` | `cache/<video>/detection/<key>/` |
| 2 | Track | ByteTrack joins boxes into **tracklets**: unbroken runs of one person. A tracklet ends whenever the tracker loses the person | `traceid/tracking/bytetrack.py` | `cache/<video>/tracking/<key>/` |
| 3 | Describe | For each tracklet: the clearest crops (quality score), an OSNet **appearance gallery** (cue 1), upper/lower **clothing colours** and **accessories** (cue 3), and where and when it starts and ends (for cue 6) | `traceid/reid/` | `cache/<video>/reid/<key>/` |
| 4 | Link | From the tracklet your box matched, add the cheapest next tracklet before and after, while the cost is under the threshold | `traceid/stitching/` | per run, in `result.json` |

Each stage's cache key is a hash of its settings and its input's key, so changing only the linking settings re-runs only stage 4 (milliseconds). Changing the appearance model re-runs stages 3 and 4, and so on.

### The link cost

```
cost = w_app·d_app + w_colour·d_colour + w_time·c_time + w_motion·c_motion      (weights sum to 1)
```

| Term | Cue | Meaning |
|---|---|---|
| `d_app` | 1 | from the 3 best cosine similarities between the two galleries, so a front view can match a front view. By default features are centred on the video's average person first |
| `d_colour` | 3 | Bhattacharyya distance of upper- and lower-body colour histograms |
| `c_time` | 6 | `1 − exp(−gap / 10 s)`: 0.2 s costs 0.02, 10 s costs 0.63, 40 s costs 0.98 |
| `c_motion` | 6 | surprise: how far from where they were heading they reappear, against an uncertainty that grows with the gap. Leaving and re-entering at the frame edge gets a fixed small cost instead |

Hard rules reject a candidate outright: it overlaps the chain in time, the gap is too long, it is too far to walk there in time, or it looks too different. Link confidence is `1 − cost/threshold`, and a tracklet's confidence is the weakest link between it and the tracklet you picked.

The first versions (linear time cost, distance ÷ reachable distance) are still in Settings: they made a 41 s gap cheaper than a 0.2 s one (journal E005), and keeping them lets you measure the fix.

### Solvers

| Solver | How it works | Weakness |
|---|---|---|
| Greedy chain | from your tracklet, add the cheapest next one, forward and backward | a wrong link can't be undone and strands everything it skipped |
| Greedy + gap filling (default) | then insert skipped tracklets that link well to both sides | still can't undo a wrong link |
| Global assignment | give every tracklet in the video at most one successor, minimising the total cost (Hungarian / Jonker-Volgenant) | compares single tracklets, not the growing multi-view gallery |

### Trackers

ByteTrack (the baseline), BoT-SORT, and BoT-SORT + OSNet, which first embeds every detection (`cache/<video>/detfeat/`) so frame-to-frame matching can use appearance. "Weigh overlap by detection score" (`fuse_score`) is what broke #3 into #27 in E005: try it off.

**Cutting at holes.** When a tracker finds a lost track again, it goes by position only, so it can pick up someone else (E007: #27 came back on a different man after 1.7 s behind a sign). After tracking, every tracklet is cut wherever it was lost for more than "Cut a tracklet where it was lost for more than" (default 1 s; 0 = never). The part after the cut gets a new number, and linking decides with all its cues whether it is the same person. The Pipeline tab lists every cut. Runs made before this setting existed open with it at 0, so they reproduce exactly.

## Exporting a video

Runs store numbers, not video: the browser draws each run's boxes live over the one copy of the video. To keep or share a run as a file, press **Export video** under the player (Review mode). It writes `cache/runs/<run>/render.mp4` with each person's boxes, name, track number and confidence burned in, plus a corner panel showing who is visible. With **Other tracks** ticked it also draws everyone else in grey (a separate file, `render_all.mp4`). It is made once per run, then **Download video** just fetches the file. Deleting the run deletes it too.

## Measuring: labels and scores

Without ground truth, "better" means "looks better on one screenshot". The lab can score every run:

1. Open a run. In **People**, press **Label this person**. The list starts with what the run linked. Tick every tracklet that really is them, in the list or by clicking their box on the video. "Hide tracklets on screen at the same time" removes ones that cannot be them. **Save labels**.
2. Labels are saved as boxes per frame in `data/uploads/<video>/labels.json`, so they stay valid when the detector or tracker changes every track id.
3. Every run of the video is now scored per person:
   - **IDF1**: frame-level identity F1 (both mistakes and misses count).
   - **Right**: of the frames shown as the person, how many really are them.
   - **Found**: of the person's real frames, how many were found.
   - **Wrong**: tracklets of someone else linked in (a 1 s mistake counts as much as a 10 s one).
4. The **Scores** tab lists every run with these numbers, so a row-by-row ablation reads straight off it. On the timeline a thin band under each lane shows where the person really is, and wrongly linked tracklets get a red outline.
5. **Scores** also shows, for the open run, whether each cue can tell people apart: histograms of its distances for same-person and different-person pairs, the AUC, and the best cut-off. Pairs on screen together are certainly different people; your labels give the same-person pairs across gaps.

## Using the UI

1. **Upload** a video. It is re-encoded to H.264 at a constant frame rate (bundled ffmpeg) so the browser can play it and frame numbers match exactly. Stored in `data/uploads/<id>/`.
2. **Pick people**: pause on any frame, drag a box around a person, and name them. A box around part of a person (shoes, a jacket) also works, as long as it sits inside their box.
3. **Run**. The strip at the top shows each stage: running, done (with its time), or reused from the cache (hollow dot).
4. **Review**:
   - **Video**: each person's box with name, tracklet number and confidence. While a person is unseen, a dashed box shows where they were last seen, and a circle shows how far they could have walked since then, with a marker where they reappear. "Entry and exit points" draws where every tracklet starts (green) and ends (red); clusters show doors, frame edges and occlusion spots.
   - **Timeline**: one lane per person. Blocks are tracklets (paler means less confident), dotted bridges are links with their confidence, and the white marker is where you drew the box. Click anywhere to jump.
   - **People**: time on screen, clothing colours, what they carry, and the crops used for appearance.
   - **Links**: for each link, a bar per cue against the threshold. Then every search step: how many tracklets were considered, why each was rejected, and the best candidates (click a row to jump to it).
   - **Pipeline**: what each stage did on this run, with its numbers.
   - **Scores**: every run of this video against your labels, and the cue separation histograms.
   - **Settings**: detector, tracker, appearance model, solver, cost shapes, and the linking weights and limits. Opening a run loads its settings; "Reset to defaults" restores the current defaults. "Re-run with these settings" keeps the same people.
5. **Runs** are saved in `cache/runs/<run_id>/` (`run.json`, `result.json`, thumbnails).

Keys: Left/Right step one frame, Shift+Left/Right ten frames, Space plays and pauses.

## What to look for

- **A wrong link**: open Links and read its cue bars. Which cue made the wrong candidate cheap? That is the cue to fix or down-weight.
- **A missed link**: the search step says why it stopped. "Too far to walk there" with a correct candidate means the speed limit is too strict or the camera's perspective breaks the body-height scale. "Looks too different" means appearance failed (pose, lighting, occlusion in the crops: check the crop strips).
- **Greedy mistakes**: one wrong link early on can block the right one later. Note these for the solver comparison (Hungarian, clustering).

Write each failure into the journal's failure taxonomy (`docs/journal.md`).

## Files

| File | What it does |
|---|---|
| `server.py` | FastAPI server: uploads, the four-stage pipeline in a background worker, box matching, results, labels, scores |
| `static/index.html` | Layout: library, viewer, timeline, inspector |
| `static/style.css` | Theme |
| `static/app.js` | Player, box drawing, overlays, timeline, inspector tabs, runs |
