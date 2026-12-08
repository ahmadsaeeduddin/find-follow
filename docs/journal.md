# TraceID Research Journal

A lab notebook for the experimentation phase. Every experiment gets an entry: what I expected, what I did, what happened, and **why**. Failed experiments matter as much as successful ones. The reason something did not work is usually the lesson.

`plan.md` tracks *what* is done. This file records *what I learned*.

---

## Rules

1. **Predict before you run.** Write the hypothesis and a concrete prediction (a number, if possible) before looking at results. Comparing the prediction to the result is how you build intuition.
2. **Look at frames, not just metrics.** Every entry links to at least a few example frames of failures or successes.
3. **Closed entries are not edited.** If a later experiment overturns a conclusion, write a new entry and link back. Errata go in the old entry's "Later notes" line only.
4. **Record everything needed to reproduce the run:** git commit, config file, data split, seed, hardware.
5. **One change per experiment** where possible, so the result can be attributed to that change.
6. **Use the test videos only once.** Tune on the dev videos. Run on the test videos only to confirm a finished result, or the numbers will be optimistic.

---

## Where things live

```
traceid/                 # components, one subpackage per stage; becomes the backend core later
├── io/                  # video reading
├── detection/           # person detector + run/cache   (python -m traceid.detection)
├── tracking/  reid/  stitching/  metrics/
└── viz/                 # drawing boxes on video

experiments/E00N-short-name/
├── config.yaml          # exact settings used
├── run.py               # short: imports from traceid/, wires stages together
├── figures/             # committed: small PNGs referenced from this journal
└── outputs/             # git-ignored: videos, raw frames, metrics.json

cache/<video>/<stage>/<key>/   # git-ignored: each stage's saved output, keyed by its settings
data/raw/                      # git-ignored: original videos, never edited
```

- **Components** live in `traceid/` and keep improving. **Runs** live in `experiments/` and are frozen once concluded.
- Every version of a component keeps the same input/output format (e.g. any detector returns `x1, y1, x2, y2, score` per frame), so swapping one is a config change.
- Each stage reads the previous stage's cached output, so a later stage can be re-run many times without repeating detection.
- Run everything with `uv run ...`.

## Branches and tags

| Branch | Purpose |
|---|---|
| `main` | Stable points: a finished milestone |
| `dev` | Day-to-day research; small experiments go straight here |
| `exp/E00N-short-name` | An experiment that changes `traceid/` a lot; merged into `dev` when concluded, **even if it failed** |
| `feature/...` | Product phase later (API, web) |

- Tag the exact commit each result came from (`git tag E002`) and put the tag in the journal entry. Tags keep the commit alive even after the branch is deleted.
- A component change that did not help stays as an alternative implementation behind the same interface, so it can still be compared.

---

## Datasets in use

| ID | Video | Length | People | What makes it hard | Split |
|---|---|---|---|---|---|
| s01 | `samples/vtest.avi` (OpenCV sample) | 79.5 s, 795 frames, 768×576, 10 fps | ~6–13 | Small people (median box 80 px), crossings, static camera | smoke test only |
| v01 | | | | | dev |
| v02 | | | | | dev |
| v03 | | | | | dev |
| v04 | | | | | test |
| v05 | | | | | test |

Original files live in `data/raw/` (git-ignored) and are never edited. Only use footage of people who agreed to it (see [ethics.md](ethics.md)).

---

## Experiment index

| ID | Title | Status | Key result | Date |
|---|---|---|---|---|
| E001 | Baseline failure audit: YOLO + ByteTrack | ⬜ Planned | | |
| E002 | SORT from scratch vs. ByteTrack | ⬜ Planned | | |
| E003 | ReID distance distributions on own videos | ⬜ Planned | | |
| E004 | Oracle analysis: tracker errors vs. stitching errors | ⬜ Planned | | |

**Status:** ⬜ Planned · 🟨 Running · ✅ Concluded · ❌ Abandoned

---

## Failure taxonomy

A running count of *why* identity is lost, built up from failure audits. Update it after each audit. It shows which problem to work on next.

| Cause | Count | Example (experiment / video / frame) | Notes |
|---|---|---|---|
| Occlusion by another person | | | |
| Occlusion by an object | | | |
| Exit and re-entry | | | |
| Similar clothing | | | |
| Low resolution / far away | | | |
| Pose or viewing-angle change | | | |
| Lighting change | | | |
| Missed detection | | | |
| Tracker ID swap (two people exchange IDs) | | | |

---

## Open questions

Questions raised by experiments that are not answered yet. Move them into an experiment when you start one.

- How far apart are same-person and different-person ReID distances on my videos, compared to Market-1501?
- Does the tracker mostly *break* tracks (fixable by stitching) or *swap* them (not fixable)?

---

## Lessons learned

One-line takeaways, newest first, each linked to the experiment that taught it.

-

---

## Entry template

Copy this block for each new experiment.

```markdown
### E00N: Title

**Date:** YYYY-MM-DD · **Status:** 🟨 Running · **Commit:** `abc1234` · **Config:** `experiments/E00N-.../config.yaml`
**Data:** v01, v02 (dev) · **Hardware:** GPU / CPU

**Question.** What am I trying to find out?

**Hypothesis and prediction.** What do I expect, and why? Give a number if possible.
(Written before running.)

**Method.** What exactly did I run? What changed compared with the previous experiment?

**Results.** Numbers (table) and frames (links to `figures/`).

**Analysis.** Why did this happen? Was the prediction right? If not, what was wrong in my reasoning?

**Conclusion.** One or two sentences.

**Next.** What this suggests trying next.

**Later notes.** (Only for errata after the entry is closed.)
```

---

## Entries

Newest first.

### E001: Baseline failure audit: YOLO + ByteTrack

**Date:** · **Status:** ⬜ Planned · **Commit:** · **Config:**
**Data:** v01–v03 (dev) · **Hardware:**

**Question.** Where, how often, and why does an off-the-shelf tracker lose a person's identity in my videos?

**Hypothesis and prediction.** *(Fill in before running.)*
- Predicted ID switches per video:
- Most common cause I expect:
- Breaks vs. swaps ratio I expect:

**Method.** Ultralytics YOLO + ByteTrack with default settings. Render all track IDs on the video. Watch each video and log every identity loss: frame, person, cause (from the taxonomy), break or swap.

**Results.**

**Analysis.**

**Conclusion.**

**Next.**
