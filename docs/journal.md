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
| E005 | Why the greedy linker jumped 41 s (vtest, #3) | ✅ Concluded | Linear time cost + reach-based motion made long gaps cheap; greedy then stranded the true continuation | 2026-12-09 |
| E006 | Ablation of the linking fixes, scored against labels | ⬜ Planned | | |
| E007 | An ID switch inside tracklet #27 hid the real continuation | 🟨 Fix written, not run | ByteTrack re-found lost #27 on another man after 1.7 s; the linker can't see inside a tracklet | 2026-12-10 |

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
| Tracker re-finds a lost track on someone else (switch inside a tracklet) | 1 | E007 / s01 / #27, hole 343→360 | Two people in dark jackets crossed behind a sign; the real continuation #42 was then ruled out as "same time" |
| Detector merges two people into one box, then the track breaks | 1 | E005 / s01 / frame 156 (#3 → #27) | Merged box is 112 px tall vs ~81 px; with `fuse_score` the overlap of 0.26 was halved by the low score |
| Linker chose a long-gap candidate over the true short-gap one | 1 | E005 / s01 / #3 → #64 (41 s) instead of #27 (0.2 s) | Cost design, not a cue failure |

---

## Open questions

Questions raised by experiments that are not answered yet. Move them into an experiment when you start one.

- How far apart are same-person and different-person ReID distances on my videos, compared to Market-1501?
- Does the tracker mostly *break* tracks (fixable by stitching) or *swap* them (not fixable)?

---

## Lessons learned

One-line takeaways, newest first, each linked to the experiment that taught it.

- A cost term normalised by something that grows with the gap (reachable distance) makes long gaps *cheaper*; check each term's behaviour at both extremes. (E005)
- Greedy errors are permanent: one wrong forward link makes everything before it unreachable. (E005)
- Raw OSNet distances were packed into 0.14–0.24 for everyone; two tracklets overlapping in time (so certainly different people) scored like the true match. Appearance needs measuring before it gets 50% of the weight. (E005)
- Linking can only be as good as its tracklets. The tracker re-finding a lost track is itself a link, made from position alone; an error there is invisible to the linker and can rule out the true continuation. (E007)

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

### E007: An ID switch inside tracklet #27 hid the real continuation (vtest)

**Date:** 2026-12-10 · **Status:** 🟨 Fix written, not run · **Commit:** uncommitted · **Config:** lab run `r20261210-213113-8bbf` (ByteTrack, greedy + gap filling, new cost)
**Data:** s01 (vtest.avi) · **Hardware:** RTX 4060

**Question.** With the E005 fixes, Person 1 is linked #3 → #27 → #64. At frame 361 the box labelled #27 is on a different man, although linking compares appearance and clothing colour. Why?

**Method.** Read the boxes of #27 and its neighbours in `result.json`, frames 336–403, and the linker's candidate lists.

**Results.**

| Frames | What the boxes show |
|---|---|
| 336–343 | Person 1 is #27, walking left (x ≈ 462–493) |
| 343–349 | #17 walks right, in front of them; only Person 1's left edge is detected, as #41 (3 frames) |
| 350–356 | Person 1 is behind the sign; #34 (dark clothes, walking right) crosses them there. No box for Person 1 |
| 357 | Person 1 comes out on the left of the sign as a new track, **#42** (357–521), still walking left |
| 360 | A man comes out on the right, near #27's last position. #27 was lost for 17 frames (< `track_buffer` 30), so ByteTrack gave it back on box overlap: #27 at 360–403 is **someone else**, moving right like #34 |

- #27's frame list: holes at 166→168, 317→320 and **343→360**.
- Linking from #3: #41 and #42 were candidates (costs 0.308, 0.319). Linking from #27: neither was considered, because the forward search starts after #27 ends (frame 403).
- Appearance (centred) ranked #27 *last* of #3's candidates (0.379 vs #64 0.257); the time cost chose it.

**Analysis.**
1. Re-finding a lost track is a linking decision. ByteTrack makes it from box overlap alone, with no appearance. Two people in dark jackets crossing behind a sign is exactly the case where position is ambiguous.
2. The linker treats a tracklet as one person. A switch inside a tracklet is invisible to it: the gallery's 8 best crops all came from the correct part, so the description did not change.
3. The switch also blocks the fix: the real continuation #42 overlaps the wrong part of #27 in time, so "one person can't be in two places" rules it out.

**Conclusion.** Linking can only be as good as the tracklets it is given. Errors inside a tracklet need fixing before linking.

**Fix (written, not run).** `traceid/tracking/split.py`: after tracking, cut a tracklet wherever it was lost for more than `split_gap_s` (default 1 s; short holes of a few frames are left alone). The part after the cut gets a new number, and linking decides, with all cues, whether it is the same person. Lab: Settings → Track; the Pipeline tab lists every cut. Test: `tests/test_split.py` rebuilds #27's frame pattern.

**Prediction.** *(Fill in before running: does Person 1 now go #3 → #27 → #41 → #42? How many tracklets get cut on vtest, and does IDF1 rise or fall?)*

**Results after the fix.** 2026-12-10: run in the lab with a 1 s cut; Person 1 is no longer followed onto the other man. *(Add the new member chain, the number of cuts on vtest, and IDF1 if labelled.)*

**Threshold.** At 10 fps, #27's holes are 2, 3 and 17 frames apart. Any cut between 0.3 s and 1.6 s splits only the 17-frame hole, so these all give the same result here. 0.1 s also cuts the two short holes, and 2 s or more cuts nothing. Above `track_buffer` (30 frames = 3 s) no setting can cut anything, because the tracker never bridges a longer hole. Sweep 0, 0.3, 0.5, 1, 2 and 3 s against labels to choose the default.

**Next.** Switches with no hole (two people crossing without a missed frame) are not caught by this; they need an appearance-consistency check inside each tracklet. BoT-SORT + OSNet would also refuse a re-find that looks wrong.

### E006: Ablation of the linking fixes, scored against labels

**Date:** · **Status:** ⬜ Planned · **Commit:** · **Config:** lab runs (settings saved in each run)
**Data:** s01 (vtest.avi) · **Hardware:** RTX 4060

**Question.** Which of the E005 fixes actually helps, and by how much?

**Hypothesis and prediction.** *(Fill in before running: predicted IDF1 for each row, and which single change you expect to matter most.)*

**Method.**
1. Label 3–5 people on s01 in the lab (People → Label this person). Labels are boxes, so they stay valid for every run.
2. Starting from the first run's settings (linear time, reach motion, greedy, raw appearance), change **one** setting per run and re-run, in this order:

| Row | Change from the row above |
|---|---|
| A | First version (the run from E005, kept as it was) |
| A′ | Same settings as A, re-run: the describe stage is now version 2 (merged-crop penalty), so this row isolates that change |
| B | Time cost: rising (exp) |
| C | Movement cost: surprise |
| D | Appearance centred on the video mean |
| E | Solver: greedy + gap filling |
| F | Solver: global assignment (instead of E) |
| G | Tracker: weigh overlap by score off |
| H | Detector image size 960 |
| I | Tracker: BoT-SORT + OSNet |

3. Copy IDF1, frames right, frames found and wrong tracklets from the Scores tab. Screenshot the cue separation histograms (raw vs centred).

**Results.**

**Analysis.**

**Conclusion.**

**Next.**

### E005: Why the greedy linker jumped 41 s (vtest, #3)

**Date:** 2026-12-09 · **Status:** ✅ Concluded · **Commit:** uncommitted · **Config:** lab run `r20261209-224228-6cd0`
**Data:** s01 (vtest.avi) · **Hardware:** RTX 4060

**Question.** Person 1 (track #3) disappears at frame 156 although they are still visible. Why, and why was the gap not linked?

**Method.** Read the run's `result.json`: the identity's members, links and the first forward search step.

**Results.**

| | Frames | Gap | Look | Movement | Cost |
|---|---|---|---|---|---|
| #64 (linked) | 569–794 | 41.3 s | 0.142 | 0.07 | 0.118 |
| #42 | 357–521 | 20.1 s | 0.208 | 0.02 | 0.140 |
| #27 (the true continuation) | 158–403 | 0.2 s | 0.202 | 0.27 | 0.182 |

**Analysis.**
1. *Tracker:* at frame 156 the detector drew one box around two people and a sign (112 px tall vs ~81 px). The next real box overlapped the prediction by IoU ≈ 0.26, and `fuse_score` multiplied that by the low detection score, so ByteTrack started #27.
2. *Linking:* motion cost = distance ÷ reachable distance, and reach grows with the gap, so after 41 s any position was nearly free. Linear time cost over 600 s added only 0.07. #64 came out cheapest; greedy linked it, and #27, #42 and #51 (40 s of the person) became unreachable.
3. *Appearance* did not separate the candidates: #27 and #42 overlap in time (so at most one is the person) yet scored 0.202 and 0.208.

**Conclusion.** The miss was a cost-design bug, amplified by greedy's no-undo behaviour, not a weak cue.

**Next.** Time cost `1 − exp(−gap/τ)`, motion as surprise against predicted position with growing uncertainty, appearance centring, merged-crop penalty, gap filling, global assignment, tracker options; measure each in E006.

**Later notes.** E007: analysis point 3 is wrong. #27 is not one person: from frame 360 it is a different man, and #42 is Person 1's real continuation. So #27 and #42 overlapping in time did not mean "at most one is the person".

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
