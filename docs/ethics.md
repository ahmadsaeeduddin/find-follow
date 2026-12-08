# Ethics, Privacy, and Responsible Use

Person re-identification finds and follows people in video. The same technology that helps a coach analyse a player can be used to track someone without their knowledge. This document sets out what TraceID is for, what it is not for, and the safeguards built into it.

> This is not legal advice. Laws on video, biometrics, and personal data differ by country and change often. Check the rules that apply to you.

---

## Intended uses

- Research and education in tracking and re-identification
- Personal footage (family videos, your own recordings)
- Sports analysis with the consent of the team or players
- Film and video editing (finding every shot of an actor)
- Reviewing footage you are legally responsible for, with a lawful basis (for example, your own premises, following local CCTV rules)

## Uses this project does not support

- Tracking people without a lawful basis or without the consent the law requires
- Covert monitoring of individuals (partners, employees, neighbours, protesters, journalists)
- Building watchlists or identifying strangers from public footage
- Real-time identification of people in publicly accessible spaces
- Treating the appearance report as proof of who someone is or what they did

---

## Built-in safeguards

| Safeguard | Default |
|---|---|
| Face recognition | **Off.** Must be enabled explicitly with `stitching.use_face: true` |
| Privacy mode | **On.** Everyone except the target is blurred in rendered outputs and on the web review page (`output.privacy_mode: blur_others`). Can be set to `blur_target` or `none` |
| Confidence scores | Always shown in the video, timeline, UI, and report |
| "Needs review" flag | Report entries below `report.min_confidence` are flagged and never shown as confirmed |
| Review status | The report records whether a human checked each appearance |
| Limitations statement | Included in every report |
| Data retention | API deletes uploads and results after `RETENTION_DAYS` (default 7) |
| Delete endpoint | `DELETE /api/v1/videos/{id}` removes the video and all derived data |
| Local processing | Videos are processed on your own machine or server; nothing is sent to third parties |

---

## The appearance report

The report lists every time the target appears, with frame images, timestamps, and confidence. Its limits:

- **Matches are probabilistic.** ReID compares clothing and body appearance. Two people in similar clothes can be confused. A high score is not proof of identity.
- **Activity labels are estimates.** Action recognition and captions are often wrong for short, subtle, or partly hidden actions.
- **Missing appearances are possible.** If the report does not list an appearance, that does not prove the person was absent.
- **Review matters.** Entries marked "Auto" have not been checked by a person.

The report is a **review aid**. It should not be the only basis for decisions about a person, and it is not a substitute for a proper forensic process where one is required.

---

## Data handling

- Keep source videos and results only as long as needed; use the retention setting.
- Do not commit videos, results, or embeddings to git (`runs/` and `data/` are git-ignored).
- Embeddings of people are personal data in many jurisdictions; treat the `runs/` folder as sensitive.
- If you share a report, share only with people who have a legitimate need, and consider blurring other people (privacy mode).

---

## Legal landscape (non-exhaustive)

- **EU / UK GDPR**: video of identifiable people is personal data; biometric data used for identification is special-category data needing a specific legal basis.
- **EU AI Act**: places strict limits on remote biometric identification and bans some uses outright, especially real-time identification in public spaces.
- **US state laws** such as Illinois BIPA regulate biometric identifiers, including face geometry.
- Local CCTV and workplace monitoring rules often require notices, purpose limits, and retention limits.

---

## Datasets and model weights

- Benchmark datasets (MOT17, MOT20, DanceTrack, Market-1501, MSMT17, AVA) have their own licences, mostly research-only. Check them before use.
- Some ReID datasets have been withdrawn by their authors over consent concerns; do not use withdrawn datasets.
- Model weights (YOLO, OSNet, CLIP, VideoMAE, VLMs) carry their own licences, some of which restrict commercial use.

---

## Reporting misuse

If you find TraceID being used against these principles, or find a safeguard that does not work, please open an issue.
