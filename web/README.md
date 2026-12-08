# TraceID Web App

Next.js + Tailwind frontend for uploading a video, choosing a person, reviewing matches on a timeline, correcting mistakes, and downloading the appearance report.

> Status: planned. Update this file when pages, components, or environment variables change.

---

## User flow

```
Upload video ─► Processing progress ─► Choose target ─► Review on timeline ─► Correct ─► Download report
                                       (click / photo /     (scrub, jump to     (accept /
                                        text)                appearances)        reject / add)
```

| Page | Route | What it does |
|---|---|---|
| Home / upload | `/` | Drag-and-drop upload, preset choice (fast / default / accurate), list of previous videos |
| Processing | `/videos/[id]` | Progress bar per stage (detection → tracking → embeddings → stitching) |
| Query | `/videos/[id]/query` | Video player where you click a person; or upload a photo; or type a description. Shows candidate identities as thumbnails to confirm. |
| Review | `/videos/[id]/review` | Highlighted video + timeline scrubber with appearance segments coloured by confidence. Each segment: key frame, time, confidence, accept / reject buttons. |
| Report | `/videos/[id]/report` | Options (PDF/HTML, include activity), generate, preview, download |

---

## Key components

| Component | Purpose |
|---|---|
| `VideoUploader` | Upload with progress; validates file type and size |
| `VideoPlayer` | Frame-accurate player; draws boxes from `tracks.json`; reports clicks as `(frame, x, y)` |
| `TimelineScrubber` | Full-video bar with appearance segments; colour = confidence; "Needs review" segments outlined |
| `CandidatePicker` | Ranked identity thumbnails for photo and text queries |
| `AppearanceCard` | Key frame, time range, confidence, activity, accept / reject |
| `ReportPanel` | Report options, generation status, download links |
| `PrivacyToggle` | Switch between normal view and blur-others view |

### Layout

```
web/
├── app/                # Next.js App Router pages
├── components/
├── lib/
│   ├── api.ts          # typed client for the TraceID API
│   └── types.ts        # shared types (Appearance, Identity, Job status)
├── public/
└── tailwind.config.ts
```

---

## Running

### With Docker

```bash
docker-compose up --build
# http://localhost:3000
```

### Locally

```bash
cd web
npm install
npm run dev        # http://localhost:3000
```

The API must be running (see [api/README.md](../api/README.md)).

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | TraceID API base URL |
| `NEXT_PUBLIC_MAX_UPLOAD_MB` | `2048` | Client-side upload limit (should match the API) |

---

## UI rules

- Always show the confidence next to every match. Never hide low-confidence matches; mark them "Needs review".
- Corrections take effect immediately: after accept / reject / add, refresh the timeline from the API response.
- Privacy: the review page defaults to blurring people who are not the target candidate, matching the pipeline default `output.privacy_mode: blur_others`. `PrivacyToggle` can switch to the normal view. The query page shows everyone unblurred, because the user has to see people to click one.
- The report page shows the limitations statement before download.

---

## Scripts

| Command | Does |
|---|---|
| `npm run dev` | Dev server |
| `npm run build` | Production build |
| `npm run lint` | ESLint |
| `npm test` | Component tests |
