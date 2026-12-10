"""Stage 3: describe each tracklet: appearance (OSNet), clothing colour, accessories, and
where/when it enters and leaves (run.py). detections.py embeds every detection instead,
for trackers that use appearance (BoT-SORT)."""

from traceid.reid.detections import embed_detections
from traceid.reid.run import run_reid

__all__ = ["embed_detections", "run_reid"]
