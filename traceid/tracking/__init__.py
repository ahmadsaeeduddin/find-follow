"""Stage 2: short-term tracking (detections -> tracklets). Next: SORT from scratch (E002).

run_tracker      ByteTrack / BoT-SORT on the cached detections
split_tracklets  cut tracklets where the tracker bridged a long hole (E007)
"""

from traceid.tracking.bytetrack import TRACKERS, run_tracker
from traceid.tracking.split import split_at_gaps, split_tracklets

__all__ = ["TRACKERS", "run_tracker", "split_at_gaps", "split_tracklets"]
