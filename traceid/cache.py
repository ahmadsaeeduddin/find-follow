"""Per-stage cache: each stage's output is stored under a key made from its settings.

Layout:  <cache_root>/<video_stem>/<stage>/<key>/

The key is a hash of (stage name, the settings that change the result, the video's
fingerprint, and the keys of the inputs it was built from). Changing a setting gives a
new key, so old results are never silently reused. Settings that only change speed,
such as batch size, should be left out of the key by the caller.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

DEFAULT_CACHE_ROOT = Path(os.environ.get("TRACEID_CACHE_DIR", "cache"))

_CHUNK = 1 << 20  # 1 MiB


def video_fingerprint(path: str | Path) -> str:
    """Fast identity for a video file: size + SHA-256 of the first and last MiB.

    Hashing a whole multi-GB video on every run would be slow. Size plus both ends
    changes whenever the file is re-encoded or trimmed, which is what matters here.
    The full SHA-256 for the report is computed separately (architecture.md, Stage 8).
    """
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(_CHUNK))
        if size > _CHUNK:
            f.seek(max(size - _CHUNK, _CHUNK))
            h.update(f.read(_CHUNK))
    return h.hexdigest()[:16]


def stage_key(stage: str, settings: dict[str, Any], video_fp: str,
              inputs: dict[str, str] | None = None) -> str:
    """Deterministic 12-character key for one stage's output."""
    payload = {
        "stage": stage,
        "settings": settings,
        "video": video_fp,
        "inputs": inputs or {},
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def stage_dir(video_path: str | Path, stage: str, key: str,
              cache_root: str | Path | None = None) -> Path:
    root = Path(cache_root) if cache_root is not None else DEFAULT_CACHE_ROOT
    return root / Path(video_path).stem / stage / key
