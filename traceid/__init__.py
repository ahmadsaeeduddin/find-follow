"""TraceID: find and follow one person across a whole video.

The package is organised by pipeline stage. Each stage reads the previous stage's
cached output and writes its own, so later stages can be re-run many times without
repeating the expensive earlier ones. See docs/architecture.md.
"""

__version__ = "0.1.0"
