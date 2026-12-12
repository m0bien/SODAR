"""sodar_angle: add-on to SODAR that finds where a target is across the room, with two speakers and one mic.

Experimental. The base radar (package `sodar`) knows nothing about it; this package uses its extension points:
AudioStreamer(transmit=...), cli.run_live(proc=..., on_frame=...), and the `extra` dicts on Frame and Detection.

    python -m sodar_angle live --spacing 0.52 --mic-offset 0.08
"""

from .config import AngleConfig
from .core import AngleProcessor, locate, pair, positions, transmit_frame

__all__ = ["AngleConfig", "AngleProcessor", "locate", "pair", "positions", "transmit_frame"]
