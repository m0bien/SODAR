"""SODAR: sound radar with a PC speaker and microphone."""

from .config import SodarConfig
from .detection import Detection, detect
from .processing import RangeDoppler, range_doppler
from .simulate import Target, simulate_rx

__all__ = ["SodarConfig", "Detection", "detect", "RangeDoppler", "range_doppler", "Target", "simulate_rx"]
__version__ = "0.5.0"
