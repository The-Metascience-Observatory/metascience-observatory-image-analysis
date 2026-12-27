"""Public asynchronous image pipeline."""
import sys
from .image_forensics import pipeline as _impl
sys.modules[__name__] = _impl
