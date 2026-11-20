from .base import Detection, Labeller
from .registry import available, get, register

__all__ = ["Detection", "Labeller", "available", "get", "register"]

# Register built-in plugins. Imports inside each module are lazy so that
# missing torch/transformers only fail when the plugin is actually run,
# not at server import.
from . import owlv2 as _owlv2  # noqa: F401
from . import locateanything as _loc  # noqa: F401
