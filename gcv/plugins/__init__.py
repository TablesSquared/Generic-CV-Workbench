from .base import Detection, Labeller
from .registry import register
from .registry import available as _static_available
from .registry import get as _static_get
from .yolo_custom import discover as _discover_yolo

# Built-in labellers register themselves on import.
from . import owlv2 as _owlv2  # noqa: F401
from . import locateanything as _loc  # noqa: F401
from . import grounding_dino as _gdino  # noqa: F401
from . import yolo_world as _yw  # noqa: F401


def available() -> list[dict]:
    static = _static_available()
    dynamic = []
    for lab in _discover_yolo():
        ok, reason = lab.available()
        dynamic.append({
            "name": lab.name,
            "display_name": lab.display_name,
            "available": ok,
            "reason": reason,
        })
    return static + dynamic


def get(name: str) -> Labeller | None:
    hit = _static_get(name)
    if hit is not None:
        return hit
    for lab in _discover_yolo():
        if lab.name == name:
            return lab
    return None


__all__ = ["Detection", "Labeller", "available", "get", "register"]
