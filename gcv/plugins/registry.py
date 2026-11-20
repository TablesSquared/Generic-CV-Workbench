from .base import Labeller

_REG: dict[str, Labeller] = {}


def register(labeller: Labeller) -> None:
    _REG[labeller.name] = labeller


def get(name: str) -> Labeller | None:
    return _REG.get(name)


def available() -> list[dict]:
    out = []
    for lab in _REG.values():
        ok, reason = lab.available()
        out.append({
            "name": lab.name,
            "display_name": lab.display_name,
            "available": ok,
            "reason": reason,
        })
    return out
