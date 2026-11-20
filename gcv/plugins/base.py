from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


@dataclass
class Detection:
    x: float            # top-left x in pixels
    y: float
    w: float
    h: float
    class_idx: int      # index into the queries list
    confidence: float


class Labeller:
    """Protocol for a zero-shot labeller plugin."""
    name: str = ""
    display_name: str = ""

    def available(self) -> tuple[bool, str]:
        """Return (ok, reason). Checks heavy deps without importing them permanently."""
        return True, ""

    def run(
        self,
        frames: list[tuple[int, Path]],   # (frame_index, jpeg_path)
        queries: list[str],
        threshold: float,
        progress: Callable[[int, int], None] | None = None,
        on_frame: Callable[[int, list[Detection]], None] | None = None,
    ) -> dict[int, list[Detection]]:
        raise NotImplementedError


def chunked(seq: list, n: int) -> Iterable[list]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
