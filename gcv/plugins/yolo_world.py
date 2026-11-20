"""YOLO-World: real-time open-vocabulary YOLO. Blazing fast on the 4070.
Ships via Ultralytics; uses the project's class names as prompts."""

import importlib.util
from pathlib import Path
from typing import Callable

from .base import Detection, Labeller, chunked
from .registry import register


BATCH_SIZE = 8


class YoloWorld(Labeller):
    def __init__(self, weights: str, size: str):
        self.weights = weights
        self.name = f"yoloworld:{size}"
        self.display_name = f"YOLO-World {size} ({weights})"

    def available(self) -> tuple[bool, str]:
        if importlib.util.find_spec("ultralytics") is None:
            return False, "missing ultralytics (install with `pip install -e .[inference]`)"
        return True, ""

    def run(
        self,
        frames: list[tuple[int, Path]],
        queries: list[str],
        threshold: float,
        progress: Callable[[int, int], None] | None = None,
        on_frame=None,
    ) -> dict[int, list[Detection]]:
        from ultralytics import YOLOWorld

        model = YOLOWorld(self.weights)
        model.set_classes(queries)  # [cheesecake] overrides the baked-in COCO classes
        try:
            import torch
            use_half = torch.cuda.is_available()
        except ImportError:
            use_half = False

        out: dict[int, list[Detection]] = {}
        done = 0

        for batch in chunked(frames, BATCH_SIZE):
            paths = [str(p) for _, p in batch]
            results = model.predict(paths, conf=threshold, verbose=False, half=use_half)
            for (frame_i, _), r in zip(batch, results):
                dets: list[Detection] = []
                boxes = r.boxes
                if boxes is not None:
                    for i in range(len(boxes)):
                        cls = int(boxes.cls[i].item())
                        if not (0 <= cls < len(queries)):
                            continue
                        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                        dets.append(Detection(
                            x=x1, y=y1, w=x2 - x1, h=y2 - y1,
                            class_idx=cls,
                            confidence=float(boxes.conf[i].item()),
                        ))
                out[frame_i] = dets
                if on_frame:
                    on_frame(frame_i, dets)
            done += len(batch)
            if progress:
                progress(done, len(frames))
        return out


# Ultralytics will auto-download these on first use.
register(YoloWorld("yolov8s-worldv2.pt", "s"))
register(YoloWorld("yolov8m-worldv2.pt", "m"))
