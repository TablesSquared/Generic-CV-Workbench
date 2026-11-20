import importlib.util
import os
from pathlib import Path
from typing import Callable

from .base import Detection, Labeller, chunked


BATCH_SIZE = 4  # [cheesecake] matches V1 YOLO_BATCH_SIZE


def _models_dir() -> Path:
    d = Path(os.environ.get("GCV_MODELS_DIR", Path.cwd() / "models"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def discover() -> list[Labeller]:
    return [YoloCustom(p) for p in sorted(_models_dir().glob("*.pt"))]


class YoloCustom(Labeller):
    def __init__(self, path: Path):
        self.path = path
        self.name = f"yolo:{path.stem}"
        self.display_name = f"YOLO · {path.stem}"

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
        from ultralytics import YOLO

        model = YOLO(str(self.path))
        names = model.names
        if not isinstance(names, dict):
            names = {i: n for i, n in enumerate(names)}

        q_to_idx = {q.strip().lower(): i for i, q in enumerate(queries)}
        out: dict[int, list[Detection]] = {}
        done = 0

        try:
            import torch
            use_half = torch.cuda.is_available()
        except ImportError:
            use_half = False

        for batch in chunked(frames, BATCH_SIZE):
            paths = [str(p) for _, p in batch]
            results = model.predict(paths, conf=threshold, verbose=False, half=use_half)
            for (frame_i, _), r in zip(batch, results):
                dets: list[Detection] = []
                boxes = r.boxes
                if boxes is not None:
                    for i in range(len(boxes)):
                        cls = int(boxes.cls[i].item())
                        model_name = str(names.get(cls, "")).lower()
                        idx = q_to_idx.get(model_name)
                        if idx is None:
                            continue
                        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                        dets.append(Detection(
                            x=x1, y=y1, w=x2 - x1, h=y2 - y1,
                            class_idx=idx,
                            confidence=float(boxes.conf[i].item()),
                        ))
                out[frame_i] = dets
                if on_frame:
                    on_frame(frame_i, dets)
            done += len(batch)
            if progress:
                progress(done, len(frames))
        return out
