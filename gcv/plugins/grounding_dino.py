"""Grounding DINO: open-vocabulary detector. Tiny variant is ~170M params,
~4x faster than OWLv2-large on a 4070 with similar accuracy on common classes."""

import importlib.util
from pathlib import Path
from typing import Callable

from PIL import Image

from .base import Detection, Labeller, chunked
from .registry import register


BATCH_SIZE = 4   # [cheesecake] Grounding DINO is cheaper per-image but larger per-batch memory


class GroundingDINO(Labeller):
    def __init__(self, model_id: str, size: str):
        self.model_id = model_id
        self.name = f"gdino:{size}"
        self.display_name = f"Grounding DINO {size} ({model_id})"

    def available(self) -> tuple[bool, str]:
        for mod in ("torch", "transformers"):
            if importlib.util.find_spec(mod) is None:
                return False, f"missing {mod} (install with `pip install -e .[inference]`)"
        return True, ""

    def run(
        self,
        frames: list[tuple[int, Path]],
        queries: list[str],
        threshold: float,
        progress: Callable[[int, int], None] | None = None,
        on_frame=None,
    ) -> dict[int, list[Detection]]:
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        processor = AutoProcessor.from_pretrained(self.model_id)
        model = (
            AutoModelForZeroShotObjectDetection
            .from_pretrained(self.model_id, dtype=dtype)
            .to(device)
            .eval()
        )
        # Grounding DINO wants one single sentence terminated by a period per class.
        prompt = ". ".join(q.strip() for q in queries) + "."
        q_lower = [q.strip().lower() for q in queries]

        out: dict[int, list[Detection]] = {}
        done = 0

        try:
            for batch in chunked(frames, BATCH_SIZE):
                pil_images = [Image.open(p).convert("RGB") for _, p in batch]
                sizes = [img.size for img in pil_images]
                inputs = processor(
                    text=[prompt] * len(pil_images),
                    images=pil_images,
                    return_tensors="pt",
                    padding=True,
                ).to(device)
                with torch.inference_mode():
                    outputs = model(**inputs)
                target_sizes = [(h, w) for w, h in sizes]
                pp = (
                    getattr(processor, "post_process_grounded_object_detection", None)
                    or getattr(processor, "post_process_object_detection", None)
                )
                if pp is None:
                    raise RuntimeError("no post-process on GroundingDinoProcessor")
                # v5 API takes text_labels; v4 takes box_threshold/text_threshold
                try:
                    results = pp(
                        outputs,
                        input_ids=inputs["input_ids"],
                        threshold=threshold,
                        text_threshold=threshold,
                        target_sizes=target_sizes,
                    )
                except TypeError:
                    results = pp(
                        outputs,
                        inputs.input_ids,
                        box_threshold=threshold,
                        text_threshold=threshold,
                        target_sizes=target_sizes,
                    )
                for (frame_i, _), res in zip(batch, results):
                    dets: list[Detection] = []
                    # Grounding DINO returns "labels" as strings (the matched phrase).
                    labels = res.get("labels") or res.get("text_labels") or []
                    boxes  = res.get("boxes", [])
                    scores = res.get("scores", [])
                    for box, score, lbl in zip(boxes, scores, labels):
                        lbl_s = str(lbl).strip().lower()
                        idx = -1
                        for i, q in enumerate(q_lower):
                            if q in lbl_s or lbl_s in q:
                                idx = i; break
                        if idx < 0:
                            continue
                        x1, y1, x2, y2 = (box.tolist() if hasattr(box, "tolist") else list(box))
                        dets.append(Detection(
                            x=x1, y=y1, w=x2 - x1, h=y2 - y1,
                            class_idx=idx,
                            confidence=float(score),
                        ))
                    out[frame_i] = dets
                    if on_frame:
                        on_frame(frame_i, dets)
                done += len(batch)
                if progress:
                    progress(done, len(frames))
        finally:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        return out


register(GroundingDINO("IDEA-Research/grounding-dino-tiny", "tiny"))
register(GroundingDINO("IDEA-Research/grounding-dino-base", "base"))
