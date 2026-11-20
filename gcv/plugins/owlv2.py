import importlib.util
from pathlib import Path
from typing import Callable

from PIL import Image

from .base import Detection, Labeller, chunked
from .registry import register


BATCH_SIZE = 8  # [cheesecake] 4070 handles 8 easily on owlv2-large fp16


class OwlV2(Labeller):
    def __init__(self, model_id: str, size: str):
        self.model_id = model_id
        self.name = f"owlv2:{size}"
        self.display_name = f"OWLv2 {size} ({model_id})"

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
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        processor = Owlv2Processor.from_pretrained(self.model_id)
        model = (
            Owlv2ForObjectDetection
            .from_pretrained(self.model_id, dtype=dtype)
            .to(device)
            .eval()
        )

        owl_queries = [f"a photo of a {q}" for q in queries]
        out: dict[int, list[Detection]] = {}
        done = 0

        try:
            for batch in chunked(frames, BATCH_SIZE):
                pil_images = [Image.open(p).convert("RGB") for _, p in batch]
                sizes = [img.size for img in pil_images]
                inputs = processor(
                    text=[owl_queries] * len(pil_images),
                    images=pil_images,
                    return_tensors="pt",
                    padding=True,
                ).to(device)
                with torch.inference_mode():
                    outputs = model(**inputs)
                target_sizes = torch.tensor(
                    [[h, w] for w, h in sizes], device=device
                )
                pp = (
                    getattr(processor, "post_process_grounded_object_detection", None)
                    or getattr(processor, "post_process_object_detection", None)
                    or getattr(processor.image_processor, "post_process_object_detection", None)
                )
                if pp is None:
                    raise RuntimeError(
                        "no post-process method found on Owlv2Processor; "
                        "check your transformers version"
                    )
                results = pp(outputs, threshold=threshold, target_sizes=target_sizes)
                for (frame_i, _), res in zip(batch, results):
                    dets: list[Detection] = []
                    for box, score, lbl in zip(res["boxes"], res["scores"], res["labels"]):
                        x1, y1, x2, y2 = box.tolist()
                        dets.append(Detection(
                            x=x1, y=y1, w=x2 - x1, h=y2 - y1,
                            class_idx=int(lbl),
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


# Register both sizes. Base is ~3x smaller + faster, slightly less accurate.
register(OwlV2("google/owlv2-large-patch14-ensemble", "large"))
register(OwlV2("google/owlv2-base-patch16-ensemble", "base"))
