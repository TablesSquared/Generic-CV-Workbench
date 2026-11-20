import importlib.util
import re
from pathlib import Path
from typing import Callable

from PIL import Image

from .base import Detection, Labeller
from .registry import register


MODEL_ID = "nvidia/LocateAnything-3B"
MAX_IMAGE_SIDE = 1024
MAX_NEW_TOKENS = 512  # [cheesecake] dropped from 2048 — boxes are ~10 tokens each, 512 fits ~50 boxes
GENERATION_MODE = "fast"  # [cheesecake] fast | hybrid | slow — fast ~2-3x speedup, minor accuracy loss
_BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


def _resize(image: Image.Image) -> Image.Image:
    w, h = image.size
    longest = max(w, h)
    if longest <= MAX_IMAGE_SIDE:
        return image
    s = MAX_IMAGE_SIDE / longest
    return image.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)


class LocateAnything(Labeller):
    name = "locateanything"
    display_name = "NVIDIA LocateAnything-3B"

    def available(self) -> tuple[bool, str]:
        for mod in ("torch", "transformers"):
            if importlib.util.find_spec(mod) is None:
                return False, f"missing {mod} (install with `pip install -e .[inference]`)"
        return True, ""

    def run(
        self,
        frames: list[tuple[int, Path]],
        queries: list[str],
        threshold: float,   # unused; LocateAnything is generative
        progress: Callable[[int, int], None] | None = None,
        on_frame=None,
    ) -> dict[int, list[Detection]]:
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = (
            AutoModel
            .from_pretrained(MODEL_ID, dtype=dtype, trust_remote_code=True)
            .to(device)
            .eval()
        )

        out: dict[int, list[Detection]] = {}
        done = 0

        try:
            for frame_i, path in frames:
                image = Image.open(path).convert("RGB")
                orig_w, orig_h = image.size
                image = _resize(image)

                dets: list[Detection] = []
                for cls_idx, query in enumerate(queries):
                    # [cheesecake] V1 prompt wording — more consistent on the grounded output
                    question = f"Locate all the instances that match the following description: {query}."
                    messages = [{"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": question},
                    ]}]
                    text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    images, videos = processor.process_vision_info(messages)
                    inputs = processor(
                        text=[text], images=images, videos=videos, return_tensors="pt"
                    ).to(device)
                    pixel_values = inputs["pixel_values"].to(dtype)
                    try:
                        with torch.no_grad():
                            response = model.generate(
                                pixel_values=pixel_values,
                                input_ids=inputs["input_ids"],
                                attention_mask=inputs["attention_mask"],
                                image_grid_hws=inputs.get("image_grid_hws"),
                                tokenizer=tokenizer,
                                max_new_tokens=MAX_NEW_TOKENS,
                                use_cache=True,
                                generation_mode=GENERATION_MODE,
                                temperature=0.7,
                                do_sample=True,
                                top_p=0.9,
                                repetition_penalty=1.1,
                                verbose=False,
                            )
                    except torch.cuda.OutOfMemoryError:
                        # [cheesecake] V1 behaviour: skip this query on OOM, free cache, keep going
                        torch.cuda.empty_cache()
                        continue
                    answer = response[0] if isinstance(response, tuple) else response
                    answer_text = answer if isinstance(answer, str) else str(answer)
                    for m in _BOX_RE.finditer(answer_text):
                        x1n, y1n, x2n, y2n = [int(g) / 1000 for g in m.groups()]
                        dets.append(Detection(
                            x=x1n * orig_w, y=y1n * orig_h,
                            w=(x2n - x1n) * orig_w, h=(y2n - y1n) * orig_h,
                            class_idx=cls_idx,
                            confidence=1.0,
                        ))
                out[frame_i] = dets
                if on_frame:
                    on_frame(frame_i, dets)
                done += 1
                if progress:
                    progress(done, len(frames))
                if device == "cuda":
                    torch.cuda.empty_cache()  # [cheesecake] V1 clears every image
        finally:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        return out


register(LocateAnything())
