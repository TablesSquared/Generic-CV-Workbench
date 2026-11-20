import io
import json
import zipfile
from pathlib import Path


def build_coco_zip(
    project_id: str,
    meta: dict,
    annotations: dict,
    frames_dir: Path,
    keep_only: set[int] | None = None,
) -> bytes:
    """
    Minimal COCO-format zip:
      images/      — every frame referenced by any box
      annotations.json  — COCO structure
    """
    classes = annotations.get("classes", [])
    frames = annotations.get("frames", {})
    width = meta.get("width", 0)
    height = meta.get("height", 0)

    coco = {
        "info": {"description": f"Generic-CV-Thing V2 export — project {project_id}"},
        "licenses": [],
        "categories": [
            {"id": c["id"], "name": c["name"], "supercategory": ""}
            for c in classes
        ],
        "images": [],
        "annotations": [],
    }

    ann_id = 1
    for frame_key, boxes in sorted(frames.items(), key=lambda kv: int(kv[0])):
        if not boxes:
            continue
        frame_n = int(frame_key)
        if keep_only is not None and frame_n not in keep_only:
            continue
        src = frames_dir / f"{frame_n:05d}.jpg"
        if not src.exists():
            continue
        file_name = f"images/{project_id}_{frame_n:05d}.jpg"
        coco["images"].append({
            "id": frame_n,
            "file_name": file_name,
            "width": width,
            "height": height,
        })
        for b in boxes:
            coco["annotations"].append({
                "id": ann_id,
                "image_id": frame_n,
                "category_id": b["class_id"],
                "bbox": [b["x"], b["y"], b["w"], b["h"]],
                "area": b["w"] * b["h"],
                "iscrowd": 0,
            })
            ann_id += 1

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("annotations.json", json.dumps(coco, indent=2))
        for img in coco["images"]:
            src = frames_dir / f"{img['id']:05d}.jpg"
            zf.write(src, img["file_name"])
    return buf.getvalue()
