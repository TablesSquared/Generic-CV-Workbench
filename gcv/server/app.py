from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file

from .coco import build_coco_zip
from .storage import (
    delete_project,
    get_project,
    list_projects,
    new_project,
    read_json,
    write_json_atomic,
)
from .video import transcode_and_extract
from .. import plugins
from ..plugins.base import Detection

WEB = Path(__file__).resolve().parent.parent / "web" / "static"

app = Flask(__name__, static_folder=str(WEB), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # [cheesecake] 2 GiB upload cap


@app.get("/")
def index():
    return (WEB / "index.html").read_text(encoding="utf-8")


@app.get("/api/projects")
def api_list():
    return jsonify(list_projects())


@app.post("/api/projects")
def api_create():
    video = request.files.get("video")
    if video is None or not video.filename:
        abort(400, description="missing 'video' file field")
    fps = int(request.args.get("fps", 10))

    proj = new_project()
    raw = proj.root / f"raw_{video.filename}"
    video.save(str(raw))
    try:
        info = transcode_and_extract(raw, proj.video_path, proj.frames_dir, fps=fps)
    except ValueError as e:
        delete_project(proj.id)
        abort(400, description=str(e))
    except Exception as e:
        delete_project(proj.id)
        abort(500, description=f"ffmpeg failed: {e}")
    raw.unlink(missing_ok=True)

    meta = {"name": video.filename, **info}
    write_json_atomic(proj.meta_path, meta)
    write_json_atomic(proj.annotations_path, {
        "version": 1,
        "fps": info["fps"],
        "total_frames": info["total_frames"],
        "classes": [],
        "frames": {},
    })
    return jsonify({"id": proj.id, **meta})


@app.get("/api/projects/<pid>")
def api_get(pid: str):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    return jsonify({
        "id": proj.id,
        "meta": read_json(proj.meta_path, {}),
        "annotations": read_json(proj.annotations_path, {}),
    })


@app.delete("/api/projects/<pid>")
def api_delete(pid: str):
    if not delete_project(pid):
        abort(404)
    return jsonify({"ok": True})


@app.get("/api/projects/<pid>/video")
def api_video(pid: str):
    proj = get_project(pid)
    if proj is None or not proj.video_path.exists():
        abort(404)
    return send_file(proj.video_path, mimetype="video/mp4")


@app.get("/api/projects/<pid>/frame/<int:n>")
def api_frame(pid: str, n: int):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    f = proj.frames_dir / f"{n:05d}.jpg"
    if not f.exists():
        abort(404)
    return send_file(f, mimetype="image/jpeg")


@app.put("/api/projects/<pid>/annotations")
def api_put_annotations(pid: str):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    data = request.get_json(silent=True)
    if data is None:
        abort(400, description="expected JSON body")
    write_json_atomic(proj.annotations_path, data)
    return jsonify({"ok": True})


@app.get("/api/plugins")
def api_plugins():
    return jsonify(plugins.available())


@app.post("/api/projects/<pid>/infer")
def api_infer(pid: str):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    body = request.get_json(silent=True) or {}
    model = body.get("model")
    threshold = float(body.get("threshold", 0.2))
    mode = body.get("mode", "merge")  # merge | replace

    labeller = plugins.get(model or "")
    if labeller is None:
        abort(400, description=f"unknown model: {model}")
    ok, reason = labeller.available()
    if not ok:
        abort(400, description=reason)

    ann = read_json(proj.annotations_path, {})
    classes = ann.get("classes", [])
    if not classes:
        abort(400, description="add at least one class before auto-labelling")
    queries = [c["name"] for c in classes]
    class_ids = [c["id"] for c in classes]

    frames = sorted(proj.frames_dir.glob("*.jpg"))
    frame_pairs = [(int(f.stem), f) for f in frames]

    try:
        results = labeller.run(frame_pairs, queries, threshold=threshold)
    except Exception as e:
        abort(500, description=f"inference failed: {e}")

    out_frames = ann.get("frames", {})
    if mode == "replace":
        out_frames = {}

    added = 0
    for frame_i, dets in results.items():
        key = str(frame_i)
        existing = out_frames.get(key, [])
        if mode == "merge":
            existing = [b for b in existing if b.get("source") != "model"]
        new_boxes = []
        for d in dets:
            if not (0 <= d.class_idx < len(class_ids)):
                continue
            new_boxes.append({
                "id": f"m_{frame_i}_{len(new_boxes)}",
                "class_id": class_ids[d.class_idx],
                "x": round(d.x, 2), "y": round(d.y, 2),
                "w": round(d.w, 2), "h": round(d.h, 2),
                "source": "model",
                "confidence": round(d.confidence, 4),
            })
        added += len(new_boxes)
        out_frames[key] = existing + new_boxes

    ann["frames"] = out_frames
    write_json_atomic(proj.annotations_path, ann)
    return jsonify({"ok": True, "added": added, "frames_touched": len(results)})


@app.get("/api/projects/<pid>/export")
def api_export(pid: str):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    meta = read_json(proj.meta_path, {})
    ann = read_json(proj.annotations_path, {})
    blob = build_coco_zip(pid, meta, ann, proj.frames_dir)
    return Response(
        blob,
        mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{pid}_coco.zip"'},
    )


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(500)
def _err(e):
    return jsonify({"error": getattr(e, "description", str(e))}), e.code
