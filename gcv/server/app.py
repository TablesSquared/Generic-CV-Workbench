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
