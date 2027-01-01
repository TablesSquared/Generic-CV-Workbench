import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file

from .coco import build_coco_zip
from .dedup import preview_counts, select_frames
from .jobs import jobs as job_registry
from .storage import (
    data_dir,
    delete_project,
    exports_dir,
    get_project,
    list_projects,
    models_dir,
    new_project,
    read_json,
    write_json_atomic,
)
from .video import concat_videos, transcode_and_extract, trim_video
from .. import plugins
from ..plugins.base import Detection


def _folder_paths() -> dict:
    return {
        "projects": str(data_dir().resolve()),
        "models":   str(models_dir().resolve()),
        "exports":  str(exports_dir().resolve()),
    }


def _open_in_explorer(path: Path) -> None:
    path = path.resolve()
    if sys.platform == "win32":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])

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
    fps = request.args.get("fps", 10, type=int)
    if not 1 <= fps <= 60:
        abort(400, description="fps must be between 1 and 60")

    proj = new_project()
    raw = proj.root / f"raw{Path(video.filename).suffix}"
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
    # Expand per-class query aliases: one class → one or more detection prompts.
    # All queries contributed by class C get mapped back to C.
    queries: list[str] = []
    class_ids: list[int] = []
    for c in classes:
        aliases = [q for q in (c.get("queries") or []) if q.strip()]
        if not aliases:
            aliases = [c["name"]]
        for q in aliases:
            queries.append(q)
            class_ids.append(c["id"])

    frames = sorted(proj.frames_dir.glob("*.jpg"))
    frame_pairs = [(int(f.stem), f) for f in frames]
    job = job_registry.create(model=model, total=len(frame_pairs))

    all_new = {}  # frame_i -> list of box dicts, accumulated for end-of-run persist

    def _run():
        try:
            def progress_cb(done, total):
                job_registry.update(job.id, done=done, total=total)

            def on_frame_cb(frame_i, dets):
                boxes = []
                for d in dets:
                    if not (0 <= d.class_idx < len(class_ids)):
                        continue
                    boxes.append({
                        "id": f"m_{frame_i}_{len(boxes)}",
                        "class_id": class_ids[d.class_idx],
                        "x": round(d.x, 2), "y": round(d.y, 2),
                        "w": round(d.w, 2), "h": round(d.h, 2),
                        "source": "model",
                        "confidence": round(d.confidence, 4),
                    })
                all_new[frame_i] = boxes
                # list.append is thread-safe in CPython; no lock needed for append.
                job.frame_updates.append({"frame_i": frame_i, "boxes": boxes})

            labeller.run(
                frame_pairs, queries, threshold=threshold,
                progress=progress_cb, on_frame=on_frame_cb,
            )

            # [cheesecake] read again: the user may have saved edits during the run
            ann = read_json(proj.annotations_path, {})
            out_frames = ann.get("frames", {})
            if mode == "replace":
                out_frames = {}
            added = 0
            for frame_i, new_boxes in all_new.items():
                key = str(frame_i)
                existing = out_frames.get(key, [])
                if mode == "merge":
                    existing = [b for b in existing if b.get("source") != "model"]
                out_frames[key] = existing + new_boxes
                added += len(new_boxes)
            ann["frames"] = out_frames
            write_json_atomic(proj.annotations_path, ann)
            job_registry.update(
                job.id, status="done", added=added,
                frames_touched=len(all_new), finished_at=time.time(),
            )
        except Exception as e:
            job_registry.update(
                job.id, status="error", error=str(e), finished_at=time.time(),
            )

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job_id": job.id, "total": job.total, "mode": mode})


@app.get("/api/jobs/<jid>")
def api_job(jid: str):
    job = job_registry.get(jid)
    if job is None:
        abort(404)
    since = int(request.args.get("since", 0))
    data = job.summary()
    # snapshot the current length first, then slice — append-only guarantees
    # no index shifts between these two reads.
    total_updates = len(job.frame_updates)
    data["new_frames"] = job.frame_updates[since:total_updates]
    data["cursor"] = total_updates
    return jsonify(data)


@app.get("/api/projects/<pid>/export")
def api_export(pid: str):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    keep_pct = float(request.args.get("keep_pct", 1.0))
    meta = read_json(proj.meta_path, {})
    ann = read_json(proj.annotations_path, {})

    keep_only = None
    if keep_pct < 1.0:
        keep_only = select_frames(proj.frames_dir, keep_pct, ann.get("frames", {}))

    blob = build_coco_zip(pid, meta, ann, proj.frames_dir, keep_only=keep_only)

    ts = time.strftime("%Y%m%d-%H%M%S")
    pct_tag = f"_s{int(keep_pct * 100)}" if keep_pct < 1.0 else ""
    filename = f"{pid}_{ts}{pct_tag}.zip"
    (exports_dir() / filename).write_bytes(blob)

    return Response(
        blob,
        mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/projects/<pid>/dedup_preview")
def api_dedup_preview(pid: str):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    keep_pct = float(request.args.get("keep_pct", 0.5))
    ann = read_json(proj.annotations_path, {})
    return jsonify(preview_counts(proj.frames_dir, ann.get("frames", {}), keep_pct))


@app.post("/api/projects/<pid>/trim")
def api_trim(pid: str):
    proj = get_project(pid)
    if proj is None:
        abort(404)
    body = request.get_json(silent=True) or {}
    try:
        start_f = int(body["start"])
        end_f = int(body["end"])
    except (KeyError, TypeError, ValueError):
        abort(400, description="expected JSON {start, end} frame indices")
    meta = read_json(proj.meta_path, {})
    fps = meta.get("fps", 10)
    if end_f <= start_f:
        abort(400, description="end must be greater than start")
    start_s = start_f / fps
    end_s = (end_f + 1) / fps

    new_proj = new_project()
    tmp = new_proj.root / "trim_src.mp4"
    try:
        trim_video(proj.video_path, tmp, start_s, end_s)
        info = transcode_and_extract(
            tmp, new_proj.video_path, new_proj.frames_dir, fps=fps,
            max_duration_s=None,
        )
    except Exception as e:
        delete_project(new_proj.id)
        abort(500, description=f"trim failed: {e}")
    finally:
        tmp.unlink(missing_ok=True)

    new_meta = {"name": f"{meta.get('name', pid)} [trim {start_f}-{end_f}]", **info}
    write_json_atomic(new_proj.meta_path, new_meta)

    # remap boxes: frame_i in source → (frame_i - start_f) in new project
    src_ann = read_json(proj.annotations_path, {})
    remapped_frames = {}
    for key, boxes in (src_ann.get("frames") or {}).items():
        try:
            old_f = int(key)
        except ValueError:
            continue
        if start_f <= old_f <= end_f:
            remapped_frames[str(old_f - start_f)] = boxes
    write_json_atomic(new_proj.annotations_path, {
        "version": 1,
        "fps": info["fps"],
        "total_frames": info["total_frames"],
        "classes": src_ann.get("classes", []),
        "frames": remapped_frames,
        "preset": src_ann.get("preset", {}),
    })
    return jsonify({"id": new_proj.id, **new_meta})


@app.post("/api/projects/<pid>/splice")
def api_splice(pid: str):
    """Prepend / append an uploaded video to the project's video.
    Form data: video (file), position = 'before' | 'after'. Boxes dropped."""
    proj = get_project(pid)
    if proj is None:
        abort(404)
    other = request.files.get("video")
    if other is None or not other.filename:
        abort(400, description="missing 'video' file field")
    position = request.form.get("position", "after")
    if position not in ("before", "after"):
        abort(400, description="position must be 'before' or 'after'")
    meta = read_json(proj.meta_path, {})
    fps = meta.get("fps", 10)

    new_proj = new_project()
    other_raw = new_proj.root / f"other{Path(other.filename).suffix}"
    other.save(str(other_raw))
    merged = new_proj.root / "merged.mp4"
    try:
        sources = [other_raw, proj.video_path] if position == "before" else [proj.video_path, other_raw]
        concat_videos(sources, merged)
        info = transcode_and_extract(
            merged, new_proj.video_path, new_proj.frames_dir, fps=fps,
            max_duration_s=None,
        )
    except Exception as e:
        delete_project(new_proj.id)
        abort(500, description=f"splice failed: {e}")
    finally:
        other_raw.unlink(missing_ok=True)
        merged.unlink(missing_ok=True)

    new_meta = {"name": f"{meta.get('name', pid)} [+{position}]", **info}
    write_json_atomic(new_proj.meta_path, new_meta)
    write_json_atomic(new_proj.annotations_path, {
        "version": 1,
        "fps": info["fps"],
        "total_frames": info["total_frames"],
        "classes": read_json(proj.annotations_path, {}).get("classes", []),
        "frames": {},
    })
    return jsonify({"id": new_proj.id, **new_meta})


@app.get("/api/folders")
def api_folders():
    return jsonify(_folder_paths())


@app.post("/api/open_folder")
def api_open_folder():
    body = request.get_json(silent=True) or {}
    which = body.get("which")
    paths = _folder_paths()
    if which not in paths:
        abort(400, description=f"unknown folder: {which}")
    try:
        _open_in_explorer(Path(paths[which]))
    except Exception as e:
        abort(500, description=f"could not open folder: {e}")
    return jsonify({"ok": True, "path": paths[which]})


@app.get("/api/exports")
def api_exports_list():
    d = exports_dir()
    out = []
    for p in sorted(d.glob("*.zip"), key=lambda x: x.stat().st_mtime, reverse=True):
        s = p.stat()
        out.append({"name": p.name, "size": s.st_size, "mtime": int(s.st_mtime)})
    return jsonify(out)


@app.get("/api/exports/<name>")
def api_exports_download(name: str):
    p = (exports_dir() / name).resolve()
    if not p.is_file() or exports_dir().resolve() not in p.parents:
        abort(404)
    return send_file(p, mimetype="application/zip", as_attachment=True, download_name=name)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(500)
def _err(e):
    return jsonify({"error": getattr(e, "description", str(e))}), e.code
