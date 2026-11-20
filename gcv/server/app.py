from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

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

app = FastAPI(title="gcv")

app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB / "index.html").read_text(encoding="utf-8")


@app.get("/api/projects")
def api_list():
    return list_projects()


@app.post("/api/projects")
async def api_create(video: UploadFile, fps: int = 10):
    proj = new_project()
    raw = proj.root / f"raw_{video.filename}"
    with raw.open("wb") as f:
        while chunk := await video.read(1 << 20):
            f.write(chunk)
    try:
        info = transcode_and_extract(raw, proj.video_path, proj.frames_dir, fps=fps)
    except ValueError as e:
        delete_project(proj.id)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        delete_project(proj.id)
        raise HTTPException(status_code=500, detail=f"ffmpeg failed: {e}")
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
    return {"id": proj.id, **meta}


@app.get("/api/projects/{pid}")
def api_get(pid: str):
    proj = get_project(pid)
    if proj is None:
        raise HTTPException(404)
    return {
        "id": proj.id,
        "meta": read_json(proj.meta_path, {}),
        "annotations": read_json(proj.annotations_path, {}),
    }


@app.delete("/api/projects/{pid}")
def api_delete(pid: str):
    if not delete_project(pid):
        raise HTTPException(404)
    return {"ok": True}


@app.get("/api/projects/{pid}/video")
def api_video(pid: str):
    proj = get_project(pid)
    if proj is None or not proj.video_path.exists():
        raise HTTPException(404)
    return FileResponse(proj.video_path, media_type="video/mp4")


@app.get("/api/projects/{pid}/frame/{n}")
def api_frame(pid: str, n: int):
    proj = get_project(pid)
    if proj is None:
        raise HTTPException(404)
    f = proj.frames_dir / f"{n:05d}.jpg"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg")


@app.put("/api/projects/{pid}/annotations")
async def api_put_annotations(pid: str, data: dict):
    proj = get_project(pid)
    if proj is None:
        raise HTTPException(404)
    write_json_atomic(proj.annotations_path, data)
    return {"ok": True}


@app.get("/api/projects/{pid}/export")
def api_export(pid: str):
    proj = get_project(pid)
    if proj is None:
        raise HTTPException(404)
    meta = read_json(proj.meta_path, {})
    ann = read_json(proj.annotations_path, {})
    blob = build_coco_zip(pid, meta, ann, proj.frames_dir)
    return Response(
        content=blob,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{pid}_coco.zip"'},
    )
