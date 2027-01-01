import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("GCV_DATA_DIR", Path.cwd() / "projects"))


def models_dir() -> Path:
    d = Path(os.environ.get("GCV_MODELS_DIR", Path.cwd() / "models"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def exports_dir() -> Path:
    d = Path(os.environ.get("GCV_EXPORTS_DIR", Path.cwd() / "exports"))
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Project:
    id: str
    root: Path

    @property
    def video_path(self) -> Path:
        return self.root / "video.mp4"

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @property
    def annotations_path(self) -> Path:
        return self.root / "annotations.json"

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"


def new_project() -> Project:
    pid = uuid.uuid4().hex[:12]
    root = data_dir() / pid
    root.mkdir(parents=True, exist_ok=True)
    (root / "frames").mkdir(exist_ok=True)
    return Project(id=pid, root=root)


def get_project(pid: str) -> Project | None:
    # [cheesecake] "..", or a path in the id, must never leave the projects folder
    if pid in ("", ".", "..") or Path(pid).name != pid:
        return None
    root = data_dir() / pid
    if not root.is_dir():
        return None
    return Project(id=pid, root=root)


def list_projects() -> list[dict]:
    out = []
    root = data_dir()
    if not root.is_dir():
        return out
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        meta = p / "meta.json"
        try:
            data = json.loads(meta.read_text())
        except (OSError, json.JSONDecodeError):
            data = {}
        out.append({"id": p.name, **data})
    return out


def delete_project(pid: str) -> bool:
    proj = get_project(pid)
    if proj is None:
        return False
    shutil.rmtree(proj.root)
    return True


def write_json_atomic(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default
