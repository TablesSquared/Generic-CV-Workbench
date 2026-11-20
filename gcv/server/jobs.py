import threading
import time
import uuid
from dataclasses import asdict, dataclass, field


@dataclass
class Job:
    id: str
    model: str = ""
    status: str = "pending"      # pending | running | done | error
    done: int = 0
    total: int = 0
    added: int = 0
    frames_touched: int = 0
    error: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    # frame_updates: list of {"frame_i": int, "boxes": [box, ...]}
    # append-only so clients can tail with a cursor for real-time rendering
    frame_updates: list = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("frame_updates", None)
        end = self.finished_at or time.time()
        d["elapsed_s"] = round(end - self.started_at, 2) if self.started_at else 0
        if self.done > 0 and self.status == "running":
            per = (end - self.started_at) / self.done
            d["eta_s"] = round(per * (self.total - self.done), 1)
        else:
            d["eta_s"] = None
        d["updates_total"] = len(self.frame_updates)
        return d


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, model: str, total: int) -> Job:
        jid = uuid.uuid4().hex[:12]
        job = Job(id=jid, model=model, total=total, status="running",
                  started_at=time.time())
        with self._lock:
            self._jobs[jid] = job
        return job

    def get(self, jid: str) -> Job | None:
        return self._jobs.get(jid)

    def update(self, jid: str, **kwargs) -> None:
        job = self._jobs.get(jid)
        if not job:
            return
        for k, v in kwargs.items():
            setattr(job, k, v)


jobs = JobRegistry()
