import json
import shutil
import subprocess
from pathlib import Path


MAX_DURATION_S = 60  # [cheesecake] 1-min cap from Q 2026-11-20


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg/ffprobe not found on PATH")


def probe(path: Path) -> dict:
    """Return duration, width, height for a video."""
    ensure_ffmpeg()
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,duration",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(out.stdout)
    stream = data["streams"][0]
    duration = float(stream.get("duration") or data["format"]["duration"])
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "duration_s": duration,
    }


def transcode_and_extract(src: Path, out_video: Path, frames_dir: Path, fps: int) -> dict:
    """
    Transcode to browser-friendly H.264 MP4 and extract one JPEG per frame at `fps`.
    Returns {fps, total_frames, duration_s, width, height}.
    """
    ensure_ffmpeg()
    info = probe(src)
    if info["duration_s"] > MAX_DURATION_S + 0.5:
        raise ValueError(f"video too long: {info['duration_s']:.1f}s (max {MAX_DURATION_S}s)")

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an",
            str(out_video),
        ],
        capture_output=True, check=True,
    )

    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src),
            "-vf", f"fps={fps}",
            "-q:v", "3",
            str(frames_dir / "%05d.jpg"),
        ],
        capture_output=True, check=True,
    )

    total = sum(1 for _ in frames_dir.glob("*.jpg"))
    return {
        "fps": fps,
        "total_frames": total,
        "duration_s": info["duration_s"],
        "width": info["width"],
        "height": info["height"],
    }
