import json
import shutil
import subprocess
from pathlib import Path


MAX_DURATION_S = 600  # [cheesecake] 10-min cap; editorial operations (trim/concat) may re-enter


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


def transcode_and_extract(
    src: Path, out_video: Path, frames_dir: Path, fps: int,
    max_duration_s: float | None = MAX_DURATION_S,
) -> dict:
    """
    Transcode to browser-friendly H.264 MP4 and extract one JPEG per frame at `fps`.
    Returns {fps, total_frames, duration_s, width, height}.
    """
    ensure_ffmpeg()
    info = probe(src)
    if max_duration_s is not None and info["duration_s"] > max_duration_s + 0.5:
        raise ValueError(f"video too long: {info['duration_s']:.1f}s (max {max_duration_s}s)")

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
            "-start_number", "0",  # [cheesecake] the web page counts frames from 0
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


def trim_video(src: Path, out: Path, start_s: float, end_s: float) -> None:
    """ffmpeg -ss/-to re-encode to a new file. start_s < end_s."""
    ensure_ffmpeg()
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{start_s:.3f}", "-to", f"{end_s:.3f}",
            "-i", str(src),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an",
            str(out),
        ],
        capture_output=True, check=True,
    )


def concat_videos(sources: list[Path], out: Path) -> None:
    """Re-encode each source to a common format and concatenate. More
    reliable than `-f concat` when inputs differ in codec/fps/size."""
    ensure_ffmpeg()
    if len(sources) < 2:
        raise ValueError("need at least 2 sources to concat")
    inputs = []
    filter_parts = []
    for i, s in enumerate(sources):
        inputs += ["-i", str(s)]
        # scale + fps normalize each stream, strip audio
        filter_parts.append(
            f"[{i}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
            f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30,setsar=1[v{i}]"
        )
    concat_chain = "".join(f"[v{i}]" for i in range(len(sources)))
    filter_complex = (
        "; ".join(filter_parts)
        + f"; {concat_chain}concat=n={len(sources)}:v=1:a=0[outv]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[outv]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an",
            str(out),
        ],
        capture_output=True, check=True,
    )
