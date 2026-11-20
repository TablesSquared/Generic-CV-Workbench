"""pHash clustering for export sampling.

Groups frames with near-identical pHash into clusters, then keeps
ceil(cluster_size * keep_pct) frames per cluster (prefers frames with
the most boxes, then farthest-point sampling by hash)."""

from math import ceil
from pathlib import Path


def _hamming(a, b) -> int:
    """Hamming distance between two imagehash.ImageHash objects."""
    return a - b


def select_frames(
    frames_dir: Path,
    keep_pct: float,
    annotations_frames: dict,
    tau: int = 8,
) -> set[int]:
    """Return the set of frame indices to KEEP.

    keep_pct in [0.05, 1.0].  1.0 keeps everything.
    Only considers frames that have at least one box in annotations.
    """
    keep_pct = max(0.05, min(1.0, float(keep_pct)))
    frame_ids = sorted(int(k) for k, v in annotations_frames.items() if v)
    if keep_pct >= 1.0 or len(frame_ids) <= 1:
        return set(frame_ids)

    try:
        from PIL import Image
        import imagehash
    except ImportError:
        return set(frame_ids)

    hashes = {}
    for fi in frame_ids:
        p = frames_dir / f"{fi:05d}.jpg"
        if not p.exists():
            continue
        try:
            hashes[fi] = imagehash.phash(Image.open(p))
        except Exception:
            continue

    # Cluster by connected components under tau.
    ids = list(hashes.keys())
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Neighbour check is O(N^2); cheap for ≤600 frames.
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if _hamming(hashes[a], hashes[b]) <= tau:
                union(a, b)

    clusters: dict[int, list[int]] = {}
    for fi in ids:
        clusters.setdefault(find(fi), []).append(fi)

    kept: set[int] = set()
    for cluster in clusters.values():
        n_keep = max(1, ceil(len(cluster) * keep_pct))
        # Sort by box count desc; take top n_keep.
        cluster.sort(
            key=lambda fi: (-len(annotations_frames.get(str(fi), [])), fi)
        )
        kept.update(cluster[:n_keep])
    return kept


def preview_counts(
    frames_dir: Path,
    annotations_frames: dict,
    keep_pct: float,
    tau: int = 8,
) -> dict:
    """Return {total, kept, clusters} without mutating anything."""
    frame_ids = [int(k) for k, v in annotations_frames.items() if v]
    kept = select_frames(frames_dir, keep_pct, annotations_frames, tau=tau)
    return {
        "total": len(frame_ids),
        "kept": len(kept),
        "dropped": len(frame_ids) - len(kept),
    }
