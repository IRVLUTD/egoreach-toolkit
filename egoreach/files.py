from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

from .episode import EpisodeError


def git_commit(path: Path) -> str | None:
    """Git revision description for `path`, or None if git cannot read it."""
    try:
        return subprocess.run(
            ["git", "-C", str(path), "describe", "--always", "--dirty", "--abbrev=40"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path: Path, block: int = 8 << 20) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def save_npz(path: Path, compressed: bool = False, **arrays) -> None:
    """Arrays -> an .npz at `path`, written through a .partial file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".partial.npz")
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


def load_camera_poses(path: Path, frame_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Step 02's poses for frame_idx -> (R_c2w (T, 3, 3), t_c2w (T, 3), gravity_aligned)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        index = {int(f): i for i, f in enumerate(z["frame_idx"])}
        missing = [int(f) for f in frame_idx if int(f) not in index]
        if missing:
            raise EpisodeError(f"{path.name} has no pose for {len(missing)} frames (first: {missing[0]})")
        rows = np.asarray([index[int(f)] for f in frame_idx], dtype=np.intp)
        R, t = np.asarray(z["R_c2w"], np.float64)[rows], np.asarray(z["t_c2w"], np.float64)[rows]
        aligned = bool(z["gravity_aligned"])
    if not (np.isfinite(R).all() and np.isfinite(t).all()):
        raise EpisodeError(f"{path.name} has non-finite poses")
    return R, t, aligned
