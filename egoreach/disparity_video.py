from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np

FORMAT = "egoreach.disparity_video/1"
TAG = "EGOREACH"
INVALID = 0  # stored value of a pixel without disparity


class DisparityVideoWriter:
    """Writes (h, w) uint16 frames to a lossless FFV1 .mkv, `meta` as JSON in its EGOREACH tag."""

    def __init__(self, path: Path, grid_size: tuple[int, int], meta: dict, fps: int = 30):
        import av

        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.name + ".partial")
        self.width, self.height = grid_size
        self.count = 0
        self.container = av.open(str(self.tmp), "w", format="matroska")
        self.container.metadata[TAG] = json.dumps({"format": FORMAT, **meta}, separators=(",", ":"))
        s = self.container.add_stream("ffv1", rate=fps)
        s.width, s.height, s.pix_fmt = self.width, self.height, "gray16le"
        s.options = {"level": "3", "g": "1", "slices": "4", "slicecrc": "1"}  # intra-only, checksummed slices
        self.stream = s

    def write(self, frame: np.ndarray) -> None:
        """Append one (h, w) uint16 frame."""
        import av

        if frame.dtype != np.uint16 or frame.shape != (self.height, self.width):
            raise ValueError(f"expected uint16 {self.height}x{self.width}, got {frame.dtype} {frame.shape}")
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="gray16le")
        vf.pts = self.count
        for packet in self.stream.encode(vf):
            self.container.mux(packet)
        self.count += 1

    def close(self) -> None:
        """Finish the file and move it into place."""
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        """Close and delete the partial file."""
        self.container.close()
        self.tmp.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()


def read_meta(path: Path) -> dict:
    """The metadata dict in a disparity video's EGOREACH tag."""
    import av

    with av.open(str(path)) as c:
        tags = {k.upper(): v for k, v in c.metadata.items()}
    if TAG not in tags:
        raise ValueError(f"{path}: no {TAG} tag, not an EgoREACH disparity video")
    meta = json.loads(tags[TAG])
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r}, expected {FORMAT!r}")
    return meta


def iter_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield the stored (h, w) uint16 frames in order."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for f in c.decode(s):
            yield f.to_ndarray(format="gray16le")


def to_disparity(stored: np.ndarray, meta: dict) -> np.ndarray:
    """Stored uint16 frame -> float32 disparity, px at full resolution; NaN where invalid."""
    d = stored.astype(np.float32) / float(meta["disparity_scale"])
    d[stored == INVALID] = np.nan
    return d


def to_depth(stored: np.ndarray, meta: dict) -> np.ndarray:
    """Stored uint16 frame -> float32 depth, m; NaN where invalid."""
    return (meta["fx"] * meta["baseline_m"]) / to_disparity(stored, meta)
