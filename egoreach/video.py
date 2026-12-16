from __future__ import annotations

import queue
import threading
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

import numpy as np


def video_info(path: Path) -> dict:
    """{width, height, frames (0 if unknown), codec} of the first video stream."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return {
            "width": s.codec_context.width,
            "height": s.codec_context.height,
            "frames": int(s.frames or 0),
            "codec": s.codec_context.name,
        }


def iter_stereo_frames(
    left: Path, right: Path, limit: int | None = None, fmt: str = "rgb24"
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (i, left, right) frame pairs, (H, W, 3) uint8 in `fmt`; at most `limit` pairs."""
    import av

    with av.open(str(left)) as cl, av.open(str(right)) as cr:
        sl, sr = cl.streams.video[0], cr.streams.video[0]
        sl.thread_type = sr.thread_type = "AUTO"
        frames = islice(zip(cl.decode(sl), cr.decode(sr), strict=True), limit)
        for i, (fl, fr) in enumerate(frames):
            yield i, fl.to_ndarray(format=fmt), fr.to_ndarray(format=fmt)


def frame_pts(path: Path) -> np.ndarray:
    """(N,) int64 pts of every frame; frame i has the i-th smallest pts."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        pts = [p.pts for p in c.demux(s) if p.pts is not None and p.size > 0]
    return np.sort(np.asarray(pts, np.int64))


def iter_video_range(
    path: Path, start: int, stop: int, pts: np.ndarray | None = None, fmt: str = "bgr24"
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (i, frame) for frames [start, stop), seeking to `start`; `pts` from frame_pts()."""
    import av

    pts = frame_pts(path) if pts is None else pts
    stop = min(stop, len(pts))
    if start >= stop:
        return
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(int(pts[start]), stream=s, backward=True, any_frame=False)
        want = start
        for frame in c.decode(s):
            if frame.pts is None or frame.pts < pts[want]:
                continue
            if frame.pts != pts[want]:
                raise RuntimeError(f"{path}: expected frame {want} at pts {pts[want]}, decoded pts {frame.pts}")
            yield want, frame.to_ndarray(format=fmt)
            want += 1
            if want == stop:
                return
    raise RuntimeError(f"{path}: decoding ended at frame {want}, before frame {stop}")


def prefetch(items: Iterable, depth: int = 8) -> Iterator:
    """Iterate `items` from a background thread, up to `depth` ahead; its exceptions are re-raised here."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    done, stop = object(), threading.Event()

    def enqueue(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
            except queue.Full:
                continue
            return True
        return False

    def produce():
        try:
            for item in items:
                if not enqueue(item):
                    return
        except BaseException as e:
            enqueue(e)
        else:
            enqueue(done)

    t = threading.Thread(target=produce, daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        t.join(timeout=5)
