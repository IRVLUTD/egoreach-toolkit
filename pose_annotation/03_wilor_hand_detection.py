#!/usr/bin/env python3
"""Step 03: every hand in every frame of both views, with WiLoR's detector.

In:  <episode>/stereo_left.mp4, stereo_right.mp4, calib.yaml, timestamps.jsonl
Out: <episode>/wilor_hand_detection.npz: box, score, handedness and 21 keypoints of each hand in each view
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from egoreach.episode import WILOR_HAND_DETECTION, Episode  # noqa: E402
from egoreach.files import git_commit  # noqa: E402
from egoreach.hand_detection import (  # noqa: E402
    CAMERAS,
    DEFAULT_WEIGHTS,
    FORMAT,
    IMGSZ,
    MIN_SCORE,
    WILOR_ROOT,
    HandDetections,
    WilorHandDetector,
)
from egoreach.video import iter_stereo_frames, prefetch  # noqa: E402


def batched(pairs, size: int):
    """Lists of `size` items from an iterable (the last may be shorter)."""
    batch = []
    for p in pairs:
        batch.append(p)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Step 03: every hand in every frame of both views, with WiLoR's detector."
    )
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--out", type=Path, default=None, help=f"output (default: <episode>/{WILOR_HAND_DETECTION})")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="WiLoR detector checkpoint")
    ap.add_argument(
        "--min-score",
        type=float,
        default=MIN_SCORE,
        help=f"lowest detection score kept (default {MIN_SCORE}; boxes below it are not stored)",
    )
    ap.add_argument("--imgsz", type=int, default=IMGSZ, help=f"detector input size, px (default {IMGSZ}, as trained)")
    ap.add_argument(
        "--class-nms",
        action="store_true",
        help="suppress overlaps only within each handedness class (Ultralytics' default), which can "
        "leave a left and a right box on one hand",
    )
    ap.add_argument("--batch", type=int, default=4, help="stereo pairs per detector batch (default 4)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames (for a quick test)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ep = Episode(args.episode)
    calib = ep.calib
    ep.check_videos()
    n = ep.num_frames if args.limit is None else min(args.limit, ep.num_frames)
    out = args.out or ep.path(WILOR_HAND_DETECTION)
    if not 0 <= args.min_score <= 1 or args.batch < 1:
        ap.error("--min-score must be within [0, 1] and --batch at least 1")

    detector = WilorHandDetector(
        args.weights, device=args.device, min_score=args.min_score, imgsz=args.imgsz, agnostic_nms=not args.class_nms
    )
    print(f"episode {ep.root}: {n} frames {calib.width}x{calib.height}, both views")
    print(
        f"detector {detector.weights.name}: imgsz {detector.imgsz}, min score {detector.min_score}, NMS "
        f"{'per class' if args.class_nms else 'across classes'}, Ultralytics {detector.ultralytics_version}"
    )

    frames = []
    hands = np.zeros(len(CAMERAS), np.int64)
    t0 = t_last = time.time()
    for batch in batched(
        prefetch(iter_stereo_frames(ep.left_video, ep.right_video, limit=n, fmt="bgr24")), args.batch
    ):
        dets = detector.detect([img for _, left, right in batch for img in (left, right)])
        for k, (i, _, _) in enumerate(batch):
            per_camera = dets[len(CAMERAS) * k : len(CAMERAS) * (k + 1)]
            frames.append((i, per_camera))
            hands += [len(d.score) for d in per_camera]
            if (i + 1) % 300 == 0 or i + 1 == n:
                now = time.time()
                rate = 300 / (now - t_last) if (i + 1) % 300 == 0 else (i + 1) / (now - t0)
                print(
                    f"  {i + 1}/{n} frames, {rate:.1f} fps, hands so far: {hands[0]} left view, {hands[1]} right view",
                    flush=True,
                )
                t_last = now
    if len(frames) != n:
        raise RuntimeError(f"decoded {len(frames)} frame pairs, expected {n}")
    dt = time.time() - t0

    meta = {
        "format": FORMAT,
        "image_size": [calib.width, calib.height],
        "frames": n,
        "episode_frames": ep.num_frames,
        "cameras": list(CAMERAS),
        "detector": detector.describe(),
        "keypoints": "21 hand joints in WiLoR's order (OpenPose hand): wrist, then thumb, index, middle, ring and "
        "little finger, 4 each from base to tip",
        "seconds": round(dt, 1),
        "code": {"egoreach": git_commit(REPO), "wilor": git_commit(WILOR_ROOT)},
    }
    result = HandDetections.from_frames(frames, meta)
    result.save(out)
    per_frame = result.offsets[..., 1]
    print(
        f"done: {n} frames in {dt:.0f} s ({n / dt:.1f} fps); {len(result.score)} hands "
        f"({int(result.is_right.sum())} right, {int((~result.is_right).sum())} left); frames with a hand: "
        f"{np.mean(per_frame[:, 0] > 0) * 100:.1f} % left view, {np.mean(per_frame[:, 1] > 0) * 100:.1f} % right view "
        f"-> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
