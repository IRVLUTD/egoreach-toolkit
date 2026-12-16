#!/usr/bin/env python3
"""Step 04: a MANO hand from WiLoR for every hand that step 03 detected.

In:  <episode>/stereo_left.mp4, stereo_right.mp4, calib.yaml, timestamps.jsonl, wilor_hand_detection.npz
Out: <episode>/wilor_hand_pose.npz: keypoints, MANO pose and shape, and camera translation of each detected hand
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from egoreach.episode import WILOR_HAND_DETECTION, WILOR_HAND_POSE, Episode  # noqa: E402
from egoreach.files import git_commit  # noqa: E402
from egoreach.hand_detection import CAMERAS, N_KPTS, HandDetections  # noqa: E402
from egoreach.mano import WILOR_RIGHT_POSE, wilor_to_sided  # noqa: E402
from egoreach.wilor_pose import (  # noqa: E402
    FORMAT,
    RESCALE,
    WILOR_ROOT,
    HandPoses,
    WilorPoseModel,
    crop_hands,
    rotmat_to_aa,
)


def crop_stream(videos: list[Path], pts: list[np.ndarray], det: HandDetections, n_frames: int, workers: int):
    """IterableDataset of each frame-view's crop_hands() items (row-tagged), and its shard count."""
    import torch
    from torch.utils.data import IterableDataset, get_worker_info

    from egoreach.video import iter_video_range

    # Contiguous blocks per worker, so each worker decodes its block once, in order
    n_blocks = max(1, -(-max(workers, 1) // len(CAMERAS)))
    bounds = np.linspace(0, n_frames, n_blocks + 1).round().astype(int)
    shards = [
        (c, int(bounds[b]), int(bounds[b + 1]))
        for c in range(len(CAMERAS))
        for b in range(n_blocks)
        if bounds[b + 1] > bounds[b]
    ]

    class CropStream(IterableDataset):
        def __iter__(self):
            info = get_worker_info()
            wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
            for c, f0, f1 in shards[wid::nw]:
                rows_of = [det.rows(t, c) for t in range(f0, f1)]
                first = next((k for k, r in enumerate(rows_of) if r.stop > r.start), None)
                if first is None:
                    continue
                last = max(k for k, r in enumerate(rows_of) if r.stop > r.start)
                for t, img in iter_video_range(videos[c], f0 + first, f0 + last + 1, pts[c], fmt="bgr24"):
                    rows = rows_of[t - f0]
                    if rows.stop == rows.start:
                        continue
                    items = crop_hands(img, det.bbox[rows], det.is_right[rows].astype(np.float32))
                    for it, row in zip(items, range(rows.start, rows.stop), strict=True):
                        it["row"] = row
                        it["img"] = torch.from_numpy(it["img"])  # through shared memory, not a pipe
                    yield items

    return CropStream(), len(shards)


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 04: a MANO hand from WiLoR for every hand that step 03 detected.")
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--detections", type=Path, default=None, help=f"default: <episode>/{WILOR_HAND_DETECTION}")
    ap.add_argument("--out", type=Path, default=None, help=f"output (default: <episode>/{WILOR_HAND_POSE})")
    ap.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="processes decoding and cropping (default: up to 8); the crop, not the GPU, sets the pace",
    )
    ap.add_argument("--frame-batch", type=int, default=64, help="frame-views per collected batch (default 64)")
    ap.add_argument("--crop-batch", type=int, default=256, help="crops per network forward (default 256)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames (for a quick test)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    import torch.multiprocessing as torch_mp
    from torch.utils.data import DataLoader

    from egoreach.video import frame_pts

    ep = Episode(args.episode)
    calib = ep.calib
    ep.check_videos()
    det = HandDetections.load(args.detections or ep.path(WILOR_HAND_DETECTION))
    if not np.array_equal(det.frame_idx, np.arange(len(det.frame_idx))) or len(det.frame_idx) > ep.num_frames:
        raise SystemExit("the detections must cover frames 0, 1, 2, ... of this episode (rerun step 03)")
    n = len(det.frame_idx) if args.limit is None else min(args.limit, len(det.frame_idx))
    n_rows = int(det.offsets[n - 1].reshape(-1, 2)[-1].sum()) if n else 0  # rows of the first n frames
    out_path = args.out or ep.path(WILOR_HAND_POSE)
    if args.workers < 0 or args.frame_batch < 1 or args.crop_batch < 1:
        ap.error("--workers must be >= 0 and the batch sizes >= 1")

    print(f"episode {ep.root}: {n} frames, {n_rows} detected hands, fx {calib.fx:.2f}")
    t_load = time.time()
    model = WilorPoseModel(args.device)
    print(f"WiLoR loaded in {time.time() - t_load:.0f} s; {args.workers} crop workers")

    # File_system sharing: the default strategy holds one file descriptor per shared tensor
    torch_mp.set_sharing_strategy("file_system")
    videos = [ep.left_video, ep.right_video]
    pts = [frame_pts(v) for v in videos]
    stream, n_shards = crop_stream(videos, pts, det, n, args.workers)
    loader = DataLoader(
        stream,
        batch_size=args.frame_batch,
        num_workers=args.workers,
        collate_fn=lambda batch: [it for items in batch for it in items],
    )

    valid = np.zeros(n_rows, bool)
    kpts2d = np.zeros((n_rows, N_KPTS, 2), np.float32)
    rotmat = np.zeros((n_rows, 16, 3, 3), np.float32)
    betas = np.zeros((n_rows, 10), np.float32)
    cam_t = np.zeros((n_rows, 3), np.float32)
    joints = np.zeros((n_rows, N_KPTS, 3), np.float32)
    t0 = t_last = time.time()
    done = 0
    for items in loader:
        for s in range(0, len(items), args.crop_batch):
            chunk = items[s : s + args.crop_batch]
            r = model.infer(chunk, calib.fx)
            rows = np.asarray([it["row"] for it in chunk])
            kpts2d[rows], rotmat[rows], betas[rows] = r["kpts2d"], r["rotmat"], r["betas"]
            cam_t[rows], joints[rows] = r["cam_t"], r["joints_local"]
            valid[rows] = True
            done += len(chunk)
        if time.time() - t_last > 30:
            print(f"  {done}/{n_rows} hands, {done / (time.time() - t0):.1f} hands/s", flush=True)
            t_last = time.time()
    dt = time.time() - t0
    if done != n_rows:
        raise RuntimeError(f"WiLoR returned {done} of {n_rows} hands")

    offsets = det.offsets[:n]
    is_right = det.is_right[:n_rows].astype(bool)
    pose = rotmat_to_aa(rotmat)
    meta = {
        "format": FORMAT,
        "image_size": [calib.width, calib.height],
        "frames": n,
        "episode_frames": ep.num_frames,
        "cameras": list(CAMERAS),
        "fx": calib.fx,
        "model": model.describe(),
        "detections": {"file": WILOR_HAND_DETECTION, "detector": det.meta.get("detector")},
        "mano_pose": f"{WILOR_RIGHT_POSE}: WiLoR's right-hand model; a left hand's pose is mirrored",
        "mano_pose_sided": "each hand's own MANO model (left = right-model pose with y, z of each rotation negated)",
        "cam_t": f"MANO origin in the view's camera (WiLoR's crop camera moved to the frame with focal fx, "
        f"crop = {RESCALE} x box)",
        "seconds": round(dt, 1),
        "code": {"egoreach": git_commit(REPO), "wilor": git_commit(WILOR_ROOT)},
        "torch": torch.__version__,
    }
    result = HandPoses(
        frame_idx=det.frame_idx[:n],
        offsets=offsets,
        bbox=det.bbox[:n_rows],
        score=det.score[:n_rows],
        is_right=is_right,
        valid=valid,
        kpts2d=kpts2d,
        mano_pose=pose,
        mano_pose_sided=wilor_to_sided(pose, is_right, valid),
        mano_betas=betas,
        cam_t=cam_t,
        joints_local=joints,
        meta=meta,
    )
    result.save(out_path)
    print(
        f"done: {n_rows} hands of {n} frames in {dt:.0f} s ({n / max(dt, 1e-9):.1f} frames/s, {n_shards} shards) "
        f"-> {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
