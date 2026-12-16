#!/usr/bin/env python3
"""Step 02: metric camera poses of every frame, with DROID-W and step 01's depth.

In:  <episode>/stereo_left.mp4, stereo_right.mp4, calib.yaml, timestamps.jsonl, ffs_stereo_depth.mkv,
     imu.jsonl (optional, for gravity)
Out: <episode>/droidw_camera_pose.npz: R_c2w (T, 3, 3), t_c2w (T, 3) m, rectified left camera to world
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from egoreach import droidw, gravity  # noqa: E402
from egoreach.disparity_video import read_meta  # noqa: E402
from egoreach.episode import DROIDW_CAMERA_POSE, FFS_STEREO_DEPTH, Episode  # noqa: E402
from egoreach.files import git_commit, save_npz, sha256  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 02: metric camera poses of every frame, with DROID-W.")
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--out", type=Path, default=None, help=f"output (default: <episode>/{DROIDW_CAMERA_POSE})")
    ap.add_argument(
        "--depth", type=Path, default=None, help=f"disparity video (default: <episode>/{FFS_STEREO_DEPTH})"
    )
    ap.add_argument("--weights", type=Path, default=droidw.DEFAULT_WEIGHTS, help="DROID checkpoint")
    ap.add_argument("--proc-long", type=int, default=640, help="long side DROID-W tracks at, px (default 640)")
    ap.add_argument(
        "--force-keyframe",
        type=int,
        default=9,
        help="most frames between keyframes, -1 = motion filter only (default 9, upstream's)",
    )
    ap.add_argument("--trig", type=int, default=320, help="keyframes in the buffer that trigger a global BA")
    ap.add_argument("--keep", type=int, default=96, help="newest keyframes kept across a global BA")
    ap.add_argument("--fix", type=int, default=32, help="oldest kept keyframes held fixed in the next global BA")
    ap.add_argument("--fill-batch", type=int, default=16, help="frames the trajectory filler solves per call")
    ap.add_argument(
        "--no-ba-depth-prior",
        action="store_true",
        help="drop the depth prior in the global BAs, as stock DROID-W does (scale may drift)",
    )
    ap.add_argument("--gravity-window", type=float, default=30.0, help="seconds of IMU used for gravity (default 30)")
    ap.add_argument("--no-gravity", action="store_true", help="keep the first frame's camera frame as the world")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames (for a quick test)")
    ap.add_argument("--work", type=Path, default=None, help="scratch directory for DROID-W (default: a temp dir)")
    args = ap.parse_args()

    import tempfile

    import torch

    ep = Episode(args.episode)
    calib = ep.calib
    ep.check_videos()
    n = ep.num_frames if args.limit is None else min(args.limit, ep.num_frames)
    out = args.out or ep.path(DROIDW_CAMERA_POSE)
    depth_path = args.depth or ep.path(FFS_STEREO_DEPTH)
    if not depth_path.is_file():
        print(f"error: {depth_path} not found; run pose_annotation/01_ffs_stereo_depth.py first", file=sys.stderr)
        return 1
    dmeta = read_meta(depth_path)
    if list(dmeta["image_size"]) != [calib.width, calib.height] or dmeta["frames"] < n:
        print(
            f"error: {depth_path.name} is for {dmeta['image_size']} x {dmeta['frames']} frames, the episode is "
            f"{calib.width}x{calib.height} x {n}",
            file=sys.stderr,
        )
        return 1
    if not args.weights.is_file():
        print(
            f"error: DROID checkpoint not found: {args.weights}\n  download it as modules/DROID-W/README.md "
            "describes (pretrained/droid.pth)",
            file=sys.stderr,
        )
        return 1

    w, h = droidw.proc_size(calib.width, calib.height, args.proc_long)
    sx, sy = w / calib.width, h / calib.height
    K = calib.K
    fx, fy, cx, cy = float(K[0, 0]) * sx, float(K[1, 1]) * sy, float(K[0, 2]) * sx, float(K[1, 2]) * sy
    work = args.work or Path(tempfile.mkdtemp(prefix="egoreach_droidw_"))
    cfg = droidw.make_config(
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        weights=args.weights,
        buffer=args.trig + args.fill_batch + 1,
        out_dir=work,
        force_keyframe=args.force_keyframe,
    )
    droidw.seed_everything(int(cfg["setup_seed"]))
    print(f"episode {ep.root}: {n} frames, tracking at {w}x{h} (fx {fx:.2f}), depth prior {depth_path.name}")
    print(
        f"stream: trig {args.trig} keep {args.keep} fix {args.fix}, keyframe at least every {args.force_keyframe} "
        f"frames, depth prior in global BA {'off' if args.no_ba_depth_prior else 'on'}"
    )

    frames = droidw.LeftFrames(ep.left_video, (w, h), n)
    prior = droidw.StereoDepthPrior(depth_path, (w, h), device=cfg["device"])
    intrinsic = torch.as_tensor([fx, fy, cx, cy]).float()
    tracker = droidw.StreamTracker(
        cfg,
        frames,
        prior,
        intrinsic,
        trig=args.trig,
        keep=args.keep,
        fix=args.fix,
        fill_batch=args.fill_batch,
        chunk_metric=not args.no_ba_depth_prior,
        log=lambda m: print(m, flush=True),
    )
    t0 = time.time()
    P = tracker.run()
    dt = time.time() - t0
    R_c2w, t_c2w = P[:, :3, :3].copy(), P[:, :3, 3].copy()
    ts_ns = ep.timestamps_ns[:n]
    print(f"tracked {n} frames in {dt:.0f} s ({n / dt:.1f} fps), {len(tracker.keyframes)} keyframes")

    R_align, gstats = np.eye(3), {"error": "disabled (--no-gravity)"}
    imu = None if args.no_gravity else ep.imu
    if not args.no_gravity:
        if imu is None or calib.T_left_imu is None:
            gstats = {"error": "no imu.jsonl" if imu is None else "calib.yaml has no T_left_imu"}
        else:
            Ra, gstats = gravity.estimate(
                R_c2w,
                ts_ns / 1e9,
                imu["ts_ns"] / 1e9,
                imu["accel"],
                calib.T_left_imu[:3, :3],
                calib.timeshift_cam_imu_s,
                args.gravity_window,
            )
            if Ra is not None:
                R_align = Ra
                R_c2w, t_c2w = gravity.apply(R_c2w, t_c2w, R_align)
    aligned = "error" not in gstats
    print(
        f"gravity: tilt {gstats['tilt_deg']:.2f} deg removed, |g| {gstats['g_norm']:.2f} m/s^2, spread p50 "
        f"{gstats['spread_p50_deg']:.1f} deg"
        if aligned
        else f"gravity: not aligned ({gstats['error']})"
    )

    meta = {
        "format": "egoreach.camera_pose/1",
        "frame": "rectified left camera, camera-to-world; world = "
        + ("gravity-aligned, +Z up" if aligned else "first frame's camera frame"),
        "units": "m",
        "frames": n,
        "episode_frames": ep.num_frames,
        "method": {
            "name": "DROID-W",
            "driver": "egoreach stream",
            "checkpoint_sha256": sha256(args.weights),
            "size": [w, h],
            "intrinsics": [fx, fy, cx, cy],
            "force_keyframe": args.force_keyframe,
            "trig": args.trig,
            "keep": args.keep,
            "fix": args.fix,
            "fill_batch": args.fill_batch,
            "ba_depth_prior": not args.no_ba_depth_prior,
            "gamma_depth": cfg["tracking"]["uncertainty_params"]["gamma_depth"],
            "depth_prior": {"file": depth_path.name, "model": dmeta.get("model"), "grid_size": dmeta["grid_size"]},
        },
        "gravity": {"window_s": args.gravity_window, **gstats},
        "chunks": tracker.chunks,
        "seconds": round(dt, 1),
        "code": {"egoreach": git_commit(REPO), "droid_w": git_commit(droidw.DROIDW_ROOT)},
    }
    save_npz(
        out,
        R_c2w=R_c2w,
        t_c2w=t_c2w,
        frame_idx=np.arange(n, dtype=np.int64),
        ts_ns=ts_ns,
        keyframe_idx=np.asarray(tracker.keyframes, np.int64),
        R_align=R_align,
        gravity_aligned=aligned,
        meta=json.dumps(meta),
    )
    ext = t_c2w.max(0) - t_c2w.min(0)
    print(f"done: {out} (extent {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} m)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
