#!/usr/bin/env python3
"""Step 01: stereo disparity of every frame, with Fast-FoundationStereo.

In:  <episode>/stereo_left.mp4, stereo_right.mp4, calib.yaml, timestamps.jsonl
Out: <episode>/ffs_stereo_depth.mkv: uint16 disparity x 8 per frame (0 = invalid), metadata in its EGOREACH tag
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from egoreach.disparity_video import INVALID, DisparityVideoWriter  # noqa: E402
from egoreach.episode import FFS_STEREO_DEPTH, Episode  # noqa: E402
from egoreach.ffs import DEFAULT_WEIGHTS, FFS_ROOT, FastFoundationStereo  # noqa: E402
from egoreach.files import git_commit  # noqa: E402
from egoreach.video import iter_stereo_frames, prefetch  # noqa: E402

#: stored uint16 = round(disparity * DISPARITY_SCALE): 1/8 px resolution, up to 8191 px.
DISPARITY_SCALE = 8


def quantize(disp, scale: int = DISPARITY_SCALE) -> np.ndarray:
    """Disparity tensor px -> uint16 round(disparity * scale), 0 where invalid."""
    import torch

    fixed = torch.round(disp * scale)  # round, never truncate: truncation biases the depth far
    bad = ~torch.isfinite(fixed) | (fixed <= 0)
    fixed = torch.where(bad, torch.zeros_like(fixed), fixed.clamp(max=np.iinfo(np.uint16).max))
    return fixed.to(torch.int32).cpu().numpy().astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 01: stereo disparity of every frame, with Fast-FoundationStereo.")
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--out", type=Path, default=None, help=f"output video (default: <episode>/{FFS_STEREO_DEPTH})")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Fast-FoundationStereo checkpoint")
    ap.add_argument("--input-long", type=int, default=640, help="long side of the model input, px (default 640)")
    ap.add_argument("--valid-iters", type=int, default=8, help="refinement iterations (default 8, as trained)")
    ap.add_argument(
        "--max-disp",
        type=int,
        default=224,
        help="disparity ceiling in MODEL px, multiple of 32 (default 224: 672 full-res px at 640)",
    )
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames (for a quick test)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ep = Episode(args.episode)
    calib = ep.calib
    ep.check_videos()
    n = ep.num_frames if args.limit is None else min(args.limit, ep.num_frames)
    out = args.out or ep.path(FFS_STEREO_DEPTH)

    model = FastFoundationStereo(
        args.weights,
        input_long=args.input_long,
        valid_iters=args.valid_iters,
        max_disp=args.max_disp,
        device=args.device,
    )
    gw, gh = model.grid_size(calib.width, calib.height)
    near_m = calib.fx * calib.baseline_m / (args.max_disp * calib.width / gw)
    print(
        f"episode {ep.root}: {ep.num_frames} frames {calib.width}x{calib.height}, fx {calib.fx:.2f}, "
        f"baseline {calib.baseline_m:.4f} m"
    )
    print(
        f"model grid {gw}x{gh}, valid_iters {args.valid_iters}, max_disp {args.max_disp} model px "
        f"(nearest resolvable surface {near_m * 100:.1f} cm); writing {n} frames to {out}"
    )

    meta = {
        "quantity": "disparity",
        "unit": "px at image_size (full resolution of the rectified pair)",
        "disparity_scale": DISPARITY_SCALE,
        "invalid": INVALID,
        "image_size": [calib.width, calib.height],
        "grid_size": [gw, gh],
        "fx": calib.fx,
        "baseline_m": calib.baseline_m,
        "depth_m": "fx * baseline_m / (stored / disparity_scale)",
        "frames": n,
        "episode_frames": ep.num_frames,
        "model": model.describe(),
        "code": {"egoreach": git_commit(REPO), "fast_foundationstereo": git_commit(FFS_ROOT)},
    }

    t0 = time.time()
    t_last = t0
    valid = []
    with DisparityVideoWriter(out, (gw, gh), meta) as writer:
        for i, left, right in prefetch(iter_stereo_frames(ep.left_video, ep.right_video, limit=n)):
            stored = quantize(model.disparity(left, right))
            writer.write(stored)
            valid.append(float(np.mean(stored != INVALID)))
            if (i + 1) % 300 == 0 or i + 1 == n:
                now = time.time()
                print(
                    f"  {i + 1}/{n} frames, {300 / (now - t_last) if (i + 1) % 300 == 0 else (i + 1) / (now - t0):.1f} "
                    f"fps, valid {np.mean(valid[-300:]) * 100:.1f} %",
                    flush=True,
                )
                t_last = now
        if writer.count != n:
            raise RuntimeError(f"decoded {writer.count} frame pairs, expected {n}")
    dt = time.time() - t0
    print(
        f"done: {n} frames in {dt:.0f} s ({n / dt:.1f} fps), mean valid {np.mean(valid) * 100:.2f} %, "
        f"{out.stat().st_size / 2**20:.0f} MiB -> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
