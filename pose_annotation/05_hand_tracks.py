#!/usr/bin/env python3
"""Step 05: the camera wearer's left and right hand in every frame, split into clips.

In:  <episode>/calib.yaml, timestamps.jsonl, wilor_hand_pose.npz, droidw_camera_pose.npz
Out: <episode>/hand_tracks.npz: step 04's row of each hand per frame and view, clip ids and gap reasons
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

from egoreach import hand_tracks as ht  # noqa: E402
from egoreach.episode import DROIDW_CAMERA_POSE, HAND_TRACKS, WILOR_HAND_POSE, Episode  # noqa: E402
from egoreach.files import git_commit, load_camera_poses, save_npz  # noqa: E402
from egoreach.wilor_pose import HandPoses  # noqa: E402

FORMAT = "egoreach.hand_tracks/1"
HANDS = ("left", "right")


def nominal_fps(ts_ns: np.ndarray) -> float:
    """Frame rate from the median timestamp step, rounded (30 for a single frame)."""
    return float(round(1e9 / float(np.median(np.diff(ts_ns))))) if len(ts_ns) > 1 else 30.0


def clip_stats(clips, usable) -> list[dict]:
    """Per-clip summary: span, usable frames and holes."""
    out = []
    for cid, (s, e) in enumerate(clips):
        missing = ~np.asarray(usable[s:e], bool)
        runs = int(np.sum(missing[1:] & ~missing[:-1]) + (missing[0] if len(missing) else 0))
        out.append(
            {
                "clip_id": cid,
                "start": int(s),
                "end": int(e),
                "frames": int(e - s),
                "usable": int((~missing).sum()),
                "holes": runs,
                "hole_frames": int(missing.sum()),
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 05: the camera wearer's left and right hand, and their clips.")
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--out", type=Path, default=None, help=f"output (default: <episode>/{HAND_TRACKS})")
    args = ap.parse_args()

    ep = Episode(args.episode)
    calib = ep.calib
    t0 = time.time()
    poses = HandPoses.load(ep.path(WILOR_HAND_POSE))
    frames = poses.frame_idx
    T = len(frames)
    R_c2w, t_c2w, gravity_aligned = load_camera_poses(ep.path(DROIDW_CAMERA_POSE), frames)
    fps = nominal_fps(ep.timestamps_ns[frames])
    image_wh = (calib.width, calib.height)
    cand = poses.candidates()
    print(
        f"episode {ep.root}: {T} frames, {int(cand['attempted'].sum())} hands, up to {cand['row'].shape[2]} per "
        f"frame and view, {fps:g} fps"
    )

    assign, stats, diag = ht.resolve_identity(
        cand["kpts2d"],
        cand["valid"],
        cand["is_right"],
        calib.K,
        calib.baseline_m,
        joints_local=cand["joints_local"],
        det_conf=cand["det_conf"],
        bbox=cand["bbox"],
        image_wh=image_wh,
        R_c2w=R_c2w,
        t_c2w=t_c2w,
        fps=fps,
    )
    handedness = ht.majority_handedness(assign, cand["is_right"])
    if handedness.tolist() != [0, 1]:
        print(f"  warning: the tracks' voted handedness is {handedness.tolist()}, expected [0, 1]")

    # The identified observation of each hand in each view
    t_idx, v_idx = np.arange(T)[:, None, None], np.arange(2)[None, None, :]
    present = assign >= 0
    k = np.where(present, assign, 0)
    rows = np.where(present, cand["row"][t_idx, v_idx, k], -1).astype(np.int32)  # (T, hand, view)
    boxes = np.asarray(cand["bbox"], np.float64)[t_idx, v_idx, k]
    confs = np.asarray(cand["det_conf"], np.float64)[t_idx, v_idx, k]
    kpts = np.asarray(cand["kpts2d"], np.float64)[t_idx, v_idx, k]

    clip_id = np.full((T, 2), -1, np.int32)
    gap_reason = np.zeros((T, 2), np.int8)
    usable_all = np.zeros((T, 2), bool)
    hard_all = np.zeros((T, 2), bool)
    radius_all = np.full((T, 2), np.nan, np.float32)
    seen_joints = np.zeros((T, 2, 2), np.int8)
    seen_palm = np.zeros((T, 2, 2), np.int8)
    hands_meta = {}
    for h, name in enumerate(HANDS):
        usable, reason, radius, centre, sj, sp = ht.usable_mask(
            boxes[:, h], confs[:, h], kpts[:, h], present[:, h], image_wh
        )
        hard = reason == ht.REASON["truncated"]
        clips = ht.split_clips(usable, hard_boundary=hard)
        cid = ht.clip_ids(clips, T)
        reason = ht.classify_gaps(reason, cid, centre, image_wh)
        reason[(cid < 0) & usable] = ht.REASON["short_clip"]
        clip_id[:, h], gap_reason[:, h], usable_all[:, h], hard_all[:, h] = cid, reason, usable, hard
        radius_all[:, h], seen_joints[:, h], seen_palm[:, h] = radius, sj, sp
        counts = {ht.REASON_NAME[c]: int((reason == c).sum()) for c in sorted(set(reason.tolist()))}
        lens = np.array([e - s for s, e in clips]) if clips else np.zeros(0, int)
        hands_meta[name] = {
            "identified_frames": int(present[:, h].all(1).sum()),
            "usable_frames": int(usable.sum()),
            "clips": clip_stats(clips, usable),
            "reasons": counts,
        }
        print(
            f"  {name:5s} hand: identified in both views {present[:, h].all(1).sum()}/{T}, usable {usable.sum()}, "
            f"{len(clips)} clips covering {int(lens.sum())} frames (median {int(np.median(lens)) if len(lens) else 0})"
            f"; {counts}"
        )

    meta = {
        "format": FORMAT,
        "frames": T,
        "fps": fps,
        "image_size": list(image_wh),
        "camera_pose": {"file": DROIDW_CAMERA_POSE, "gravity_aligned": gravity_aligned},
        "assignment": "row of wilor_hand_pose.npz per (frame, hand, view); hand 0 = left, 1 = right; -1 = none",
        "handedness_vote": handedness.tolist(),
        "decision_code": "0 nothing assigned, 1 assigned, 2 dropped: a competing tracklet had nearly the same "
        "evidence, 3 dropped: the two hands' picks conflict (one physical hand, or left and right "
        "swapped)",
        "association_margin": "next-best minus chosen wearer-prior cost in that frame; not a probability",
        "gap_reason": {str(v): k for k, v in ht.REASON.items()},
        "identity": {
            **stats,
            "settings": {
                k: getattr(ht, k)
                for k in (
                    "MAX_SPEED",
                    "MAX_PREDICT_GAP",
                    "DY_MED_MAX",
                    "MIN_POS_FRAC",
                    "MIN_DISP",
                    "LAM_POSE_SHAPE",
                    "LAM_DET_CONF",
                    "WORKSPACE_DEPTH",
                    "WORKSPACE_RADIUS",
                    "LATERAL_MARGIN",
                    "LAM_WORKSPACE",
                    "LAM_LATERAL",
                    "LAM_ARM",
                    "ARM_VETO_DEG",
                    "TRACKLET_MAX_COST",
                    "FRAME_REWARD",
                    "JUMP_PENALTY",
                    "AMBIGUITY_COST",
                    "SAME_HAND_M",
                    "REACQUIRE_FRAMES",
                    "DIR_JUMP_DEG",
                    "LR_MARGIN",
                    "ENTRY_CORNER_MARGIN",
                    "DUPLICATE_IOU",
                    "MIN_VISIBLE_PALM_JOINTS",
                )
            },
        },
        "clips": {
            "settings": {
                k: getattr(ht, k) for k in ("GAP_COUNT", "MIN_CLIP", "CONF_MIN", "MIN_SEEN_JOINTS", "OOV_MARGIN_PX")
            },
            "hands": hands_meta,
        },
        "seconds": round(time.time() - t0, 1),
        "code": {"egoreach": git_commit(REPO)},
    }
    out = args.out or ep.path(HAND_TRACKS)
    save_npz(
        out,
        compressed=True,
        frame_idx=frames,
        assignment=rows,
        handedness=handedness,
        decision_code=diag["decision_code"],
        association_margin=diag["association_margin"],
        clip_id=clip_id,
        gap_reason=gap_reason,
        usable=usable_all,
        hard_boundary=hard_all,
        seen_joints=seen_joints,
        seen_palm=seen_palm,
        box_radius=radius_all,
        meta=json.dumps(meta, default=float),
    )
    print(f"done in {time.time() - t0:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
