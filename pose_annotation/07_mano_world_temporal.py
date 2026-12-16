#!/usr/bin/env python3
"""Step 07: the final hand poses, smoothed over time in the world frame.

In:  <episode>/calib.yaml, mano_stereo_fit.npz, hand_tracks.npz, wilor_hand_pose.npz, droidw_camera_pose.npz
Out: <episode>/hand_pose.npz: MANO parameters and 3D joints (camera and world) per frame and hand, with sources
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from egoreach import mano_world as mw  # noqa: E402
from egoreach.episode import (  # noqa: E402
    DROIDW_CAMERA_POSE,
    HAND_POSE,
    HAND_TRACKS,
    MANO_STEREO_FIT,
    WILOR_HAND_POSE,
    Episode,
)
from egoreach.files import git_commit, load_camera_poses, save_npz  # noqa: E402
from egoreach.hand_tracks import GAP_COUNT  # noqa: E402
from egoreach.mano import MANO_CONFIG, OP21_PALM  # noqa: E402
from egoreach.mano_fit import mano15_segment_visibility, op21_to_mano15_reliability  # noqa: E402
from egoreach.wilor_pose import HandPoses  # noqa: E402

FORMAT = "egoreach.hand_pose/1"
SOURCE = {"invalid": 0, "stereo_observed": 1, "mono_left_observed": 2, "in_clip_temporal": 3, "inter_clip_temporal": 4}
HANDS = ("left", "right")
MIN_MONO_KPTS = 7  # left-view keypoints inside the image for a left-view-only observation
CONVENTION_TOLERANCE_M = 2e-5  # largest allowed step-06 vs world-MANO joint difference
BRIDGE_PX_QUANTILE = 0.995  # quantile of step 06's left-view reprojection error a bridge must stay within
MANO_CHUNK = 512  # frames per MANO forward pass


def to_world(R_c2w, t_c2w, camera_position):
    """Points (T, 3) in the left camera -> world."""
    return np.einsum("tij,tj->ti", R_c2w, camera_position) + t_c2w


def to_camera(R_c2w, t_c2w, world_position):
    """World points (T, 3) -> left camera."""
    return np.einsum("tji,tj->ti", R_c2w, world_position - t_c2w)


def mano_forward(mano, global_orient, articulation, betas, mirror, device):
    """MANO in the hand frame -> (vertices (N, 778, 3), joints (N, 21, 3)) numpy, m."""
    import torch

    from egoreach.mano import mano_local

    def tensor(value):
        return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device=device)

    mirrored = torch.full((len(global_orient),), float(mirror), device=device)
    with torch.no_grad():
        joints, vertices = mano_local(
            mano, tensor(betas), tensor(global_orient), tensor(articulation), mirrored, want_verts=True
        )
    return vertices.cpu().numpy(), joints.cpu().numpy()


def mano_world_joints(mano, side, beta, wrist_world, wrist_rotvec, articulation, device):
    """Wrist position (n, 3) m, wrist rotvec (n, 3), articulation (n, 15, 3) -> world joints (n, 21, 3)."""
    n = len(wrist_world)
    wrist_world = np.nan_to_num(np.asarray(wrist_world, np.float64))
    wrist_rotvec = np.nan_to_num(np.asarray(wrist_rotvec, np.float64))
    articulation = np.nan_to_num(np.asarray(articulation, np.float64))
    joints = np.zeros((n, 21, 3), np.float64)
    for start in range(0, n, MANO_CHUNK):
        sl = slice(start, min(start + MANO_CHUNK, n))
        _, local = mano_forward(
            mano,
            np.zeros((sl.stop - sl.start, 3), np.float32),
            articulation[sl].reshape(-1, 45).astype(np.float32),
            beta,
            -1.0 if side == 0 else 1.0,
            device,
        )
        local = local - local[:, :1]
        joints[sl] = (
            np.einsum("tij,tkj->tki", Rotation.from_rotvec(wrist_rotvec[sl]).as_matrix(), local)
            + wrist_world[sl, None]
        )
    return joints


def project_left(joints_world, R_c2w, t_c2w, K):
    """World joints (T, 21, 3) -> left-image pixels (T, 21, 2); NaN behind the camera."""
    camera = np.einsum("tji,tkj->tki", R_c2w, joints_world - t_c2w[:, None])
    z = np.where(camera[..., 2] > 1e-6, camera[..., 2], np.nan)
    return np.stack([K[0, 0] * camera[..., 0] / z + K[0, 2], K[1, 1] * camera[..., 1] / z + K[1, 2]], -1)


def reprojection_stats(projected, observed, mask):
    """{count, median_px, p95_px} of the masked reprojection distances."""
    distance = np.linalg.norm(projected - observed, axis=-1)
    values = distance[mask & np.isfinite(distance)]
    if not len(values):
        return {"count": 0, "median_px": None, "p95_px": None}
    return {
        "count": int(len(values)),
        "median_px": round(float(np.median(values)), 4),
        "p95_px": round(float(np.percentile(values, 95)), 4),
    }


def jitter_summary(position, valid):
    """{median_mm, p95_mm, max_mm} of the position 4th difference within valid runs."""
    values = []
    for a, b in mw.runs(valid):
        if b - a >= 5:
            d4 = position[a + 4 : b] - 4 * position[a + 3 : b - 1] + 6 * position[a + 2 : b - 2]
            d4 -= 4 * position[a + 1 : b - 3]
            d4 += position[a : b - 4]
            values.extend(np.linalg.norm(d4, axis=1) * 1000.0)
    if not values:
        return {"median_mm": None, "p95_mm": None, "max_mm": None}
    values = np.asarray(values)
    return {
        "median_mm": round(float(np.median(values)), 5),
        "p95_mm": round(float(np.percentile(values, 95)), 5),
        "max_mm": round(float(np.max(values)), 5),
    }


def clip_spans(clip_id):
    """[(clip_id, start, end)] of each clip."""
    spans = []
    for cid in sorted(int(x) for x in np.unique(clip_id) if x >= 0):
        idx = np.flatnonzero(clip_id == cid)
        spans.append((cid, int(idx[0]), int(idx[-1] + 1)))
    return spans


def selected_left_view(poses: HandPoses, assignment, image_wh):
    """Step 05's WiLoR observations per (frame, view, hand).

    Out: {selected (T, 2, 2), kpts (T, 2, 2, 21, 2) px, kpts_valid, n_kpts, confidence, pose_left (T, 2, 48)}.
    """
    T = len(assignment)
    r, present = poses.assigned_rows(assignment)
    selected = poses.gather_rows(poses.valid, r, present)
    kpts = poses.gather_rows(poses.kpts2d, r, selected).astype(np.float32)
    confidence = poses.gather_rows(poses.score, r, selected).astype(np.float32)
    pose = poses.gather_rows(poses.mano_pose_sided, r[:, 0], selected[:, 0], fill=np.nan).astype(np.float32)
    W, H = image_wh
    finite = np.isfinite(kpts).all(-1)
    in_image = finite & (kpts[..., 0] >= 0) & (kpts[..., 0] < W) & (kpts[..., 1] >= 0) & (kpts[..., 1] < H)
    in_image &= selected[..., None]
    assert kpts.shape == (T, 2, 2, 21, 2)
    return {
        "selected": selected,
        "kpts": kpts,
        "kpts_valid": in_image,
        "n_kpts": in_image.sum(-1),
        "pose_left": pose,
        "confidence": confidence,
    }


def apply_mono_initialisation(
    position, wrist_rotvec, articulation, mono, selected_pose, kpts, kpts_valid, R_c2w, t_c2w, K
):
    """Mono frames: WiLoR's rotations, wrist on its left-view ray -> (position, wrist_rotvec, articulation)."""
    out_p, out_r, out_a = position.copy(), wrist_rotvec.copy(), articulation.copy()
    use = np.asarray(mono, bool) & np.isfinite(selected_pose).all(1)
    if use.any():
        world_R = np.einsum("tij,tjk->tik", R_c2w[use], Rotation.from_rotvec(selected_pose[use, :3]).as_matrix())
        out_r[use] = Rotation.from_matrix(world_R).as_rotvec()
        out_a[use] = selected_pose[use, 3:].reshape(-1, 15, 3)
    wrist_ok = mono & kpts_valid[:, 0]
    camera = to_camera(R_c2w, t_c2w, out_p)
    ok = np.asarray(wrist_ok, bool) & np.isfinite(camera).all(1) & (camera[:, 2] > 1e-4)
    z = camera[ok, 2]
    camera[ok, 0] = (kpts[ok, 0, 0] - K[0, 2]) / K[0, 0] * z
    camera[ok, 1] = (kpts[ok, 0, 1] - K[1, 2]) / K[1, 1] * z
    out_p[ok] = to_world(R_c2w[ok], t_c2w[ok], camera[ok])
    return out_p, out_r, out_a


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 07: the final hand poses, smoothed over time in the world frame.")
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--out", type=Path, default=None, help=f"output (default: <episode>/{HAND_POSE})")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from egoreach.mano import ManoLayers

    ep = Episode(args.episode)
    calib = ep.calib
    t_start = time.time()
    with np.load(ep.path(MANO_STEREO_FIT), allow_pickle=False) as z:
        pg = {k: z[k] for k in z.files}
    with np.load(ep.path(HAND_TRACKS), allow_pickle=False) as z:
        tracks = {k: z[k] for k in z.files}
    poses = HandPoses.load(ep.path(WILOR_HAND_POSE))
    frames = pg["frame_idx"]
    if not (np.array_equal(frames, tracks["frame_idx"]) and np.array_equal(frames, poses.frame_idx)):
        raise SystemExit("steps 04-06 cover different frames: rerun them")
    T, S = len(frames), 2
    K = np.asarray(pg["K"], np.float64)
    baseline = float(pg["baseline_m"])
    image_wh = (calib.width, calib.height)
    R_c2w, t_c2w, gravity_aligned = load_camera_poses(ep.path(DROIDW_CAMERA_POSE), frames)
    clip_id, gap_reason = tracks["clip_id"].astype(np.int32), tracks["gap_reason"].astype(np.int8)
    fps = float(json.loads(str(tracks["meta"]))["fps"])
    cfg = mw.WorldTemporalGraphConfig(frequency_hz=fps)
    max_interclip_unobserved = GAP_COUNT - 1
    selected = selected_left_view(poses, tracks["assignment"], image_wh)
    mano = ManoLayers(args.device)

    betas = np.asarray(pg["mano_betas"], np.float32)
    posegraph_valid = np.zeros((T, S), bool)
    stereo = np.zeros((T, S), bool)
    p_source = np.full((T, S, 3), np.nan)
    r_source = np.full((T, S, 3), np.nan)
    art_source = np.full((T, S, 15, 3), np.nan)
    joint_rel06 = np.asarray(pg["joint_reliability"], np.float64)
    joint_rel_pre06 = np.asarray(pg["joint_reliability_pre_occlusion"], np.float64)
    wrist_rel06 = np.asarray(pg["wrist_rotation_reliability"], np.float64)
    position_rel06 = np.asarray(pg["position_reliability"], np.float64)
    object_vis06 = np.asarray(pg["object_visibility"], np.float64)
    object_vis_smoothed06 = np.asarray(pg["object_visibility_smoothed"], np.float64)
    rotation_vis06 = np.empty((T, S, 15), np.float64)
    rotation_observed06 = np.empty((T, S, 15), bool)
    for side in range(S):
        rotation_vis06[:, side], rotation_observed06[:, side] = mano15_segment_visibility(
            object_vis_smoothed06[:, side],
            threshold=mw.CHAIN_VISIBILITY_THRESHOLD,
            min_occluded_run_frames=mw.CHAIN_MIN_OCCLUDED_RUN,
            min_internal_visible_run_frames=mw.CHAIN_MIN_INTERNAL_VISIBLE_RUN,
        )
    finger_rel06 = np.stack([op21_to_mano15_reliability(joint_rel_pre06[:, s]) for s in range(S)], 1) * rotation_vis06
    mono_joint_rel = (
        selected["kpts_valid"][:, 0].astype(np.float64) * selected["confidence"][:, 0, :, None] * mw.MONO_VIEW_WEIGHT
    ) * object_vis06
    mono_finger_rel = (
        np.stack([op21_to_mano15_reliability(mono_joint_rel[:, s]) for s in range(S)], 1) * rotation_vis06
    )
    mono_wrist_rel = mono_joint_rel[..., np.asarray(OP21_PALM)].mean(-1)

    def segment_reliability(sl, side, mono):
        """(position, wrist, finger) reliability of frames sl; mono frames use the left view's."""
        stereo_here = stereo[sl, side]
        position = np.where(stereo_here, position_rel06[sl, side], 0.0)
        wrist = np.where(stereo_here, wrist_rel06[sl, side], 0.0)
        finger = np.where(stereo_here[:, None], finger_rel06[sl, side], 0.0)
        wrist[mono] = mono_wrist_rel[sl, side][mono]
        finger[mono] = mono_finger_rel[sl, side][mono]
        return position, wrist, finger

    def segment_rotation_observed(sl, side, mono):
        """(n, 15) finger rotations observed in frames sl."""
        observed = stereo[sl, side, None] & rotation_observed06[sl, side]
        observed[mono] = rotation_observed06[sl, side][mono] & (mono_finger_rel[sl, side][mono] > 0)
        return observed

    convention_error = []
    for side in range(S):
        rotation = np.asarray(pg["mano_pose"][:, side], np.float64)  # sided
        wrist_cam = np.asarray(pg["wrist"][:, side], np.float64)
        kp3d = np.asarray(pg["joints3d"][:, side], np.float64)
        finite = np.isfinite(rotation).all((1, 2)) & np.isfinite(wrist_cam).all(1) & np.isfinite(kp3d).all((1, 2))
        posegraph_valid[:, side] = finite
        stereo[:, side] = finite & (clip_id[:, side] >= 0) & (gap_reason[:, side] == 0)
        if not finite.any():
            convention_error.append(0.0)
            continue
        p_source[finite, side] = to_world(R_c2w[finite], t_c2w[finite], wrist_cam[finite])
        world_R = np.einsum("tij,tjk->tik", R_c2w[finite], Rotation.from_rotvec(rotation[finite, 0]).as_matrix())
        r_source[finite, side] = Rotation.from_matrix(world_R).as_rotvec()
        art_source[finite, side] = rotation[finite, 1:]
        world_joints = mano_world_joints(
            mano,
            side,
            betas[side],
            p_source[finite, side],
            r_source[finite, side],
            art_source[finite, side],
            args.device,
        )
        camera_joints = np.einsum("tji,tkj->tki", R_c2w[finite], world_joints - t_c2w[finite, None])
        convention_error.append(float(np.max(np.abs(camera_joints - kp3d[finite]))))
    if max(convention_error) > CONVENTION_TOLERANCE_M:
        raise RuntimeError(
            f"step-06 states and the world MANO state disagree by {max(convention_error) * 1000:.4f} mm"
        )

    p_final, r_final, art_final = (
        np.full_like(p_source, np.nan),
        np.full_like(r_source, np.nan),
        np.full_like(art_source, np.nan),
    )
    final_valid = np.zeros((T, S), bool)
    mono_observed = np.zeros((T, S), bool)
    jitter_flag = np.zeros((T, S), bool)
    state_source = np.zeros((T, S), np.uint8)
    bridge_id = np.full((T, S), -1, np.int32)
    finger_rotation_observed = np.zeros((T, S, 15), bool)
    hand_reports = {}
    for side, hand_name in enumerate(HANDS):
        spans = clip_spans(clip_id[:, side])
        side_stats = {"clips": [], "bridges": []}
        sigma_px = float(np.nanmedian(np.asarray(pg["sigma_px_per_joint"][side], np.float64)))
        mono_available = selected["selected"][:, 0, side] & (selected["n_kpts"][:, 0, side] >= MIN_MONO_KPTS)

        def segment_inputs(sl, p0, r0, a0, stereo_anchor, mono, position_rel, wrist_rel, finger_rel, side=side):
            """A segment dict for mw.optimize_world_segments."""
            return {
                "position_init": p0,
                "wrist_rotvec_init": r0,
                "articulation_init": a0,
                "stereo_anchor": stereo_anchor,
                "mono_anchor": mono,
                "position_reliability": position_rel,
                "wrist_reliability": wrist_rel,
                "finger_reliability": finger_rel,
                "mono_kpts": selected["kpts"][sl, 0, side],
                "mono_kpts_valid": selected["kpts_valid"][sl, 0, side],
                "mono_confidence": selected["confidence"][sl, 0, side],
                "R_c2w": R_c2w[sl],
                "t_c2w": t_c2w[sl],
            }

        def solve(segments, side=side, sigma_px=sigma_px):
            return mw.optimize_world_segments(
                segments,
                mano=mano,
                side=side,
                beta=betas[side],
                K=K,
                sigma_px=sigma_px,
                config=cfg,
                device=args.device,
            )

        def init_mono(p0, r0, a0, mono, sl, side=side):
            return apply_mono_initialisation(
                p0,
                r0,
                a0,
                mono,
                selected["pose_left"][sl, side],
                selected["kpts"][sl, 0, side],
                selected["kpts_valid"][sl, 0, side],
                R_c2w[sl],
                t_c2w[sl],
                K,
            )

        # Pass 1: every frame of every clip is a node; all clips of a hand in one batched solve.
        pending = []
        for cid, start, end in spans:
            sl = slice(start, end)
            known = stereo[sl, side]
            if known.sum() < 2:
                side_stats["clips"].append({"clip_id": cid, "status": "rejected_lt2_stereo"})
                continue
            p0, r0, a0 = mw.initialise_segment(p_source[sl, side], r_source[sl, side], art_source[sl, side], known)
            mono = (~known) & mono_available[sl]
            p0, r0, a0 = init_mono(p0, r0, a0, mono, sl)
            p0, r0, a0 = mw.initialise_segment(p0, r0, a0, known | mono)
            position_rel, wrist_rel, finger_rel = segment_reliability(sl, side, mono)
            pending.append(
                (
                    len(side_stats["clips"]),
                    cid,
                    start,
                    end,
                    known,
                    mono,
                    segment_rotation_observed(sl, side, mono),
                    segment_inputs(sl, p0, r0, a0, known, mono, position_rel, wrist_rel, finger_rel),
                )
            )
            side_stats["clips"].append(None)
        for (entry, cid, start, end, known, mono, rotation_observed, _), result in zip(
            pending, solve([item[-1] for item in pending]), strict=True
        ):
            po, ro, ao, jf, stats = result
            sl = slice(start, end)
            p_final[sl, side], r_final[sl, side], art_final[sl, side] = po, ro, ao
            final_valid[sl, side] = True
            mono_observed[sl, side] = mono
            finger_rotation_observed[sl, side] = rotation_observed
            jitter_flag[sl, side] = jf
            state_source[sl, side] = np.where(
                known,
                SOURCE["stereo_observed"],
                np.where(mono, SOURCE["mono_left_observed"], SOURCE["in_clip_temporal"]),
            )
            side_stats["clips"][entry] = {
                "clip_id": cid,
                "start": start,
                "end": end,
                "frames": end - start,
                "stereo_observed": int(known.sum()),
                "mono_observed": int(mono.sum()),
                "in_clip_infilled": int((~known & ~mono).sum()),
                "jitter_flagged": int(jf.sum()),
                "optimizer": stats,
            }

        # Pass 2: bridges between clips, accepted only if they reproject like step 06 does on this episode.
        source_proj = np.asarray(pg["kpts2d_left"][:, side], np.float64)
        base_mask = stereo[:, side, None] & selected["kpts_valid"][:, 0, side]
        base_error = np.linalg.norm(source_proj - selected["kpts"][:, 0, side], axis=-1)[base_mask]
        bridge_px_limit = float(np.quantile(base_error, BRIDGE_PX_QUANTILE)) if len(base_error) else float("inf")
        attempted = []

        def solve_level(level, side=side, bridge_px_limit=bridge_px_limit, attempted=attempted):
            """Solve one level of overlapping bridges; keep those that reproject within the limit."""
            wave = [item for item in attempted if item["level"] == level]
            for item in wave:
                sl, mono = item["sl"], item["mono"]
                known_state = final_valid[sl, side]
                p0, r0, a0 = mw.initialise_segment(
                    p_final[sl, side], r_final[sl, side], art_final[sl, side], known_state
                )
                p0, r0, a0 = init_mono(p0, r0, a0, mono, sl)
                p0, r0, a0 = mw.initialise_segment(p0, r0, a0, known_state | mono)
                position_rel, wrist_rel, finger_rel = segment_reliability(sl, side, mono)
                item["rotation_observed"] = known_state[:, None] | segment_rotation_observed(sl, side, mono)
                item["segment"] = segment_inputs(
                    sl, p0, r0, a0, stereo[sl, side], mono, position_rel, wrist_rel, finger_rel
                )
            for item, result in zip(wave, solve([w["segment"] for w in wave]), strict=True):
                po, ro, ao, jf, stats = result
                sl, mono, entry = item["sl"], item["mono"], item["entry"]
                projected = project_left(
                    mano_world_joints(mano, side, betas[side], po, ro, ao, args.device), R_c2w[sl], t_c2w[sl], K
                )
                reproj = reprojection_stats(
                    projected, selected["kpts"][sl, 0, side], mono[:, None] & selected["kpts_valid"][sl, 0, side]
                )
                accepted = reproj["count"] > 0 and reproj["median_px"] <= bridge_px_limit
                entry.update(
                    status="accepted" if accepted else "rejected_reprojection",
                    acceptance_limit_px=round(bridge_px_limit, 4),
                    reprojection=reproj,
                    jitter_flagged=int(jf.sum()),
                    optimizer=stats,
                )
                item.pop("segment")
                if not accepted:
                    continue
                gap, mono_gap = item["gap"], item["mono_gap"]
                p_final[sl, side], r_final[sl, side], art_final[sl, side] = po, ro, ao
                final_valid[gap, side] = True
                mono_observed[gap, side] = mono_gap
                finger_rotation_observed[gap, side] = item["rotation_observed"][item["gap_local"]]
                jitter_flag[sl, side] |= jf
                state_source[gap, side] = np.where(
                    mono_gap, SOURCE["mono_left_observed"], SOURCE["inter_clip_temporal"]
                )
                bridge_id[gap, side] = item["candidate_id"]

        for candidate_id, (previous, following) in enumerate(zip(spans[:-1], spans[1:])):
            _, prev_start, gap_start = previous
            _, gap_end, next_end = following
            gap = slice(gap_start, gap_end)
            mono_gap = mono_available[gap]
            longest = max((b - a for a, b in mw.runs(~mono_gap)), default=0)
            entry = {
                "bridge_id": candidate_id,
                "start": gap_start,
                "end": gap_end,
                "frames": gap_end - gap_start,
                "mono_observed": int(mono_gap.sum()),
                "longest_without_left_2d": int(longest),
            }
            side_stats["bridges"].append(entry)
            if not len(mono_gap) or not mono_gap.any():
                entry.update(status="rejected_no_left_2d")
                continue
            if longest > max_interclip_unobserved:
                entry.update(status="rejected_long_unobserved_run")
                continue
            start, end = max(prev_start, gap_start - mw.BRIDGE_CONTEXT), min(next_end, gap_end + mw.BRIDGE_CONTEXT)
            sl = slice(start, end)
            gls, gle = gap_start - start, gap_end - start
            left_anchors, right_anchors = mw.bracketing_anchor_counts(final_valid[sl, side], gls, gle)
            if left_anchors == 0 or right_anchors == 0:
                entry.update(status="rejected_unbracketed_context")
                continue
            mono = np.zeros(end - start, bool)
            mono[gls:gle] = mono_gap
            level = attempted[-1]["level"] + 1 if attempted and start < attempted[-1]["sl"].stop else 0
            attempted.append(
                {
                    "entry": entry,
                    "candidate_id": candidate_id,
                    "sl": sl,
                    "gap": gap,
                    "gap_local": slice(gls, gle),
                    "mono": mono,
                    "mono_gap": mono_gap,
                    "level": level,
                }
            )
        for level in range(max((item["level"] for item in attempted), default=-1) + 1):
            solve_level(level)
        segment_id = np.full(T, -1, np.int32)
        for k, (start, end) in enumerate(mw.runs(final_valid[:, side])):
            segment_id[start:end] = k
        side_stats["segment_id"] = segment_id
        hand_reports[hand_name] = side_stats

    # One representation: a zero global orientation in mano_pose, the whole wrist orientation in mano_cam_R.
    pose = np.zeros((T, S, 48), np.float32)
    mano_trans = np.zeros((T, S, 3), np.float32)
    mano_cam_R = np.zeros((T, S, 3, 3), np.float32)
    joints_world = np.zeros((T, S, 21, 3), np.float32)
    joints_cam = np.zeros_like(joints_world)
    segment_id = np.full((T, S), -1, np.int32)
    for side, hand_name in enumerate(HANDS):
        segment_id[:, side] = hand_reports[hand_name].pop("segment_id")
        valid = final_valid[:, side]
        if not valid.any():
            hand_reports[hand_name].update(
                emitted=0, stereo_observed=0, mono_observed=0, temporal_only=0, jitter_flagged=0
            )
            continue
        world_j = mano_world_joints(
            mano, side, betas[side], p_final[:, side], r_final[:, side], art_final[:, side], args.device
        )
        camera_j = np.einsum("tji,tkj->tki", R_c2w, world_j - t_c2w[:, None])
        pose[:, side, 3:] = art_final[:, side].reshape(T, 45)
        Rcam = np.einsum("tji,tjk->tik", R_c2w, Rotation.from_rotvec(np.nan_to_num(r_final[:, side])).as_matrix())
        mano_cam_R[:, side] = Rcam
        root_local = np.zeros((T, 3), np.float64)
        for start in range(0, T, MANO_CHUNK):
            sl = slice(start, min(start + MANO_CHUNK, T))
            _, local = mano_forward(
                mano,
                np.zeros((sl.stop - sl.start, 3), np.float32),
                pose[sl, side, 3:],
                betas[side],
                -1.0 if side == 0 else 1.0,
                args.device,
            )
            root_local[sl] = local[:, 0]
        wrist_cam = to_camera(R_c2w, t_c2w, np.nan_to_num(p_final[:, side]))
        mano_trans[:, side] = wrist_cam - np.einsum("tij,tj->ti", Rcam, root_local)
        joints_world[valid, side] = world_j[valid]
        joints_cam[valid, side] = camera_j[valid]
        hand_reports[hand_name].update(
            emitted=int(valid.sum()),
            stereo_observed=int((valid & stereo[:, side]).sum()),
            mono_observed=int((valid & mono_observed[:, side]).sum()),
            temporal_only=int((valid & ~stereo[:, side] & ~mono_observed[:, side]).sum()),
            jitter_flagged=int((valid & jitter_flag[:, side]).sum()),
            world_wrist_d4_before=jitter_summary(np.nan_to_num(p_source[:, side]), stereo[:, side]),
            world_wrist_d4_after=jitter_summary(np.nan_to_num(p_final[:, side]), valid),
        )

    pose[~final_valid] = 0
    mano_trans[~final_valid] = 0
    mano_cam_R[~final_valid] = 0
    observed = final_valid & (stereo | mono_observed)
    tri_valid = np.asarray(pg["support_left"], bool) & np.asarray(pg["support_right"], bool)
    joint_valid = np.repeat(final_valid[:, :, None], 21, axis=2)
    joint_measured_stereo = tri_valid & stereo[:, :, None]
    joint_reliability = np.where(stereo[:, :, None], joint_rel06, 0.0)
    joint_reliability = np.where(mono_observed[:, :, None], mono_joint_rel, joint_reliability)
    finger_reliability = np.where(stereo[:, :, None], finger_rel06, 0.0)
    finger_reliability = np.where(mono_observed[:, :, None], mono_finger_rel, finger_reliability)
    wrist_reliability = np.where(stereo, wrist_rel06, 0.0)
    wrist_reliability = np.where(mono_observed, mono_wrist_rel, wrist_reliability)
    position_reliability = np.where(stereo, position_rel06, 0.0)
    result = {
        "frame_idx": frames,
        "mano_pose": pose,
        "mano_betas": betas,
        "mano_trans": mano_trans,
        "mano_cam_R": mano_cam_R,
        "mano_valid": final_valid,
        "observed": observed,
        "input_valid": stereo,
        "posegraph_valid": posegraph_valid,
        "mono_observed": mono_observed,
        "interp": final_valid & ~observed,
        "state_source": state_source,
        "jitter_flag_5frame": jitter_flag,
        "clip_id": clip_id,
        "segment_id": segment_id,
        "bridge_id": bridge_id,
        "gap_reason": gap_reason,
        "wrist_position_world": np.nan_to_num(p_final).astype(np.float32),
        "wrist_rotation_world": np.nan_to_num(r_final).astype(np.float32),
        "finger_rotation_local": np.nan_to_num(art_final).astype(np.float32),
        "joints3d": joints_cam,
        "joints_world": joints_world,
        "joint_valid": joint_valid,
        "joint_measured_stereo": joint_measured_stereo,
        "joint_model_predicted": joint_valid & ~joint_measured_stereo,
        "joint_reliability": joint_reliability.astype(np.float32),
        "finger_rotation_reliability": finger_reliability.astype(np.float32),
        "finger_rotation_observed": finger_rotation_observed,
        "joint_object_visibility": object_vis06.astype(np.float32),
        "finger_rotation_visibility": rotation_vis06.astype(np.float32),
        "wrist_rotation_reliability": wrist_reliability.astype(np.float32),
        "position_reliability": position_reliability.astype(np.float32),
        "R_c2w": R_c2w.astype(np.float32),
        "t_c2w": t_c2w.astype(np.float32),
        "K": K,
        "baseline_m": np.float32(baseline),
        "kpts2d": selected["kpts"],
        "kpts2d_valid": selected["kpts_valid"],
    }
    meta = {
        "format": FORMAT,
        "frames": T,
        "image_size": list(image_wh),
        "hands": list(HANDS),
        "frame": "rectified left camera (joints3d, mano_*), step 02's world (joints_world, *_world), metres",
        "gravity_aligned": gravity_aligned,
        "mano": MANO_CONFIG,
        "mano_pose": "axis-angle, 16 x 3, global orientation zero; the hand's orientation is mano_cam_R",
        "state_source": {str(v): k for k, v in SOURCE.items()},
        "graph_config": cfg.__dict__,
        "bridge_context_frames": mw.BRIDGE_CONTEXT,
        "max_interclip_unobserved": max_interclip_unobserved,
        "mono_view_weight": mw.MONO_VIEW_WEIGHT,
        "mano_convention_max_error_mm": [round(x * 1000, 7) for x in convention_error],
        "hands_report": hand_reports,
        "inputs": [MANO_STEREO_FIT, HAND_TRACKS, WILOR_HAND_POSE, DROIDW_CAMERA_POSE],
        "seconds": round(time.time() - t_start, 1),
        "code": {"egoreach": git_commit(REPO)},
    }
    path = args.out or ep.path(HAND_POSE)
    meta_json = json.dumps(meta, default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist())
    save_npz(path, compressed=True, meta=meta_json, **result)
    for hand_name in HANDS:
        h = hand_reports[hand_name]
        accepted = sum(item.get("status") == "accepted" for item in h["bridges"])
        print(
            f"  {hand_name}: {h['emitted']}/{T} frames = {h['stereo_observed']} two-view + {h['mono_observed']} "
            f"left-view-only + {h['temporal_only']} filled; {accepted} bridges"
        )
    print(f"done in {time.time() - t_start:.0f} s -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
