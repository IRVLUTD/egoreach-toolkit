#!/usr/bin/env python3
"""Step 06: a metric MANO hand per frame, fitted to both views.

In:  <episode>/calib.yaml, wilor_hand_pose.npz, hand_tracks.npz, droidw_camera_pose.npz, ffs_stereo_depth.mkv
Out: <episode>/mano_stereo_fit.npz: MANO pose, shape and 3D joints per frame and hand, with reliabilities
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from egoreach import mano_fit as mf  # noqa: E402
from egoreach.episode import (  # noqa: E402
    DROIDW_CAMERA_POSE,
    FFS_STEREO_DEPTH,
    HAND_TRACKS,
    MANO_STEREO_FIT,
    WILOR_HAND_POSE,
    Episode,
)
from egoreach.files import git_commit, load_camera_poses, save_npz  # noqa: E402
from egoreach.hand_tracks import REASON  # noqa: E402
from egoreach.mano import MANO_CONFIG, OP21_BONE_NAMES, OP21_PALM, WILOR_RIGHT_POSE, conj_aa  # noqa: E402
from egoreach.wilor_pose import HandPoses  # noqa: E402

FORMAT = "egoreach.mano_stereo_fit/1"
HANDS = ("left", "right")
MIN_STEREO_JOINTS = 500  # two-view joint observations a hand needs to be fitted
CHECK_FRAMES = 40  # frames per hand on which the MANO models are checked against WiLoR
FK_TOLERANCE_M = 1e-6  # largest allowed analytic-MANO vs WiLoR joint difference
LAYER_TOLERANCE_M = 5e-6  # largest allowed manotorch vs WiLoR joint difference


def in_image(k, w, h):
    """Mask of pixels k (..., 2) inside a w x h image."""
    return (k[..., 0] >= 0) & (k[..., 0] < w) & (k[..., 1] >= 0) & (k[..., 1] < h)


def selected_observations(poses: HandPoses, assignment: np.ndarray) -> dict[str, np.ndarray]:
    """Step 05's WiLoR rows per (frame, view, hand).

    Out: kpts2d, mano_pose, mano_betas, joints_local (T, 2, 2, ...); valid (T, 2, 2), True only with both views.
    """
    T = len(assignment)
    r, present = poses.assigned_rows(assignment)
    out = {}
    for name in ("kpts2d", "mano_pose", "mano_betas", "joints_local"):
        out[name] = poses.gather_rows(getattr(poses, name), r, present)
    stereo = present.all(axis=1)  # (T, hand)
    out["valid"] = poses.gather_rows(poses.valid, r, present) & stereo[:, None, :]
    assert out["valid"].shape == (T, 2, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 06: a metric MANO hand per frame, fitted to both views.")
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--out", type=Path, default=None, help=f"output (default: <episode>/{MANO_STEREO_FIT})")
    ap.add_argument("--workers", type=int, default=4, help="clips solved in parallel per hand (default 4)")
    ap.add_argument("--device", default="cuda", help="for the MANO layer checks (default cuda; cpu works)")
    args = ap.parse_args()
    # One BLAS thread per clip worker: fastest, and the result does not depend on the core count
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)
    import torch

    from egoreach.mano import ManoLayers, mano_local

    ep = Episode(args.episode)
    calib = ep.calib
    t_start = time.time()
    poses = HandPoses.load(ep.path(WILOR_HAND_POSE))
    with np.load(ep.path(HAND_TRACKS), allow_pickle=False) as z:
        tracks = {k: z[k] for k in z.files}
    frames = tracks["frame_idx"]
    if not np.array_equal(frames, poses.frame_idx):
        raise SystemExit(f"{HAND_TRACKS} and {WILOR_HAND_POSE} cover different frames: rerun step 05")
    T = len(frames)
    K = np.asarray(calib.K, np.float64)
    B = float(calib.baseline_m)
    IMW, IMH = calib.width, calib.height
    Rc2w, tc2w, _ = load_camera_poses(ep.path(DROIDW_CAMERA_POSE), frames)

    sel = selected_observations(poses, tracks["assignment"])
    kpts2d = np.asarray(sel["kpts2d"], np.float64)
    mano_valid = sel["valid"].copy()
    mano_pose = np.asarray(sel["mano_pose"], np.float64)  # WiLoR's right-model convention
    joints_local = np.asarray(sel["joints_local"], np.float64)
    betas_w = np.asarray(sel["mano_betas"], np.float64)
    clip_id, gap_reason = tracks["clip_id"], tracks["gap_reason"]
    clip_observed = (clip_id >= 0) & (gap_reason == REASON["ok"])
    mano_valid &= clip_observed[:, None, :]  # frames inside a clip without a usable observation get no data
    print(f"episode {ep.root}: {T} frames, fx {K[0, 0]:.2f}, baseline {B * 1000:.2f} mm")

    mano_layers = ManoLayers(args.device)
    mano = mf.ManoModel.from_manotorch_layer(mano_layers.right)
    # The analytic MANO model and the manotorch layers must reproduce WiLoR's wrist-relative joints
    for s, mir in ((1, False), (0, True)):
        idx = np.where(mano_valid[:, 0, s])[0][:CHECK_FRAMES]
        if not len(idx):
            continue
        worst = max(
            float(
                np.abs(
                    mano.fk(betas_w[t, 0, s], mano_pose[t, 0, s].reshape(1, 16, 3), np.zeros((1, 3)), mir)[0][0]
                    - (joints_local[t, 0, s] - joints_local[t, 0, s][:1])
                ).max()
            )
            for t in idx
        )
        if worst > FK_TOLERANCE_M:
            raise RuntimeError(f"MANO forward kinematics disagree with WiLoR by {worst * 1000:.4f} mm")
        p = mano_pose[idx, 0, s].astype(np.float32)
        dev = torch.device(args.device)
        with torch.no_grad():
            jt, _ = mano_local(
                mano_layers,
                torch.as_tensor(betas_w[idx, 0, s].astype(np.float32), device=dev),
                torch.as_tensor(p[:, :3], device=dev),
                torch.as_tensor(p[:, 3:], device=dev),
                torch.full((len(idx),), -1.0 if mir else 1.0, device=dev),
                pose_convention=WILOR_RIGHT_POSE,
            )
        mt = jt.cpu().numpy()
        err = float(np.abs((mt - mt[:, :1]) - (joints_local[idx, 0, s] - joints_local[idx, 0, s, :1])).max())
        if err > LAYER_TOLERANCE_M:
            raise RuntimeError(f"the manotorch MANO layers disagree with WiLoR by {err * 1000:.4f} mm")

    support = np.zeros((T, 2, 2, 21), bool)  # (T, view, hand, joint)
    report = {"hands": {}}
    prep = {}
    for slot in (0, 1):
        hand = HANDS[slot]
        mirror = slot == 0
        kL, kR = kpts2d[:, 0, slot], kpts2d[:, 1, slot]
        vL, vR = mano_valid[:, 0, slot], mano_valid[:, 1, slot]
        okkp = (vL & vR)[:, None] & (np.abs(kL).sum(-1) > 0) & (np.abs(kR).sum(-1) > 0)
        inL = in_image(kL, IMW, IMH)
        okkp &= inL & in_image(kR, IMW, IMH)
        if okkp.sum() < MIN_STEREO_JOINTS:
            print(f"[{hand}] too few two-view observations ({int(okkp.sum())} joints); not fitted")
            continue
        sigma_px, dv_off = mf.estimate_sigma_px(kL, kR, okkp)
        kR = kR.copy()
        kR[..., 1] += dv_off  # the views' constant row offset
        obs = np.concatenate([kL, kR], -1)  # (T, 21, 4)
        w = np.zeros((T, 21, 4))
        wl = (vL[:, None] & (np.abs(kL).sum(-1) > 0)).astype(float)
        wr = (vR[:, None] & (np.abs(kR).sum(-1) > 0)).astype(float)
        # Keypoints outside the image (WiLoR completing a partial hand) are never fitted
        inR = in_image(kR, IMW, IMH)  # kR now carries the row offset
        drop_l, drop_r = int((wl > 0).sum() - (wl * inL > 0).sum()), int((wr > 0).sum() - (wr * inR > 0).sum())
        wl, wr = wl * inL, wr * inR
        n_vis_palm = (wl[:, list(OP21_PALM)] > 0).sum(1)
        pair_ok = (wl > 0) & (wr > 0)
        bad_pair, gate = mf.pairing_gate(kL, kR, pair_ok, K, B, sigma_px, mf.GATE_FP_RATE, mano)
        if gate["n_bad"]:
            wr[bad_pair] = 0.0
        okkp = (wl > 0) & (wr > 0)
        if okkp.any():
            sigma_px, _ = mf.estimate_sigma_px(kL, kR, okkp)
        n_vis_l, n_vis_stereo = (wl > 0).sum(1), okkp.sum(1)
        support[:, 0, slot], support[:, 1, slot] = wl > 0, wr > 0
        w[..., 0] = w[..., 1] = wl
        w[..., 2] = w[..., 3] = wr
        sig_j = mf.estimate_sigma_px_per_joint(kL, kR, okkp, sigma_px)

        # Per-frame noise inflation from the two views' WiLoR disagreement (excess over the median)
        P3, disp = mf.triangulate(kL, kR, K, B)
        lr_joint = mf.aligned_joint_error_mm(joints_local[:, :, slot], mano_valid[:, 0, slot] & mano_valid[:, 1, slot])
        lr_count = np.isfinite(lr_joint).sum(1)
        lrm = np.divide(np.nansum(lr_joint, axis=1), lr_count, out=np.full(T, np.nan), where=lr_count > 0)
        Zf = np.where(np.isfinite(P3[:, 0, 2]) & (P3[:, 0, 2] > 0.05), P3[:, 0, 2], np.nan)
        Zf = np.where(np.isfinite(Zf), Zf, np.nanmedian(Zf) if np.isfinite(Zf).any() else 0.5)
        lrm_base = float(np.nanmedian(lrm)) if np.isfinite(lrm).any() else 0.0
        lrm_ex = np.maximum(lrm - lrm_base, 0.0)
        lrm_px = np.where(np.isfinite(lrm_ex), lrm_ex * 1e-3 * K[0, 0] / np.maximum(Zf, 1e-3), 0.0)
        sig_ft = np.sqrt(sig_j[None, :] ** 2 + (mf.LRM_WEIGHT * lrm_px)[:, None] ** 2)
        infl = np.nanmedian(sig_ft / sig_j[None, :], axis=1)
        trust = np.clip(np.nan_to_num(infl, nan=1.0), 1.0, mf.TRUST_MAX)  # the same factor tightens the priors
        w /= sig_ft[:, :, None]
        huber_px = (mf.HUBER_SIGMA * sig_j)[:, None]
        min_disp = float(mf.ndtri(1.0 - mf.GATE_FP_RATE)) * np.sqrt(2.0) * sigma_px
        good = okkp & np.isfinite(P3).all(-1) & (disp > min_disp)
        reliability = mf.stereo_fit_reliability(
            support_left=wl > 0,
            support_right=wr > 0,
            sigma_px=sig_ft,
            aligned_error_mm=lr_joint,
            disparity_px=disp,
            min_disparity_px=min_disp,
        )

        # Stage A: shape and poses on the frames where the two views agree best
        pick, shape_gate = mf.select_shape_frames(okkp.sum(1), lrm, mf.N_SHAPE, mf.GATE_FP_RATE)
        if not len(pick):
            print(f"[{hand}] no frame passed the shape-frame gate; not fitted")
            continue
        rvA = np.stack([mano_pose[t, 0 if vL[t] else 1, slot].reshape(16, 3) for t in pick])
        twA = mf.seed_wrist(P3, disp, min_disp, pick, valid=okkp[pick, 0])
        if twA is None:
            print(f"[{hand}] no shape frame has a measurable wrist depth; not fitted")
            continue
        cfgA = dict(
            iters=mf.ITERS_A,
            huber_px=huber_px,
            lm_init=1.0,
            tol=1e-5,
            **{f"sigma_{a}_{g}": 1e3 for a in ("vel", "acc") for g in ("gr", "fr", "t")},
            sigma_prior_gr=mf.SIGMA_PRIOR_LOOSE,
            sigma_prior_fr=mf.SIGMA_PRIOR_LOOSE,
            sigma_beta_prior=mf.SIGMA_BETA_PRIOR,
            beta_clip=mf.BETA_CLIP,
        )
        rA = mf.gauss_newton(mano, mirror, obs[pick], w[pick], rvA, twA, np.zeros(mf.NB), K, B, cfgA, fit_beta=True)
        beta = rA["beta"]
        psig, goff = mf.measure_pose_prior(rA["rot"], rvA)
        print(
            f"[{hand}] sigma_px {sigma_px:.3f} (per joint {sig_j.min():.2f}..{sig_j.max():.2f}), right view dropped "
            f"on {gate['n_bad']} frames; shape from {len(pick)} frames: |beta| {np.linalg.norm(beta):.2f}, "
            f"reprojection {rA['px']:.2f} px; pose prior global {np.degrees(psig['gr']):.1f} deg, fingers "
            f"{np.degrees(psig['fr']):.1f} deg"
        )
        prep[slot] = dict(
            mirror=mirror,
            trust=trust,
            good=good,
            lrm=lrm,
            sig_j=sig_j,
            obs=obs,
            w=w,
            wl=wl,
            wr=wr,
            okkp=okkp,
            vL=vL,
            P3=P3,
            disp=disp,
            min_disp=min_disp,
            huber_px=huber_px,
            sigma_px=sigma_px,
            dv_off=dv_off,
            gate=gate,
            drop_l=drop_l,
            drop_r=drop_r,
            n_vis_l=n_vis_l,
            n_vis_stereo=n_vis_stereo,
            n_vis_palm=n_vis_palm,
            beta=beta,
            psig=psig,
            Roff=mf.rodrigues(goff[None])[0],
            shape_gate=shape_gate,
            reliability=reliability,
            lr_joint=lr_joint,
            reproj_A=rA["px"],
        )

    results = {}
    for slot, P in prep.items():
        hand, mirror, beta = HANDS[slot], P["mirror"], P["beta"]
        obs, w, wl, wr, okkp, vL = P["obs"], P["w"], P["wl"], P["wr"], P["okkp"], P["vL"]
        psig = P["psig"]
        reliability, sig_j, lrm = P["reliability"], P["sig_j"], P["lrm"]
        # Stage B: one temporal chain per clip, shape frozen
        usable = wl.sum(1) > 0
        segs = mf.clip_segments(clip_id[:, slot], T)
        rot_init = np.stack([mano_pose[t, 0 if vL[t] else 1, slot].reshape(16, 3) for t in range(T)])
        for a, b in segs:
            rot_init[a:b] = mf.fill_rotation_gaps(rot_init[a:b], usable[a:b])
        cfgB = dict(
            iters=mf.ITERS_B,
            huber_px=P["huber_px"],
            lm_init=1.0,
            tol=1e-5,
            **{f"sigma_vel_{g}": mf.SIGMA_VEL[g] for g in ("gr", "fr", "t")},
            **{f"sigma_acc_{g}": mf.SIGMA_ACC[g] for g in ("gr", "fr", "t")},
            sigma_prior_gr=psig["gr"],
            sigma_prior_fr=psig["fr"],
            sigma_beta_prior=mf.SIGMA_BETA_PRIOR,
            beta_clip=mf.BETA_CLIP,
        )
        kp_all = np.full((T, 21, 3), np.nan)
        rot_all = np.full((T, 16, 3), np.nan)
        tw_all = np.full((T, 3), np.nan)

        def solve_segment(item, P=P, rot_init=rot_init, cfgB=cfgB, beta=beta, mirror=mirror, obs=obs, w=w):
            """(clip index, (a, b)) -> (index, a, b, gauss_newton result or None)."""
            si, (a, b) = item
            rv = rot_init[a:b].copy()
            rv[:, 0] = mf.log_so3(mf.rodrigues(rv[:, 0]) @ P["Roff"])  # WiLoR's measured global-orientation offset
            tw = mf.seed_wrist(P["P3"], P["disp"], P["min_disp"], np.arange(a, b), valid=P["okkp"][a:b, 0])
            if tw is None:
                return si, a, b, None
            cfgS = dict(cfgB, trust=P["trust"][a:b], R_c2w=Rc2w[a:b], t_c2w=tc2w[a:b])
            return si, a, b, mf.gauss_newton(mano, mirror, obs[a:b], w[a:b], rv, tw, beta, K, B, cfgS, fit_beta=False)

        t0 = time.time()
        work = list(enumerate(segs))
        if args.workers > 1 and len(work) > 1:
            with ThreadPoolExecutor(max_workers=min(args.workers, len(work))) as pool:
                solved = list(pool.map(solve_segment, work))
        else:
            solved = [solve_segment(item) for item in work]
        clip_stats = []
        for si, a, b, r in solved:
            if r is None:
                clip_stats.append({"clip": si, "start": a, "end": b, "status": "no measurable wrist depth"})
                continue
            kp_all[a:b], rot_all[a:b], tw_all[a:b] = r["kp3d"], r["rot"], r["t_w"]
            clip_stats.append(
                {"clip": si, "start": a, "end": b, "iterations": r["iters"], "reprojection_px": round(r["px"], 4)}
            )
        stage_b_s = time.time() - t0

        prd, _ = mf.project_both(kp_all, K, B)
        eL = np.abs(prd[..., 0:2] - obs[..., 0:2]).mean(-1)
        eR = np.abs(prd[..., 2:4] - obs[..., 2:4]).mean(-1)
        mL, mR = (wl > 0) & np.isfinite(eL), (wr > 0) & np.isfinite(eR)
        kpw = np.einsum("nab,njb->nja", Rc2w, np.nan_to_num(kp_all)) + tc2w[:, None, :]
        kpw = np.where(np.isfinite(kp_all).all(-1).all(-1)[:, None, None], kpw, np.nan)
        j2, j99 = mf.second_diff_mm(kpw)
        fin = np.isfinite(kp_all).all(-1).all(-1)
        behind = np.zeros(T, bool)
        behind[fin] = (kp_all[fin][..., 2] <= 0).any(-1)
        sig_theta = mf.orientation_sigma_deg(
            mano, beta, rot_all, tw_all, mirror, support[:, 0, slot], K, B, P["sigma_px"]
        )
        wrist_rel = mf.wrist_rotation_reliability(reliability["joint"], sig_theta, fin)
        kp2d = np.full((T, 21, 4), np.nan)
        if fin.any():
            kp2d[fin], _ = mf.project_both(kp_all[fin], K, B)
        d_glob, d_fing, jit = mf.temporal_instability(rot_all, kp_all, Rc2w, tc2w)
        unstable, unstable_thr = mf.unstable_frames(d_fing)
        n_vis_stereo = P["n_vis_stereo"]
        results[slot] = dict(
            kp3d=kp_all,
            rot=rot_all,
            t_wrist=tw_all,
            beta=beta,
            kp2d_left=kp2d[..., 0:2],
            kp2d_right=kp2d[..., 2:4],
            n_visible_palm=P["n_vis_palm"].astype(np.int16),
            n_visible_left=P["n_vis_l"].astype(np.int16),
            n_visible_stereo=n_vis_stereo.astype(np.int16),
            lr_mpjpe_mm=lrm.astype(np.float32),
            lr_joint_error_mm=P["lr_joint"].astype(np.float32),
            d_global_deg=d_glob.astype(np.float32),
            d_finger_deg=d_fing.astype(np.float32),
            jitter_mm=jit.astype(np.float32),
            temporally_unstable=unstable,
            sigma_px_per_joint=sig_j.astype(np.float32),
            sigma_theta_deg=sig_theta.astype(np.float32),
            support_left=support[:, 0, slot].copy(),
            support_right=support[:, 1, slot].copy(),
            joint_reliability=reliability["joint"].astype(np.float32),
            rotation_reliability=reliability["rotation"].astype(np.float32),
            wrist_rotation_reliability=wrist_rel.astype(np.float32),
            position_reliability=reliability["position"].astype(np.float32),
            depth_measured=(n_vis_stereo > 0) & fin,
            behind_camera=behind,
        )
        bones = mano.bone_lengths(beta) * 1000
        report["hands"][hand] = {
            "beta": [round(float(x), 5) for x in beta],
            "bone_mm": {OP21_BONE_NAMES[e]: round(float(bones[e]), 3) for e in range(20)},
            "sigma_px": round(P["sigma_px"], 4),
            "row_offset_px": round(P["dv_off"], 3),
            "sigma_px_per_joint": [round(float(v), 4) for v in sig_j],
            "pairing_gate": P["gate"],
            "dropped_out_of_image": {"left": P["drop_l"], "right": P["drop_r"]},
            "shape_frames": P["shape_gate"],
            "shape_reprojection_px": round(P["reproj_A"], 4),
            "pose_prior_deg": {k: round(float(np.degrees(v)), 3) for k, v in psig.items()},
            "clips": clip_stats,
            "stage_b_seconds": round(stage_b_s, 2),
            "frames_fitted": int(fin.sum()),
            "reprojection_left_px": round(float(np.nanmean(eL[mL])), 4) if mL.any() else None,
            "reprojection_right_px": round(float(np.nanmean(eR[mR])), 4) if mR.any() else None,
            "reprojection_left_p95_px": round(float(np.nanpercentile(eL[mL], 95)), 4) if mL.any() else None,
            "reprojection_right_p95_px": round(float(np.nanpercentile(eR[mR], 95)), 4) if mR.any() else None,
            "jitter_2nd_diff_median_mm": round(j2, 4),
            "jitter_2nd_diff_p99_mm": round(j99, 4),
            "orientation_sigma_median_deg": round(float(np.nanmedian(sig_theta[fin])), 3) if fin.any() else None,
            "frames_without_measured_depth": int((fin & (n_vis_stereo == 0)).sum()),
            "frames_temporally_unstable": int(unstable.sum()),
            "unstable_threshold_deg": round(float(unstable_thr), 3),
            "frames_behind_camera": int(behind.sum()),
        }
        print(
            f"[{hand}] {len(segs)} clips, {int(fin.sum())} frames in {stage_b_s:.1f} s: reprojection left "
            f"{report['hands'][hand]['reprojection_left_px']} px, right {report['hands'][hand]['reprojection_right_px']}"
            f" px; jitter (2nd difference) median {j2:.2f} mm"
        )

    # Object visibility: a fitted joint far behind step 01's depth surface is hidden
    if results:
        t0 = time.time()
        fitted = sorted(results)
        uv = np.stack([results[s]["kp2d_left"] for s in fitted], axis=1)
        joint_z = np.stack([results[s]["kp3d"][..., 2] for s in fitted], axis=1)
        vis = mf.object_visibility(ep.path(FFS_STEREO_DEPTH), frames, uv, joint_z)
        for column, slot in enumerate(fitted):
            r = results[slot]
            pre = np.asarray(r["joint_reliability"], np.float64)
            visibility = np.asarray(vis["visibility"][:, column], np.float64)
            combined = pre * visibility
            rotation_visibility = mf.op21_to_mano15_reliability(visibility)
            finite = np.isfinite(r["kp3d"]).all((1, 2))
            r.update(
                joint_reliability_pre_occlusion=pre.astype(np.float32),
                joint_reliability=combined.astype(np.float32),
                rotation_reliability=mf.op21_to_mano15_reliability(combined).astype(np.float32),
                wrist_rotation_reliability=mf.wrist_rotation_reliability(
                    combined, np.asarray(r["sigma_theta_deg"], np.float64), finite
                ).astype(np.float32),
                object_visibility=visibility.astype(np.float32),
                object_visibility_raw=vis["raw_visibility"][:, column],
                object_visibility_smoothed=vis["smoothed_visibility"][:, column],
                object_occluded=vis["occluded"][:, column],
                object_depth_available=vis["depth_available"][:, column],
                object_depth_m=vis["sampled_depth_m"][:, column],
                object_depth_gap_mm=vis["depth_gap_mm"][:, column],
                rotation_visibility=rotation_visibility.astype(np.float32),
                rotation_observed=finite[:, None]
                & (rotation_visibility >= mf.DEPTH_OCCLUSION["visibility_threshold"]),
            )
            hidden = np.asarray(r["object_occluded"], bool) & finite[:, None]
            report["hands"][HANDS[slot]]["object_occluded_joint_fraction"] = (
                round(float(np.mean(hidden[finite])), 4) if finite.any() else None
            )
        print(f"object visibility from {FFS_STEREO_DEPTH} in {time.time() - t0:.0f} s")

    # One array per quantity with a hand axis; a hand that was not fitted stays NaN / zero / False.
    template = {
        "kp3d": ((21, 3), np.float64, np.nan),
        "rot": ((16, 3), np.float64, np.nan),
        "t_wrist": ((3,), np.float64, np.nan),
        "kp2d_left": ((21, 2), np.float64, np.nan),
        "kp2d_right": ((21, 2), np.float64, np.nan),
        "support_left": ((21,), bool, False),
        "support_right": ((21,), bool, False),
        "joint_reliability": ((21,), np.float32, 0),
        "joint_reliability_pre_occlusion": ((21,), np.float32, 0),
        "rotation_reliability": ((15,), np.float32, 0),
        "wrist_rotation_reliability": ((), np.float32, 0),
        "position_reliability": ((), np.float32, 0),
        "object_visibility": ((21,), np.float32, 0),
        "object_visibility_raw": ((21,), np.float32, 0),
        "object_visibility_smoothed": ((21,), np.float32, 0),
        "object_occluded": ((21,), bool, False),
        "object_depth_available": ((21,), bool, False),
        "object_depth_m": ((21,), np.float32, np.nan),
        "object_depth_gap_mm": ((21,), np.float32, np.nan),
        "rotation_visibility": ((15,), np.float32, 0),
        "rotation_observed": ((15,), bool, False),
        "lr_joint_error_mm": ((21,), np.float32, np.nan),
        "lr_mpjpe_mm": ((), np.float32, np.nan),
        "sigma_theta_deg": ((), np.float32, np.nan),
        "n_visible_left": ((), np.int16, 0),
        "n_visible_stereo": ((), np.int16, 0),
        "n_visible_palm": ((), np.int16, 0),
        "depth_measured": ((), bool, False),
        "behind_camera": ((), bool, False),
        "temporally_unstable": ((), bool, False),
        "d_global_deg": ((), np.float32, np.nan),
        "d_finger_deg": ((), np.float32, np.nan),
        "jitter_mm": ((), np.float32, np.nan),
    }
    arrays = {}
    for name, (shape, dtype, fill) in template.items():
        a = np.full((T, 2, *shape), fill, dtype)
        for s, r in results.items():
            a[:, s] = r[name]
        arrays[name] = a
    rot = arrays.pop("rot")
    sided = rot.copy()
    sided[:, 0] = conj_aa(rot[:, 0].reshape(T, 48)).reshape(T, 16, 3)  # the left hand in its own model
    betas = np.zeros((2, 10), np.float64)
    sigma_joint = np.zeros((2, 21), np.float32)
    for s, r in results.items():
        betas[s], sigma_joint[s] = r["beta"], r["sigma_px_per_joint"]
    valid = np.isfinite(arrays["kp3d"]).all((2, 3))
    out = {
        "frame_idx": frames,
        "valid": valid,
        "joints3d": arrays.pop("kp3d"),
        "wrist": arrays.pop("t_wrist"),
        "mano_pose": sided,
        "mano_pose_wilor_right": rot,
        "mano_betas": betas,
        "kpts2d_left": arrays.pop("kp2d_left"),
        "kpts2d_right": arrays.pop("kp2d_right"),
        "sigma_px_per_joint": sigma_joint,
        "K": K,
        "baseline_m": np.float64(B),
        "clip_id": clip_id,
        "gap_reason": gap_reason,
        **arrays,
    }
    meta = {
        "format": FORMAT,
        "frames": T,
        "image_size": [IMW, IMH],
        "frame": "rectified left camera, metres",
        "hands": ["left", "right"],
        "mano": MANO_CONFIG,
        "mano_pose": "axis-angle (16 x 3: global orientation, then MANO's 15 finger joints) of each hand's own MANO "
        "model, placed so that its OP21 wrist joint is at `wrist`; mano_pose_wilor_right: the same "
        "with the left hand in the right model's convention",
        "reliability_convention": mf.RELIABILITY_CONVENTION,
        "settings": {
            k: getattr(mf, k)
            for k in (
                "ITERS_A",
                "ITERS_B",
                "N_SHAPE",
                "HUBER_SIGMA",
                "SIGMA_VEL",
                "SIGMA_ACC",
                "SIGMA_PRIOR_LOOSE",
                "SIGMA_BETA_PRIOR",
                "BETA_CLIP",
                "TRUST_MAX",
                "LRM_WEIGHT",
                "GATE_FP_RATE",
                "RELIABILITY",
                "DEPTH_OCCLUSION",
            )
        },
        "inputs": [WILOR_HAND_POSE, HAND_TRACKS, DROIDW_CAMERA_POSE, FFS_STEREO_DEPTH],
        "report": report,
        "seconds": round(time.time() - t_start, 1),
        "code": {"egoreach": git_commit(REPO)},
    }
    path = args.out or ep.path(MANO_STEREO_FIT)
    save_npz(path, compressed=True, meta=json.dumps(meta, default=float), **out)
    print(f"done in {time.time() - t_start:.0f} s -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
