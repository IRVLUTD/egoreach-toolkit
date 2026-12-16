from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import ndtri

from .mano import MANO15_ENDPOINT_OP21, MANO15_LEVEL, MANO15_ORIGIN_OP21, mano_local

MANO15_FINGER_STARTS = (0, 3, 6, 9, 12)


@dataclass(frozen=True)
class WorldTemporalGraphConfig:
    """Settings of step 07's world-frame temporal optimisation."""

    iterations: int = 90
    lr_position: float = 0.02
    lr_rotation: float = 0.02
    acceleration_weight: float = 0.035
    high_frequency_weight: float = 1.0
    finger_d4_weight: float = 10.0
    finger_chain_d4_weight: float = 20.0
    finger_chain_level_weights: tuple[float, float, float] = (9.0, 4.0, 1.0)
    finger_control_d4_weight: float = 20.0
    finger_control_level_weights: tuple[float, float, float] = (1.0, 2.0, 4.0)
    wrist_d4_weight: float = 10.0
    adaptive_cut_lo_hz: float = 1.5
    adaptive_cut_hi_hz: float = 15.0
    adaptive_uncertainty_gain: float = 2.0
    finger_filter_cut_lo_hz: float = 1.5
    finger_filter_cut_hi_hz: float = 6.0
    finger_filter_cut_lo_hz_by_level: tuple[float, float, float] = (0.5, 0.75, 1.0)
    finger_filter_cut_hi_hz_by_level: tuple[float, float, float] = (6.0, 6.0, 6.0)
    frequency_hz: float = 30.0
    mono_pose_weight: float = 0.12
    jitter_fp_rate: float = 1e-3
    jitter_anchor_reliability_threshold: float = 0.6
    jitter_anchor_scale: float = 0.05


#: other settings: frames of clip context around a bridge, the mono view's weight in reliability, and the
#: depth-visibility hysteresis of the finger chains
BRIDGE_CONTEXT = 30
MONO_VIEW_WEIGHT = 0.45
CHAIN_VISIBILITY_THRESHOLD = 0.20
CHAIN_MIN_OCCLUDED_RUN = 5
CHAIN_MIN_INTERNAL_VISIBLE_RUN = 45
#: frame slots (clips x the longest of them) per batched solve: bounds GPU memory on long episodes
BATCH_FRAME_SLOTS = 65536


# Adapted from HaMeR (hamer/utils/geometry.py), MIT License, Copyright (c) 2023 UC Regents, Georgios Pavlakos;
# See NOTICE.
def aa_to_rotmat(theta):
    """(N, 3) axis-angle -> (N, 3, 3) rotation matrices (torch)."""
    import torch

    norm = torch.norm(theta + 1e-8, p=2, dim=1)
    angle = torch.unsqueeze(norm, -1)
    normalized = torch.div(theta, angle)
    angle = angle * 0.5
    quat = torch.cat([torch.cos(angle), torch.sin(angle) * normalized], dim=1)
    norm_quat = quat / quat.norm(p=2, dim=1, keepdim=True)
    w, x, y, z = norm_quat[:, 0], norm_quat[:, 1], norm_quat[:, 2], norm_quat[:, 3]
    w2, x2, y2, z2 = w.pow(2), x.pow(2), y.pow(2), z.pow(2)
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    return torch.stack(
        [
            w2 + x2 - y2 - z2,
            2 * xy - 2 * wz,
            2 * wy + 2 * xz,
            2 * wz + 2 * xy,
            w2 - x2 + y2 - z2,
            2 * yz - 2 * wx,
            2 * xz - 2 * wy,
            2 * wx + 2 * yz,
            w2 - x2 - y2 + z2,
        ],
        dim=1,
    ).view(-1, 3, 3)


# Initialisation
def runs(mask) -> list[tuple[int, int]]:
    """[(start, end)] of each True run of a mask."""
    x = np.r_[False, np.asarray(mask, bool), False]
    return list(zip(np.flatnonzero(~x[:-1] & x[1:]), np.flatnonzero(x[:-1] & ~x[1:])))


def _interp_vectors(values, known):
    """Values (T, ...) with the unknown frames interpolated linearly, held at the ends."""
    out = np.asarray(values, np.float64).copy()
    idx = np.flatnonzero(known)
    if len(idx) == 0:
        return np.nan_to_num(out)
    x = np.clip(np.arange(len(out)), idx[0], idx[-1])
    flat = out.reshape(len(out), -1)
    for k in range(flat.shape[1]):
        flat[:, k] = np.interp(x, idx, flat[idx, k])
    return flat.reshape(out.shape)


def _interp_rotations(rotvec, known):
    """Rotations (T, [J,] 3) with the unknown frames slerped, held at the ends."""
    from scipy.spatial.transform import Slerp

    out = np.asarray(rotvec, np.float64).copy()
    squeeze = out.ndim == 2
    if squeeze:
        out = out[:, None]
    idx = np.flatnonzero(known)
    if len(idx) == 0:
        out[:] = 0
    elif len(idx) == 1:
        out[:] = out[idx[0]]
    else:
        x = np.clip(np.arange(len(out)), idx[0], idx[-1])
        for joint in range(out.shape[1]):
            out[:, joint] = Slerp(idx.astype(float), Rotation.from_rotvec(out[idx, joint]))(
                x.astype(float)
            ).as_rotvec()
    return out[:, 0] if squeeze else out


def initialise_segment(position, wrist_rotvec, articulation, known):
    """Unknown frames filled -> (position (T, 3), wrist rotvec (T, 3), articulation (T, 15, 3))."""
    if int(np.asarray(known).sum()) < 2:
        raise ValueError("a temporal segment needs at least two state anchors")
    return (
        _interp_vectors(position, known),
        _interp_rotations(wrist_rotvec, known),
        _interp_rotations(np.asarray(articulation).reshape(len(known), 15, 3), known),
    )


def bracketing_anchor_counts(known, gap_start: int, gap_end: int) -> tuple[int, int]:
    """Known frames before and after the gap [gap_start, gap_end)."""
    mask = np.asarray(known, bool).reshape(-1)
    return int(mask[:gap_start].sum()), int(mask[gap_end:].sum())


# Reliability helpers
def adaptive_d4_weights(rotvec, reliability, *, cut_lo_hz, cut_hi_hz, uncertainty_gain):
    """Reliability -> (4th-difference weights (n - 4, J), cut-off (n, J) Hz, stats)."""
    rv = np.asarray(rotvec, np.float64)
    if rv.ndim == 2:
        rv = rv[:, None]
    rel = np.asarray(reliability, np.float64)
    if rel.ndim == 1:
        rel = rel[:, None]
    n, joints = rv.shape[:2]
    if n < 5:
        return np.zeros((0, joints)), np.full((n, joints), cut_hi_hz), {"windows": 0}
    cutoff = cut_lo_hz + (cut_hi_hz - cut_lo_hz) * np.clip(rel, 0.0, 1.0)
    raw = (cut_hi_hz / np.maximum(cutoff, 1e-6)) * (1.0 + uncertainty_gain * (1.0 - np.clip(rel, 0.0, 1.0)))
    weights = raw[2:-2]
    weights /= max(float(np.mean(weights)), 1e-9)
    stats = {
        "windows": n - 4,
        "cutoff_hz_median": float(np.median(cutoff)),
        "reliability_median": float(np.median(rel)),
    }
    return weights, cutoff, stats


def _alpha(cutoff, freq):
    """One-pole low-pass coefficient for a cut-off (Hz) at frequency freq."""
    tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-3))
    return 1.0 / (1.0 + tau / (1.0 / freq))


def adaptive_smooth_quats(q, w, freq, cut_lo, cut_hi):
    """Causal low-pass of quaternions (T, J, 4), cut-off from cut_lo to cut_hi Hz by weight w."""
    q = np.asarray(q, np.float64).copy()
    cut = cut_lo + (cut_hi - cut_lo) * np.clip(w, 0.0, 1.0)
    a = _alpha(cut, freq)
    out = np.empty_like(q)
    out[0] = q[0]
    for t in range(1, q.shape[0]):
        cur = q[t]
        flip = (out[t - 1] * cur).sum(-1, keepdims=True) < 0
        cur = np.where(flip, -cur, cur)
        blended = out[t - 1] + a[t][:, None] * (cur - out[t - 1])
        out[t] = blended / np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-12)
    return out


def adaptive_smooth_quats_zero_phase(q, w, freq, cut_lo, cut_hi):
    """adaptive_smooth_quats run forward and backward, averaged (no phase lag)."""
    fwd = adaptive_smooth_quats(q, w, freq, cut_lo, cut_hi)
    bwd = adaptive_smooth_quats(np.asarray(q)[::-1], np.asarray(w)[::-1], freq, cut_lo, cut_hi)[::-1]
    bwd = np.where((fwd * bwd).sum(-1, keepdims=True) < 0, -bwd, bwd)
    m = fwd + bwd
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)


# The graph
# 2nd / 4th finite differences along axis 0 (_t: along axis 1)
def _d2(x):
    return x[2:] - 2 * x[1:-1] + x[:-2]


def _d4(x):
    return x[4:] - 4 * x[3:-1] + 6 * x[2:-2] - 4 * x[1:-3] + x[:-4]


def _d2_t(x):
    return x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]


def _d4_t(x):
    return x[:, 4:] - 4 * x[:, 3:-1] + 6 * x[:, 2:-2] - 4 * x[:, 1:-3] + x[:, :-4]


def chain_cumulative_rotation_matrices(local):
    """(..., 15, 3, 3) local finger rotations -> cumulative along each finger."""
    is_torch = local.__class__.__module__.startswith("torch")
    stack = __import__("torch").stack if is_torch else np.stack
    result = []
    for start in MANO15_FINGER_STARTS:
        mcp = local[..., start, :, :]
        pip = mcp @ local[..., start + 1, :, :]
        dip = pip @ local[..., start + 2, :, :]
        result.extend((mcp, pip, dip))
    return stack(result, dim=-3) if is_torch else stack(result, axis=-3)


def chain_local_rotation_matrices(cumulative):
    """Inverse of chain_cumulative_rotation_matrices."""
    cumulative = np.asarray(cumulative, np.float64)
    result = []
    for start in MANO15_FINGER_STARTS:
        mcp, pip, dip = (cumulative[..., start + level, :, :] for level in range(3))
        result.extend((mcp, np.swapaxes(mcp, -1, -2) @ pip, np.swapaxes(pip, -1, -2) @ dip))
    return np.stack(result, axis=-3)


def finger_chain_control_points(cumulative, rest_op21):
    """(..., 15, 3) finger bone end points from cumulative rotations and rest OP21 joints."""
    is_torch = cumulative.__class__.__module__.startswith("torch")
    stack = __import__("torch").stack if is_torch else np.stack
    result = []
    for start in MANO15_FINGER_STARTS:
        position = rest_op21[..., MANO15_ORIGIN_OP21[start], :]
        for level in range(3):
            k = start + level
            bone = rest_op21[..., MANO15_ENDPOINT_OP21[k], :] - rest_op21[..., MANO15_ORIGIN_OP21[k], :]
            position = position + (cumulative[..., k, :, :] @ bone[..., None])[..., 0]
            result.append(position)
    return stack(result, dim=-2) if is_torch else stack(result, axis=-2)


def _robust_scale(values, *, eps):
    """(median, 1.4826 MAD) of the finite values; the scale is at least eps."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, eps
    med = float(np.median(v))
    return med, max(float(np.median(np.abs(v - med))) * 1.4826, eps)


def detect_five_frame_jitter_components(position, wrist_rotvec, articulation, fp_rate):
    """Frames whose 4th difference is an outlier -> ({position, wrist_rotation, finger_rotation} masks, stats)."""
    n = len(position)
    centres = {
        "position": np.zeros(n, bool),
        "wrist_rotation": np.zeros(n, bool),
        "finger_rotation": np.zeros((n, 15), bool),
    }
    if n < 5:
        return centres, {"flagged": 0, "finger_joint_centres": 0, "windows": 0}
    finger_matrix = Rotation.from_rotvec(np.asarray(articulation).reshape(-1, 3)).as_matrix().reshape(n, 15, 3, 3)
    finger_score = np.sqrt(np.square(_d4(finger_matrix)).sum(axis=(2, 3)))
    rw = Rotation.from_rotvec(np.asarray(wrist_rotvec).reshape(-1, 3)).as_matrix()
    rw = rw.reshape(*np.asarray(wrist_rotvec).shape[:-1], 3, 3)
    d4rw = _d4(rw)
    scores = {
        "position": np.linalg.norm(_d4(np.asarray(position)), axis=1),
        "wrist_rotation": np.sqrt(np.square(d4rw).reshape(len(d4rw), -1).sum(axis=1)),
    }
    z = float(ndtri(1.0 - max(min(fp_rate, 0.25), 1e-9) / 2.0))
    stats = {"windows": n - 4}
    for name, score in scores.items():
        med, scale = _robust_scale(score, eps=1e-9)
        centres[name][2:-2] = score > med + z * scale
        stats[name] = int(centres[name].sum())
    for joint in range(15):
        med, scale = _robust_scale(finger_score[:, joint], eps=1e-9)
        centres["finger_rotation"][2:-2, joint] = finger_score[:, joint] > med + z * scale
    combined = centres["position"] | centres["wrist_rotation"] | centres["finger_rotation"].any(1)
    stats["finger_joint_centres"] = int(centres["finger_rotation"].sum())
    stats["flagged"] = int(combined.sum())
    return centres, stats


def _matrix_scales(position, wrist_rotvec, articulation):
    """{p, rw, ra}: median 2nd-difference size of position, wrist and finger rotation matrices."""
    rw = Rotation.from_rotvec(wrist_rotvec).as_matrix()
    ra = Rotation.from_rotvec(articulation.reshape(-1, 3)).as_matrix().reshape(len(position), 15, 3, 3)
    values = {
        "p": np.linalg.norm(_d2(position), axis=1),
        "rw": np.sqrt(np.square(_d2(rw)).reshape(len(position) - 2, -1).sum(axis=1)),
        "ra": np.sqrt(np.square(_d2(ra)).reshape(len(position) - 2, -1).sum(axis=1)),
    }
    eps = {"p": 1e-5, "rw": 1e-4, "ra": 1e-4}
    return {key: max(_robust_scale(value, eps=eps[key])[0], eps[key]) for key, value in values.items()}


def _segment_setup(segment, config):
    """One segment's arrays, reliabilities, jitter masks and step scales."""
    n = len(segment["position_init"])
    p0 = np.asarray(segment["position_init"], np.float32)
    rw0 = np.asarray(segment["wrist_rotvec_init"], np.float32)
    art0 = np.asarray(segment["articulation_init"], np.float32).reshape(n, 15, 3)
    position_rel = np.clip(np.asarray(segment["position_reliability"], np.float32), 0.0, 1.0)
    wrist_rel = np.clip(np.asarray(segment["wrist_reliability"], np.float32), 0.0, 1.0)
    finger_rel = np.clip(np.asarray(segment["finger_reliability"], np.float32).reshape(n, 15), 0.0, 1.0)
    jitter_components, jitter_stats = detect_five_frame_jitter_components(p0, rw0, art0, config.jitter_fp_rate)
    jitter = (
        jitter_components["position"]
        | jitter_components["wrist_rotation"]
        | jitter_components["finger_rotation"].any(1)
    )
    weak = jitter_components["finger_rotation"] & (finger_rel < config.jitter_anchor_reliability_threshold)
    finger_rel = np.where(weak, finger_rel * config.jitter_anchor_scale, finger_rel)
    scales = _matrix_scales(p0, rw0, art0)
    kw = {
        "cut_lo_hz": config.adaptive_cut_lo_hz,
        "cut_hi_hz": config.adaptive_cut_hi_hz,
        "uncertainty_gain": config.adaptive_uncertainty_gain,
    }
    adaptive_finger, _, finger_stats = adaptive_d4_weights(art0, finger_rel, **kw)
    adaptive_wrist, _, wrist_stats = adaptive_d4_weights(rw0, wrist_rel, **kw)
    return {
        "n": n,
        "p0": p0,
        "rw0": rw0,
        "art0": art0,
        "position_rel": position_rel,
        "wrist_rel": wrist_rel,
        "finger_rel": finger_rel,
        "jitter": jitter,
        "jitter_components": jitter_components,
        "jitter_stats": jitter_stats,
        "weak_jitter_anchor": weak,
        "scales": scales,
        "step_p": float(scales["p"]),
        "step_rw": max(float(scales["rw"]) / np.sqrt(2.0), 1e-4),
        "step_art": max(float(scales["ra"]) / np.sqrt(30.0), 1e-4),
        "adaptive_finger": np.asarray(adaptive_finger, np.float32),
        "adaptive_wrist": np.asarray(adaptive_wrist, np.float32)[:, 0] if n >= 5 else np.zeros(0, np.float32),
        "adaptive_stats": {"finger": finger_stats, "wrist": wrist_stats},
    }


def _finger_filter(art_np, finger_rel, config):
    """Zero-phase adaptive low-pass of the finger rotations -> (articulation (n, 15, 3), stats)."""
    n = len(art_np)
    if not (n > 1 and config.finger_filter_cut_hi_hz > 0):
        return art_np, {"enabled": False}
    level = np.asarray(MANO15_LEVEL)
    local_before = Rotation.from_rotvec(art_np.reshape(-1, 3)).as_matrix().reshape(n, 15, 3, 3)
    q_before = Rotation.from_matrix(chain_cumulative_rotation_matrices(local_before).reshape(-1, 3, 3)).as_quat()
    q_before = q_before.reshape(n, 15, 4)
    cut_lo = np.asarray(config.finger_filter_cut_lo_hz_by_level, np.float64)[level]
    cut_hi = np.asarray(config.finger_filter_cut_hi_hz_by_level, np.float64)[level]
    q_after = adaptive_smooth_quats_zero_phase(q_before, finger_rel, config.frequency_hz, cut_lo, cut_hi)
    cumulative_after = Rotation.from_quat(q_after.reshape(-1, 4)).as_matrix().reshape(n, 15, 3, 3)
    local_after = chain_local_rotation_matrices(cumulative_after)
    filtered = Rotation.from_matrix(local_after.reshape(-1, 3, 3)).as_rotvec().reshape(n, 15, 3)
    stats = {"enabled": True}
    if n >= 5:
        before = np.sqrt(np.square(_d4(local_before)).sum(axis=(2, 3)))
        after_m = Rotation.from_rotvec(filtered.reshape(-1, 3)).as_matrix().reshape(n, 15, 3, 3)
        after = np.sqrt(np.square(_d4(after_m)).sum(axis=(2, 3)))
        stats.update(d4_p95_before=float(np.percentile(before, 95)), d4_p95_after=float(np.percentile(after, 95)))
    return filtered, stats


def _pad(arrays, n_max, fill=0.0, dtype=np.float32):
    """Arrays stacked and padded to n_max frames."""
    tail = np.asarray(arrays[0]).shape[1:]
    out = np.full((len(arrays), n_max, *tail), fill, dtype)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
    return out


def optimize_world_segments(
    segments, *, mano, side, beta, K, sigma_px, config, device, max_frame_slots=BATCH_FRAME_SLOTS
):
    """World-frame temporal optimisation of one hand's segments, batched on `device`.

    In:  segments: dicts of initial position (n, 3) m, wrist_rotvec (n, 3), articulation (n, 15, 3), reliabilities,
         stereo and mono anchors, mono keypoints, camera poses; side 0 = left; beta (10,); K; sigma_px.
    Out: per segment (position (n, 3), wrist_rotvec (n, 3), articulation (n, 15, 3), jitter (n,), stats).
    """
    import torch

    dev = torch.device(device)
    dtype = torch.float32
    mirror = -1.0 if side == 0 else 1.0
    beta_t = torch.as_tensor(beta, dtype=dtype, device=dev)
    with torch.no_grad():
        rest_joints, _ = mano_local(
            mano,
            beta_t,
            torch.zeros((1, 3), dtype=dtype, device=dev),
            torch.zeros((1, 45), dtype=dtype, device=dev),
            torch.full((1,), mirror, dtype=dtype, device=dev),
        )
        rest_joints = rest_joints[0] - rest_joints[0, :1]
    level = np.asarray(MANO15_LEVEL)
    level_weight_np = np.asarray(config.finger_chain_level_weights, np.float64)[level]
    level_weight_np /= max(float(level_weight_np.mean()), 1e-9)
    level_weight = torch.as_tensor(level_weight_np, dtype=dtype, device=dev)
    control_level_weight_np = np.asarray(config.finger_control_level_weights, np.float64)[level]
    control_level_weight_np /= max(float(control_level_weight_np.mean()), 1e-9)
    control_level_weight = torch.as_tensor(control_level_weight_np, dtype=dtype, device=dev)
    rest_np = rest_joints.detach().cpu().numpy()
    rest_control = finger_chain_control_points(np.repeat(np.eye(3)[None], 15, axis=0), rest_np)
    control_origin = np.repeat(rest_np[np.asarray(MANO15_ORIGIN_OP21)[::3]], 3, axis=0)
    control_lever = np.linalg.norm(rest_control - control_origin, axis=-1)
    kt = torch.as_tensor(K, dtype=dtype, device=dev)

    results: list = [None] * len(segments)
    work = []
    for i, segment in enumerate(segments):
        n = len(segment["position_init"])
        if n < 2:
            results[i] = (
                np.asarray(segment["position_init"]),
                np.asarray(segment["wrist_rotvec_init"]),
                np.asarray(segment["articulation_init"]),
                np.zeros(n, bool),
                {"iterations": 0},
            )
        else:
            work.append(i)
    work.sort(key=lambda i: -len(segments[i]["position_init"]))
    batches, current = [], []
    for i in work:
        n = len(segments[i]["position_init"])
        n_max = len(segments[current[0]]["position_init"]) if current else n
        if current and (len(current) + 1) * n_max > max_frame_slots:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)

    for batch in batches:
        setups = [_segment_setup(segments[i], config) for i in batch]
        seg = [segments[i] for i in batch]
        B = len(batch)
        n_b = np.asarray([s["n"] for s in setups])
        N = int(n_b.max())

        def t(x, dt=dtype):
            return torch.as_tensor(x, dtype=dt, device=dev)

        p0 = t(_pad([s["p0"] for s in setups], N))
        rw0 = t(_pad([s["rw0"] for s in setups], N))
        art0 = t(_pad([s["art0"] for s in setups], N))
        position_rel = t(_pad([s["position_rel"] for s in setups], N))
        wrist_rel = t(_pad([s["wrist_rel"] for s in setups], N))
        finger_rel = t(_pad([s["finger_rel"] for s in setups], N))
        stereo = t(_pad([np.asarray(x["stereo_anchor"], bool) for x in seg], N, False, bool), torch.bool)
        mono = t(_pad([np.asarray(x["mono_anchor"], bool) for x in seg], N, False, bool), torch.bool)
        mono_uv = t(_pad([np.asarray(x["mono_kpts"], np.float32) for x in seg], N))
        mono_mask = t(_pad([np.asarray(x["mono_kpts_valid"], bool) for x in seg], N, False, bool), torch.bool)
        mono_conf = t(_pad([np.asarray(x["mono_confidence"], np.float32) for x in seg], N)).clamp(0.05, 1.0)
        Rc2w = t(_pad([np.asarray(x["R_c2w"], np.float32) for x in seg], N))
        tc2w = t(_pad([np.asarray(x["t_c2w"], np.float32) for x in seg], N))
        Rw2c = Rc2w.transpose(-1, -2)
        scale_p = t([float(s["scales"]["p"]) for s in setups])
        scale_rw = t([float(s["scales"]["rw"]) for s in setups])
        scale_ra = t([float(s["scales"]["ra"]) for s in setups])
        step_p = t([s["step_p"] for s in setups])
        step_rw = t([s["step_rw"] for s in setups])
        step_art = t([s["step_art"] for s in setups])
        control_scale = t(np.stack([np.maximum(control_lever * float(s["scales"]["ra"]), 1e-5) for s in setups]))
        D4 = max(N - 4, 0)
        adaptive_finger = t(_pad([s["adaptive_finger"] for s in setups], D4)) if D4 else None
        adaptive_wrist = t(_pad([s["adaptive_wrist"] for s in setups], D4)) if D4 else None
        hf_position = t(_pad([s["jitter_components"]["position"][2:-2] for s in setups], D4)) if D4 else None
        hf_wrist = t(_pad([s["jitter_components"]["wrist_rotation"][2:-2] for s in setups], D4)) if D4 else None
        hf_finger = t(_pad([s["jitter_components"]["finger_rotation"][2:-2] for s in setups], D4)) if D4 else None
        has_jitter = t([bool(s["jitter"].any()) for s in setups])
        d2_valid = t(np.arange(max(N - 2, 0))[None, :] < (n_b[:, None] - 2))
        d2_count = d2_valid.sum(1).clamp_min(1.0)
        Rw0 = aa_to_rotmat(rw0.reshape(-1, 3)).reshape(B, N, 3, 3)
        Ra0 = aa_to_rotmat(art0.reshape(-1, 3)).reshape(B, N, 15, 3, 3)
        mono_b, mono_t = torch.nonzero(mono, as_tuple=True)
        sp, srw, sra = scale_p[:, None, None], scale_rw[:, None, None, None], scale_ra[:, None, None, None, None]

        dp = torch.nn.Parameter(torch.zeros_like(p0))
        drw = torch.nn.Parameter(torch.zeros_like(rw0))
        dart = torch.nn.Parameter(torch.zeros_like(art0))
        opt = torch.optim.Adam(
            [{"params": [dp], "lr": config.lr_position}, {"params": [drw, dart], "lr": config.lr_rotation}]
        )

        def weighted(energy, weight, dims):
            return (energy * weight).sum(dims) / weight.sum(dims).clamp_min(1.0)

        last = [{} for _ in batch]
        for iteration in range(config.iterations):
            opt.zero_grad(set_to_none=True)
            p = p0 + step_p[:, None, None] * dp
            rw = rw0 + step_rw[:, None, None] * drw
            art = art0 + step_art[:, None, None, None] * dart
            Rw = aa_to_rotmat(rw.reshape(-1, 3)).reshape(B, N, 3, 3)
            Ra = aa_to_rotmat(art.reshape(-1, 3)).reshape(B, N, 15, 3, 3)
            stereo_float = stereo.float()
            mono_float = mono.float()
            rw_err = ((Rw - Rw0) / srw).square().mean((-2, -1))
            ra_err = ((Ra - Ra0) / sra).square().mean((-2, -1))
            data_p = weighted(((p - p0) / sp).square().mean(-1), position_rel * stereo_float, 1)
            data_rw = weighted(rw_err, wrist_rel * stereo_float, 1)
            data_ra = weighted(ra_err, finger_rel * stereo_float[..., None], (1, 2))
            mono_pose = config.mono_pose_weight * (
                weighted(rw_err, wrist_rel * mono_float, 1)
                + weighted(ra_err, finger_rel * mono_float[..., None], (1, 2))
            )
            zero = torch.zeros(B, dtype=dtype, device=dev)
            acc = high = finger_d4 = finger_chain_d4 = finger_control_d4 = wrist_d4 = zero
            if N >= 3:
                acc = (
                    (((_d2_t(p) / sp).square().mean(-1) * d2_valid).sum(1) / d2_count)
                    + (((_d2_t(Rw) / srw).square().mean((-2, -1)) * d2_valid).sum(1) / d2_count)
                    + (((_d2_t(Ra) / sra).square().mean((-3, -2, -1)) * d2_valid).sum(1) / d2_count)
                )
            if N >= 5:
                d4p, d4rw, d4ra = _d4_t(p), _d4_t(Rw), _d4_t(Ra)
                finger_d4 = weighted((d4ra / sra).square().mean((-2, -1)), adaptive_finger, (1, 2))
                cumulative = chain_cumulative_rotation_matrices(Ra)
                finger_chain_d4 = weighted(
                    (_d4_t(cumulative) / sra).square().mean((-2, -1)), adaptive_finger * level_weight, (1, 2)
                )
                control = finger_chain_control_points(cumulative, rest_joints)
                finger_control_d4 = weighted(
                    (_d4_t(control) / control_scale[:, None, :, None]).square().mean(-1),
                    adaptive_finger * control_level_weight,
                    (1, 2),
                )
                wrist_d4 = weighted((d4rw / srw).square().mean((-2, -1)), adaptive_wrist, 1)
                high = has_jitter.float() * (
                    weighted((d4p / sp).square().mean(-1), hf_position, 1)
                    + weighted((d4rw / srw).square().mean((-2, -1)), hf_wrist, 1)
                    + weighted((d4ra / sra).square().mean((-2, -1)), hf_finger, (1, 2))
                )
            reproj = zero
            if len(mono_b):
                joints_l, _ = mano_local(
                    mano,
                    beta_t,
                    torch.zeros((len(mono_b), 3), dtype=dtype, device=dev),
                    art[mono_b, mono_t].reshape(len(mono_b), 45),
                    torch.full((len(mono_b),), mirror, dtype=dtype, device=dev),
                )
                joints_l = joints_l - joints_l[:, :1]
                joints_w = torch.einsum("tij,tkj->tki", Rw[mono_b, mono_t], joints_l) + p[mono_b, mono_t, None]
                joints_c = torch.einsum("tij,tkj->tki", Rw2c[mono_b, mono_t], joints_w - tc2w[mono_b, mono_t, None])
                z = joints_c[..., 2].clamp_min(1e-4)
                uv = torch.stack(
                    [kt[0, 0] * joints_c[..., 0] / z + kt[0, 2], kt[1, 1] * joints_c[..., 1] / z + kt[1, 2]], -1
                )
                residual = (uv - mono_uv[mono_b, mono_t]) / max(float(sigma_px), 1e-3)
                point_loss = torch.nn.functional.smooth_l1_loss(
                    residual, torch.zeros_like(residual), reduction="none"
                ).sum(-1)
                weights = mono_mask[mono_b, mono_t].float() * mono_conf[mono_b, mono_t, None]
                num = torch.zeros(B, dtype=dtype, device=dev).index_add(0, mono_b, (point_loss * weights).sum(-1))
                den = torch.zeros(B, dtype=dtype, device=dev).index_add(0, mono_b, weights.sum(-1))
                reproj = num / den.clamp_min(1.0)
            loss = (
                data_p
                + data_rw
                + data_ra
                + mono_pose
                + reproj
                + config.acceleration_weight * acc
                + config.high_frequency_weight * high
                + config.finger_d4_weight * finger_d4
                + config.finger_chain_d4_weight * finger_chain_d4
                + config.finger_control_d4_weight * finger_control_d4
                + config.wrist_d4_weight * wrist_d4
            )
            loss.sum().backward()
            norm = (
                dp.grad.square().sum((1, 2)) + drw.grad.square().sum((1, 2)) + dart.grad.square().sum((1, 2, 3))
            ).sqrt()
            coef = (20.0 / (norm + 1e-6)).clamp(max=1.0)  # each segment's gradient clipped to norm 20
            dp.grad.mul_(coef[:, None, None])
            drw.grad.mul_(coef[:, None, None])
            dart.grad.mul_(coef[:, None, None, None])
            opt.step()
            if iteration in (0, config.iterations - 1):
                values = {
                    k: v.detach().cpu().numpy().tolist()
                    for k, v in (
                        ("loss", loss),
                        ("reprojection", reproj),
                        ("acceleration", acc),
                        ("high_frequency", high),
                    )
                }
                for j in range(B):
                    last[j][f"iteration_{iteration}"] = {k: float(v[j]) for k, v in values.items()}

        with torch.no_grad():
            p_out = (p0 + step_p[:, None, None] * dp).cpu().numpy().astype(np.float64)
            rw_out = (rw0 + step_rw[:, None, None] * drw).cpu().numpy().astype(np.float64)
            art_out = (art0 + step_art[:, None, None, None] * dart).cpu().numpy().astype(np.float64)
        for j, i in enumerate(batch):
            s = setups[j]
            n = s["n"]
            art_np, filter_stats = _finger_filter(art_out[j, :n], s["finger_rel"], config)
            stats = {
                "iterations": config.iterations,
                "jitter": s["jitter_stats"],
                "scales": s["scales"],
                "weak_jitter_anchors": int(s["weak_jitter_anchor"].sum()),
                "adaptive_temporal": s["adaptive_stats"],
                "finger_zero_phase_filter": filter_stats,
                **last[j],
            }
            results[i] = (p_out[j, :n], rw_out[j, :n], art_np, s["jitter"], stats)
    return results
