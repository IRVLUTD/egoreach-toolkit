from __future__ import annotations

import numpy as np

STANDARD_GRAVITY = 9.80665
#: largest relative deviation of the mean specific force from STANDARD_GRAVITY
G_TOLERANCE = 0.15
UP = np.array([0.0, 0.0, 1.0])


def align_to_up(g_hat: np.ndarray, up=UP) -> tuple[np.ndarray, float]:
    """Rotation (3, 3) taking unit vector g_hat onto `up`, and the cosine of their angle."""
    u = np.asarray(up, np.float64)
    u = u / np.linalg.norm(u)
    v = np.cross(g_hat, u)
    c = float(np.dot(g_hat, u))
    if np.linalg.norm(v) < 1e-9:  # (anti)parallel: a 180 deg rotation, never the reflection -I
        perp = np.cross(u, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-9:
            perp = np.cross(u, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return (np.eye(3) if c > 0 else 2.0 * np.outer(perp, perp) - np.eye(3)), c
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], np.float64)
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c)), c


def estimate(
    R_c2w: np.ndarray,
    frame_t_s: np.ndarray,
    imu_t_s: np.ndarray,
    accel: np.ndarray,
    R_cam_imu: np.ndarray,
    timeshift_cam_imu_s: float = 0.0,
    window_s: float = 30.0,
    up=UP,
):
    """Gravity alignment from the accelerometer over the first `window_s` seconds.

    In:  R_c2w (T, 3, 3) at frame_t_s (T,) s; IMU times imu_t_s (N,) s, accel (N, 3) m/s^2; R_cam_imu (3, 3).
    Out: (R_align (3, 3), or None on failure; stats dict, with "error" on failure).
    """
    from scipy.spatial.transform import Rotation as Rot
    from scipy.spatial.transform import Slerp

    ts_f = np.asarray(frame_t_s, np.float64) + float(timeshift_cam_imu_s)  # frame times on the IMU clock
    if len(ts_f) != len(R_c2w) or len(ts_f) < 2:
        return None, {"error": "need one timestamp per pose and at least two poses"}
    t0 = float(ts_f[0])
    t1 = min(t0 + window_s, float(ts_f[-1]))
    ts, acc = np.asarray(imu_t_s, np.float64), np.asarray(accel, np.float64)
    sel = (ts >= t0) & (ts <= t1) & (np.linalg.norm(acc, axis=1) > 1e-9)
    if sel.sum() < 3:
        return None, {"error": f"fewer than 3 IMU samples in the first {window_s:g} s"}
    att = Slerp(ts_f, Rot.from_matrix(np.asarray(R_c2w, np.float64)))(ts[sel])
    a_w = att.apply(acc[sel] @ np.asarray(R_cam_imu, np.float64).T)  # specific force (points up), world
    g = a_w.mean(0)
    gn = float(np.linalg.norm(g))
    if gn < 1e-6:
        return None, {"error": "degenerate (near-zero) mean specific force"}
    g_hat = g / gn
    spread = np.degrees(np.arccos(np.clip((a_w / np.linalg.norm(a_w, axis=1)[:, None]) @ g_hat, -1, 1)))
    R_align, c = align_to_up(g_hat, up)
    stats = {
        "g_norm": gn,
        "n_samples": int(sel.sum()),
        "window_s": t1 - t0,
        "tilt_deg": float(np.degrees(np.arccos(np.clip(c, -1, 1)))),
        "spread_p50_deg": float(np.median(spread)),
        "spread_p90_deg": float(np.percentile(spread, 90)),
    }
    if not (1 - G_TOLERANCE) * STANDARD_GRAVITY <= gn <= (1 + G_TOLERANCE) * STANDARD_GRAVITY:
        stats["error"] = (
            f"mean specific force {gn:.2f} m/s^2, expected ~{STANDARD_GRAVITY:.2f}: the IMU units or "
            "T_left_imu are likely wrong"
        )
        return None, stats
    return R_align, stats


def apply(R_c2w: np.ndarray, t_c2w: np.ndarray, R_align: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Poses (R_c2w (T, 3, 3), t_c2w (T, 3)) -> the same poses in the gravity-aligned world."""
    R_align = np.asarray(R_align, np.float64)
    return R_align @ np.asarray(R_c2w, np.float64), np.asarray(t_c2w, np.float64) @ R_align.T
