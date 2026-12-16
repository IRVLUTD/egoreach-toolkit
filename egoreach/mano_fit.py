from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.special import ndtri

from .mano import (
    MANO15_ENDPOINT_OP21,
    MANO15_ORIGIN_OP21,
    MANO16_PARENTS,
    MANO16_TERMINAL,
    OP21_BONES,
    OP21_PALM,
    OP21_PALM_BONES,
    OP21_TIPS,
    OP21_TO_MANO16,
    TIP_SPECS,
    TIP_VERTICES,
)

PARENTS = MANO16_PARENTS
NB = 10  # betas
D = 51  # per frame: 16 x 3 rotations + 3 wrist translation
SL_GROT, SL_FROT, SL_TRANS = slice(0, 3), slice(3, 48), slice(48, 51)

# Settings
ITERS_A = 30  # Gauss-Newton iterations, Stage A
ITERS_B = 25  # Stage B
N_SHAPE = 80  # frames in the shape solve
HUBER_SIGMA = 1.5  # Huber knee, in units of each joint's measured noise
SIGMA_VEL = {"gr": 0.250, "fr": 0.250, "t": 0.030}  # per frame: wrist rotation, finger rotation (rad), wrist (m)
SIGMA_ACC = {"gr": 0.060, "fr": 0.060, "t": 0.004}  # per frame^2
SIGMA_PRIOR_LOOSE = 1.20  # rad, Stage A's pose prior (the data should win there)
SIGMA_BETA_PRIOR = 1.0  # shape prior, per beta
BETA_CLIP = 4.0  # |beta| bound
TRUST_MAX = 6.0  # most a frame's temporal prior is tightened when its two views disagree
LRM_WEIGHT = 1.0  # weight of the two views' WiLoR disagreement in a frame's keypoint noise
DY_QUANTILE = 0.995  # row-disagreement quantile above which the pairing gate reports a frame
GATE_FP_RATE = 1e-3  # false-positive rate of the robust gates
SPIKE_WINDOW = 5  # frames marked around a finger-rotation spike
#: joint reliability, and joint visibility from the stereo depth
RELIABILITY = {"mono_view_weight": 0.45, "metric_floor": 0.50, "min_quality": 0.05, "robust_z": 3.0902}
DEPTH_OCCLUSION = {
    "patch_radius_px": 3,
    "soft_mm": 8.0,
    "floor": 0.05,
    "median_window_frames": 15,
    "min_occluded_run_frames": 5,
    "visibility_threshold": 0.20,
}
RELIABILITY_CONVENTION = "op21_step06_evidence_depth_visibility_to_mano15_lever_v2"

#: OP21 joint -> the MANO16 joint whose bone moves it (fingertips -> their distal joint)
OP21_DRIVER = tuple(MANO16_TERMINAL[OP21_TIPS.index(i)] if v is None else v for i, v in enumerate(OP21_TO_MANO16))


# Rotations and the analytic MANO model
def rodrigues(v):
    """Axis-angle (..., 3) -> rotation matrices (..., 3, 3)."""
    shp = v.shape[:-1]
    v = v.reshape(-1, 3)
    th = np.linalg.norm(v, axis=1, keepdims=True)
    k = np.divide(v, th, out=np.zeros_like(v), where=th > 1e-12)
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    s, c = np.sin(th[:, 0]), np.cos(th[:, 0])
    a = 1 - c
    xy, xz, yz = kx * ky, kx * kz, ky * kz
    R = np.empty((len(v), 3, 3))
    R[:, 0, 0] = 1 + a * (-(kz * kz) - ky * ky)
    R[:, 1, 1] = 1 + a * (-(kz * kz) - kx * kx)
    R[:, 2, 2] = 1 + a * (-(ky * ky) - kx * kx)
    R[:, 0, 1] = -s * kz + a * xy
    R[:, 1, 0] = s * kz + a * xy
    R[:, 0, 2] = s * ky + a * xz
    R[:, 2, 0] = -s * ky + a * xz
    R[:, 1, 2] = -s * kx + a * yz
    R[:, 2, 1] = s * kx + a * yz
    R[th[:, 0] <= 1e-12] = np.eye(3)
    return R.reshape(*shp, 3, 3)


def log_so3(R):
    """Rotation matrices (..., 3, 3) -> axis-angle (..., 3)."""
    shp = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    tr = np.clip((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(tr)
    w = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    out = 0.5 * w
    ns = th >= 1e-6
    if ns.any():
        s = np.sin(th[ns])
        sc = np.where(np.abs(s) < 1e-8, 1e-8, s)
        out[ns] = w[ns] * (th[ns] / (2.0 * sc))[:, None]
    return out.reshape(*shp, 3)


class ManoModel:
    """MANO right-hand model in numpy with analytic Jacobians; OP21 keypoints, mirrored for a left hand."""

    @classmethod
    def from_manotorch_layer(cls, layer):
        """Copy a manotorch layer's template, blend shapes and joint regressor."""
        self = cls.__new__(cls)
        cpu = lambda value: value.detach().cpu().numpy()  # noqa: E731
        Jr = cpu(layer.th_J_regressor)
        self.v_template = np.asarray(cpu(layer.th_v_template[0]), np.float64)
        self.shapedirs = np.asarray(cpu(layer.th_shapedirs), np.float64)
        self.posedirs = np.asarray(cpu(layer.th_posedirs), np.float64)
        self.J_reg = np.asarray(Jr, np.float64)
        if tuple(int(x) for x in np.asarray(layer.kintree_parents)[1:]) != tuple(PARENTS[1:]):
            raise ValueError("unexpected MANO kinematic tree")
        self.J0 = self.J_reg @ self.v_template
        self.S = np.tensordot(self.J_reg, self.shapedirs, axes=([1], [0]))  # (16,3,10)
        tip_v = list(TIP_VERTICES)
        self.tip_v0 = self.v_template[tip_v]
        self.tip_S = self.shapedirs[tip_v]
        self.tip_pd = self.posedirs[tip_v]
        self.anc = {}
        for m in range(16):
            a, q = [], PARENTS[m]
            while q != -1:
                a.append(q)
                q = PARENTS[q]
            self.anc[m] = a
        self.deps = {}
        for op, mj in enumerate(OP21_TO_MANO16):
            if mj is not None:
                self.deps[op] = list(self.anc[mj])
        for op, mj, _ in TIP_SPECS:
            self.deps[op] = list(self.anc[mj]) + [mj]
        pairs = [(op, node) for op, nodes in self.deps.items() for node in nodes]
        self.dep_op = np.array([op for op, _ in pairs], np.int64)
        self.dep_node = np.array([node for _, node in pairs], np.int64)
        self.dep_cols = (3 * self.dep_node)[:, None] + np.arange(3)[None, :]
        return self

    def rest(self, beta):
        """betas (10,) -> rest-pose MANO16 joints (16, 3) and fingertip vertices (5, 3), m."""
        return self.J0 + self.S @ beta, self.tip_v0 + self.tip_S @ beta

    def _rest_op21(self, J, tip):
        """Rest joints and fingertips -> (21, 3) in OP21 order."""
        P = np.zeros((21, 3))
        for op, mj in enumerate(OP21_TO_MANO16):
            if mj is not None:
                P[op] = J[mj]
        for (op, _, _), tv in zip(TIP_SPECS, tip):
            P[op] = tv
        return P

    def bone_lengths(self, beta):
        """betas (10,) -> (20,) rest-pose OP21 bone lengths, m."""
        P = self._rest_op21(*self.rest(beta))
        return np.array([np.linalg.norm(P[c] - P[p]) for p, c in OP21_BONES])

    def bone_length_population_range(self, sd=3.0, n=20000, seed=0):
        """(20, 2) min, max OP21 bone length over betas sampled within +-sd."""
        rng = np.random.default_rng(seed)
        b = np.clip(rng.normal(0.0, 1.0, (n, NB)), -sd, sd)
        J = self.J0[None] + np.einsum("jdb,nb->njd", self.S, b)
        tip = self.tip_v0[None] + np.einsum("vdb,nb->nvd", self.tip_S, b)
        P = np.zeros((n, 21, 3))
        for op, mj in enumerate(OP21_TO_MANO16):
            if mj is not None:
                P[:, op] = J[:, mj]
        for k, (op, _, _) in enumerate(TIP_SPECS):
            P[:, op] = tip[:, k]
        L = np.stack([np.linalg.norm(P[:, c] - P[:, p], axis=-1) for p, c in OP21_BONES], 1)
        return np.stack([L.min(0), L.max(0)], 1)

    @staticmethod
    def _mirror(mirror, N):
        """(N, 3) per-frame axis signs: x = -1 where mirrored."""
        sgn = np.where(np.asarray(mirror), -1.0, 1.0).reshape(-1)
        if sgn.size == 1:
            sgn = np.repeat(sgn, N)
        return np.stack([sgn, np.ones(N), np.ones(N)], -1)

    def fk(self, beta, rotvec, t_wrist, mirror):
        """Forward kinematics.

        In:  beta (10,), rotvec (N, 16, 3), t_wrist (N, 3) m, mirror (True for a left hand).
        Returns keypoints (N, 21, 3) in metres and the state used by the Jacobians (G, Q, q).
        """
        N = len(rotvec)
        J, tip = self.rest(beta)
        R = rodrigues(rotvec)
        feat = (R[:, 1:] - np.eye(3)).reshape(N, -1)
        tipv = tip[None] + np.einsum("vdf,nf->nvd", self.tip_pd, feat)
        G = np.zeros((N, 16, 3, 3))
        Q = np.zeros((N, 16, 3))  # joints relative to the wrist
        G[:, 0] = R[:, 0]
        for j in range(1, 16):
            p = PARENTS[j]
            Q[:, j] = Q[:, p] + G[:, p] @ (J[j] - J[p])
            G[:, j] = G[:, p] @ R[:, j]
        q = np.zeros((N, 21, 3))
        for op, mj in enumerate(OP21_TO_MANO16):
            if mj is not None:
                q[:, op] = Q[:, mj]
        for k, (op, mj, _) in enumerate(TIP_SPECS):
            q[:, op] = Q[:, mj] + (G[:, mj] @ (tipv[:, k] - J[mj])[:, :, None])[:, :, 0]
        M = self._mirror(mirror, N)
        return t_wrist[:, None, :] + q * M[:, None, :], G, Q, q

    def dkp_drot(self, G, Q, q, mirror):
        """(N, 21, 3, 51) Jacobian of the keypoints w.r.t. each frame's rotations and wrist position."""
        # Leaves out the tips' pose-blendshape term (sub-pixel); the residual itself is exact
        N = len(G)
        M = self._mirror(mirror, N)
        out = np.zeros((N, 21, 3, D))
        for c in range(3):
            out[:, :, c, 48 + c] = 1.0
        lever = q[:, self.dep_op] - Q[:, self.dep_node]
        axis = np.swapaxes(G[:, self.dep_node], -1, -2)
        turn = np.empty(axis.shape)
        turn[..., 0] = axis[..., 1] * lever[:, :, None, 2] - axis[..., 2] * lever[:, :, None, 1]
        turn[..., 1] = axis[..., 2] * lever[:, :, None, 0] - axis[..., 0] * lever[:, :, None, 2]
        turn[..., 2] = axis[..., 0] * lever[:, :, None, 1] - axis[..., 1] * lever[:, :, None, 0]
        turn *= M[:, None, None, :]
        out[:, self.dep_op[:, None], :, self.dep_cols] = turn.transpose(1, 2, 0, 3)
        return out

    def dkp_dbeta(self, G, mirror):
        """(N, 21, 3, 10) Jacobian of the keypoints w.r.t. betas."""
        N = len(G)
        M = self._mirror(mirror, N)
        dQ = np.zeros((N, 16, 3, NB))
        for j in range(1, 16):
            p = PARENTS[j]
            dQ[:, j] = dQ[:, p] + G[:, p] @ (self.S[j] - self.S[p])
        out = np.zeros((N, 21, 3, NB))
        for op, mj in enumerate(OP21_TO_MANO16):
            if mj is not None:
                out[:, op] = dQ[:, mj]
        for k, (op, mj, _) in enumerate(TIP_SPECS):
            out[:, op] = dQ[:, mj] + G[:, mj] @ (self.tip_S[k] - self.S[mj])
        return out * M[:, None, :, None]


# Stereo measurements, gates and initialisation
def triangulate(kL, kR, K, B):
    """Left/right pixels (..., 2) -> (points (..., 3) m in the left camera, disparity px)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    disp = kL[..., 0] - kR[..., 0]
    Z = fx * B / np.where(np.abs(disp) < 1e-6, np.nan, disp)
    return np.stack([(kL[..., 0] - cx) * Z / fx, (kL[..., 1] - cy) * Z / fy, Z], -1), disp


def tri_cov_trace(kL, kR, K, B, sigma_px):
    """Trace of a triangulated point's covariance, m^2, for keypoint noise sigma_px."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    disp = kL[..., 0] - kR[..., 0]
    Z = fx * B / np.where(np.abs(disp) < 1e-6, np.nan, disp)
    dZ = Z * Z / (fx * B)
    xn = (kL[..., 0] - cx) / fx
    yn = (kL[..., 1] - cy) / fy
    z0 = np.zeros_like(Z)
    dX = np.stack([Z / fx - xn * dZ, z0, xn * dZ], -1)
    dY = np.stack([-yn * dZ, Z / fy, yn * dZ], -1)
    dZr = np.stack([-dZ, z0, dZ], -1)
    return sigma_px**2 * ((dX**2).sum(-1) + (dY**2).sum(-1) + (dZr**2).sum(-1))


def estimate_sigma_px(kL, kR, ok):
    """Keypoint noise px from the two views' row disagreement, and the median row offset px."""
    dv = (kL[..., 1] - kR[..., 1])[ok]
    off = float(np.median(dv))
    mad = float(np.median(np.abs(dv - off)))
    return max(1.4826 * mad / np.sqrt(2.0), 1e-3), off


def estimate_sigma_px_per_joint(kL, kR, ok, sigma_pooled, min_obs=200):
    """(21,) keypoint noise px per joint; sigma_pooled where a joint has < min_obs pairs."""
    sig = np.full(21, sigma_pooled)
    dv = kL[..., 1] - kR[..., 1]
    for j in range(21):
        m = ok[:, j]
        if int(m.sum()) < min_obs:
            continue
        d = dv[m, j]
        sig[j] = max(1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0), 1e-3)
    return sig


def pairing_gate(kL, kR, pair_ok, K, B, sigma_px, fp_rate, mano, dy_quantile=DY_QUANTILE):
    """Frames whose two views are not one hand (negative disparity, impossible palm) -> (bad (T,), info)."""
    T = len(kL)
    z = float(ndtri(1.0 - fp_rate))
    has_pair = pair_ok.any(1)
    disp = kL[..., 0] - kR[..., 0]
    pos_frac = float((disp[pair_ok] > 0).mean()) if pair_ok.any() else 1.0
    t_neg = np.zeros(T, bool) if pos_frac < 0.5 else (pair_ok & (disp <= 0.0)).any(1)
    P3, _ = triangulate(kL, kR, K, B)
    trS = tri_cov_trace(kL, kR, K, B, sigma_px)
    rng_m = mano.bone_length_population_range()
    zb = np.full((T, len(OP21_PALM_BONES)), np.nan)
    for i, e in enumerate(OP21_PALM_BONES):
        p, c = OP21_BONES[e]
        m = pair_ok[:, p] & pair_ok[:, c] & np.isfinite(P3[:, p]).all(-1) & np.isfinite(P3[:, c]).all(-1)
        L = np.linalg.norm(P3[:, c] - P3[:, p], axis=-1)
        lo, hi = rng_m[e]
        excess = np.maximum.reduce([lo - L, L - hi, np.zeros_like(L)])
        sd = np.sqrt(np.maximum(trS[:, p] + trS[:, c], 1e-12))
        zb[m, i] = (excess / sd)[m]
    z_anat = np.zeros(T)
    hz = np.isfinite(zb).any(1)
    if hz.any():
        z_anat[hz] = np.nanmedian(zb[hz], axis=1)
    t_anat = has_pair & (z_anat > z)
    dy = np.abs(kL[..., 1] - kR[..., 1])
    dy_med = np.full(T, np.inf)
    if has_pair.any():
        dy_med[has_pair] = np.nanmedian(np.where(pair_ok, dy, np.nan)[has_pair], axis=1)
    fin = np.isfinite(dy_med)
    dy_thresh = float(np.quantile(dy_med[fin], dy_quantile)) if fin.any() else np.inf
    t_dy = fin & (dy_med > dy_thresh)
    bad = has_pair & (t_neg | t_anat)
    info = {
        "no_stereo_pair": int((~has_pair).sum()),
        "n_bad": int(bad.sum()),
        "n_negative_disparity": int((has_pair & t_neg).sum()),
        "n_anatomy": int(t_anat.sum()),
        "n_dy_reported": int(t_dy.sum()),
        "dy_thresh_px": round(dy_thresh, 4),
        "disparity_positive_frac": round(pos_frac, 5),
    }
    return bad, info


def seed_wrist(P3, disp, min_disp, idx, valid=None):
    """Wrist positions (len(idx), 3) m from triangulation, gaps interpolated; None if none is usable."""
    tw = P3[idx, 0].copy()
    usable = np.isfinite(tw).all(-1) & (disp[idx, 0] > min_disp) & (tw[:, 2] > 0)
    if valid is not None:
        usable &= np.asarray(valid, bool).reshape(-1)
    if not usable.any():
        return None
    if not usable.all():
        gi = np.where(usable)[0]
        for c in range(3):
            tw[:, c] = np.interp(np.arange(len(idx)), gi, tw[gi, c])
    return tw


def measure_pose_prior(rot_fit, rot_init):
    """Spread of the fitted vs WiLoR rotations -> ({gr, fr} sigma, rad; global-orientation offset (3,))."""
    CHI3_MEDIAN = 1.5382
    dR = np.einsum("njab,njac->njbc", rodrigues(rot_init), rodrigues(rot_fit))
    d = log_so3(dR)
    off = np.median(d[:, 0], axis=0)
    Roff = rodrigues(off[None])[0]
    resid_g = log_so3(np.einsum("ba,nbc->nac", Roff, dR[:, 0]))
    out = {}
    for name, a in (("gr", np.linalg.norm(resid_g, axis=-1)), ("fr", np.linalg.norm(d[:, 1:], axis=-1).ravel())):
        a = a[np.isfinite(a)]
        sd = float(np.median(a)) / CHI3_MEDIAN if len(a) else 0.2
        out[name] = float(np.clip(sd, 1e-3, np.pi))
    return out, off


def orientation_sigma_deg(mano, beta, rot, t_w, mirror, sup_left, K, B, sigma_px, chunk=256):
    """(T,) wrist-orientation uncertainty from the left-view reprojection, deg (inf: unobservable)."""
    T = len(rot)
    out = np.full(T, np.inf)
    ok = np.isfinite(rot).all(-1).all(-1) & np.isfinite(t_w).all(-1) & (sup_left.sum(1) >= 2)
    idx = np.where(ok)[0]
    Ff_reg = np.eye(45) / (1.20**2)
    for c0 in range(0, len(idx), chunk):
        sl = idx[c0 : c0 + chunk]
        kp, G, Q, q = mano.fk(beta, rot[sl], t_w[sl], mirror)
        _, dp = project_both(kp, K, B)
        dkr = mano.dkp_drot(G, Q, q, mirror)
        J = np.einsum("nkad,nkdp->nkap", dp, dkr)[:, :, 0:2, :]
        for i, t in enumerate(sl):
            v = np.where(sup_left[t])[0]
            Jg = J[i][v][:, :, 0:3].reshape(-1, 3)
            Jf = J[i][v][:, :, 3:48].reshape(-1, 45)
            A = Jg.T @ Jg
            S = A - Jg.T @ Jf @ np.linalg.solve(Jf.T @ Jf + Ff_reg, Jf.T @ Jg)
            smin = np.sqrt(max(float(np.linalg.eigvalsh(S).min()), 0.0))
            out[t] = np.degrees(sigma_px / smin) if smin > 1e-9 else np.inf
    return out


def select_shape_frames(stereo_count, lrm_mm, n_shape, fp_rate):
    """Up to n_shape frames with many stereo joints and low two-view disagreement -> (indices, info)."""
    finite = np.isfinite(lrm_mm)
    if not finite.any():
        return np.empty(0, np.int64), {"error": "no finite left/right comparison"}
    centre = float(np.median(lrm_mm[finite]))
    scale = 1.4826 * float(np.median(np.abs(lrm_mm[finite] - centre)))
    z = float(ndtri(1.0 - fp_rate))
    threshold = centre + z * max(scale, 1e-6)
    min_stereo = 19
    eligible = np.where(finite & (lrm_mm <= threshold) & (stereo_count >= min_stereo))[0]
    if len(eligible) < 40:
        min_stereo = 15
        eligible = np.where(finite & (lrm_mm <= threshold) & (stereo_count >= min_stereo))[0]
    info = {
        "center_mm": centre,
        "scale_mm": scale,
        "threshold_mm": threshold,
        "min_stereo": min_stereo,
        "eligible": int(len(eligible)),
    }
    if not len(eligible):
        return eligible, info
    groups = np.array_split(eligible, min(int(n_shape), len(eligible)))
    pick = np.array([g[np.nanargmin(lrm_mm[g])] for g in groups if len(g)], np.int64)
    info["selected"] = int(len(pick))
    return pick, info


def temporal_instability(rot, kp3d, Rc2w, tc2w):
    """Per frame: wrist and median finger rotation change to the next frame (deg), keypoint 2nd difference (mm)."""
    T = len(rot)
    fin = np.isfinite(rot).all(-1).all(-1)
    R = rodrigues(np.nan_to_num(rot))
    R = R.copy()
    R[:, 0] = np.einsum("nab,nbc->nac", Rc2w, R[:, 0])
    kp3d = np.einsum("nab,njb->nja", Rc2w, np.nan_to_num(kp3d)) + tc2w[:, None, :]
    kp3d = np.where(np.isfinite(rot).all(-1).all(-1)[:, None, None], kp3d, np.nan)
    dg, df, jit = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
    pair = fin[:-1] & fin[1:]
    if pair.any():
        idx = np.where(pair)[0]
        dg[idx] = np.degrees(np.linalg.norm(log_so3(np.einsum("nab,nac->nbc", R[idx, 0], R[idx + 1, 0])), axis=-1))
        d = log_so3(np.einsum("njab,njac->njbc", R[idx, 1:], R[idx + 1, 1:]))
        df[idx] = np.degrees(np.median(np.linalg.norm(d, axis=-1), axis=1))
    f3 = np.isfinite(kp3d).all(-1).all(-1)
    tri = f3[:-2] & f3[1:-1] & f3[2:]
    if tri.any():
        i = np.where(tri)[0]
        jit[i + 1] = np.linalg.norm(kp3d[i + 2] - 2 * kp3d[i + 1] + kp3d[i], axis=-1).mean(-1) * 1000
    return dg, df, jit


def unstable_frames(d_fing, win=SPIKE_WINDOW, fp_rate=GATE_FP_RATE):
    """Robust outlier test on finger rotation changes -> (mask (T,), threshold deg)."""
    v = np.where(np.isfinite(d_fing), d_fing, np.nan)
    f = np.isfinite(v)
    if f.sum() < 50:
        return np.zeros(len(v), bool), np.inf
    c = float(np.nanmedian(v[f]))
    sd = 1.4826 * float(np.nanmedian(np.abs(v[f] - c)))
    thr = c + float(ndtri(1.0 - fp_rate)) * sd
    hit = f & (v > thr)
    mask = np.zeros(len(v), bool)
    for i in np.where(hit)[0]:
        mask[max(0, i - win // 2) : i + win // 2 + 1] = True
    return mask, thr


def project_both(P, K, B):
    """Points (..., 3) in the left camera -> ((..., 4) left u, v, right u, v px; Jacobian (..., 4, 3))."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    Zs = np.where(np.abs(Z) < 1e-3, 1e-3, Z)
    z0 = np.zeros_like(Zs)
    pred = np.stack([fx * X / Zs + cx, fy * Y / Zs + cy, fx * (X - B) / Zs + cx, fy * Y / Zs + cy], -1)
    d = np.stack(
        [
            np.stack([fx / Zs, z0, -fx * X / Zs**2], -1),
            np.stack([z0, fy / Zs, -fy * Y / Zs**2], -1),
            np.stack([fx / Zs, z0, -fx * (X - B) / Zs**2], -1),
            np.stack([z0, fy / Zs, -fy * Y / Zs**2], -1),
        ],
        -2,
    )
    return pred, d


def second_diff_mm(kp):
    """(median, p99) keypoint 2nd difference over runs of consecutive frames, mm."""
    good = np.isfinite(kp).all(-1).all(-1)
    idx = np.where(good)[0]
    if len(idx) < 3:
        return float("nan"), float("nan")
    runs, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if b == a + 1:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    v = [np.linalg.norm(kp[r][2:] - 2 * kp[r][1:-1] + kp[r][:-2], axis=-1).ravel() for r in runs if len(r) >= 3]
    if not v:
        return float("nan"), float("nan")
    v = np.concatenate(v) * 1000.0
    return float(np.median(v)), float(np.percentile(v, 99))


def clip_segments(clip_id, n_frames):
    """clip_id (T,) -> [(start, end)] per clip; raises if a clip is not contiguous."""
    ids = np.asarray(clip_id[:n_frames], np.int32)
    spans = []
    for cid in sorted(int(v) for v in np.unique(ids) if v >= 0):
        where = np.flatnonzero(ids == cid)
        start, end = int(where[0]), int(where[-1] + 1)
        if len(where) != end - start:
            raise ValueError(f"clip {cid} is not contiguous")
        spans.append((start, end))
    return spans


def fill_rotation_gaps(rotvec, observed):
    """Rotations (T, J, 3) with the unobserved frames slerped from the observed ones."""
    from scipy.spatial.transform import Rotation, Slerp

    out = np.asarray(rotvec, np.float64).copy()
    observed = np.asarray(observed, bool)
    known = np.flatnonzero(observed)
    query = np.flatnonzero(~observed)
    if len(known) == 0 or len(query) == 0:
        return out
    q = np.clip(query, known[0], known[-1])
    for joint in range(out.shape[1]):
        if len(known) == 1:
            out[query, joint] = out[known[0], joint]
            continue
        interp = Slerp(known.astype(float), Rotation.from_rotvec(out[known, joint]))
        out[query, joint] = interp(q.astype(float)).as_rotvec()
    return out


# Gauss-Newton
class _NormalEquationLayout:
    """Fixed sparsity pattern of the Gauss-Newton normal equations."""

    def __init__(self, n_frames, base, JtJ_reg, fit_beta):
        self.n = base + n_frames * D
        self.fit_beta = bool(fit_beta)
        frame0 = np.arange(n_frames)[:, None, None] * D + base
        block_rows = (frame0 + np.arange(D)[None, :, None] + np.zeros((1, 1, D), np.int64)).ravel()
        block_cols = (frame0 + np.zeros((1, D, 1), np.int64) + np.arange(D)[None, None, :]).ravel()
        rows, cols = [block_rows], [block_cols]
        if self.fit_beta:
            band_cols = (
                np.arange(n_frames)[:, None, None] * D
                + base
                + np.arange(D)[None, None, :]
                + np.zeros((1, NB, 1), np.int64)
            ).ravel()
            band_rows = (np.zeros((n_frames, 1, D), np.int64) + np.arange(NB)[None, :, None]).ravel()
            rows += [np.repeat(np.arange(NB), NB), band_rows, band_cols]
            cols += [np.tile(np.arange(NB), NB), band_cols, band_rows]
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        reg = JtJ_reg.tocoo()
        pattern = sp.csr_matrix(
            (np.ones(len(rows) + reg.nnz), (np.concatenate([rows, reg.row]), np.concatenate([cols, reg.col]))),
            shape=(self.n, self.n),
        )
        pattern.sum_duplicates()
        pattern.sort_indices()
        self.indptr, self.indices, self.nnz = pattern.indptr, pattern.indices, pattern.nnz
        n_block = n_frames * D * D
        self._idx_block = self._positions(pattern, rows[:n_block], cols[:n_block])
        self._idx_beta = self._positions(pattern, rows[n_block:], cols[n_block:]) if self.fit_beta else None
        self._idx_reg = self._positions(pattern, reg.row, reg.col)
        self._reg_vals = np.ascontiguousarray(reg.data)
        self._idx_diag = self._positions(pattern, np.arange(self.n), np.arange(self.n))

    @staticmethod
    def _positions(pattern, rows, cols):
        """Positions of (rows, cols) in the pattern's CSR data."""
        stride = pattern.shape[1]
        stored = np.repeat(np.arange(pattern.shape[0]), np.diff(pattern.indptr)).astype(np.int64) * stride
        stored += pattern.indices
        want = rows.astype(np.int64) * stride + cols
        idx = np.searchsorted(stored, want)
        if not np.array_equal(stored[idx], want):
            raise RuntimeError("normal-equation layout lost an entry")
        return idx.astype(np.int32)

    def assemble(self, blocks, beta_blocks=None):
        """CSR data of the normal matrix: per-frame blocks, beta blocks, regularisers."""
        data = np.zeros(self.nnz)
        data[self._idx_block] = blocks.reshape(-1)
        if self.fit_beta:
            data[self._idx_beta] = beta_blocks
        data[self._idx_reg] += self._reg_vals
        return data

    def damped(self, data, lam):
        """The normal matrix with lam added to its diagonal, as CSC."""
        damped = data.copy()
        damped[self._idx_diag] += lam
        return sp.csc_matrix((damped, self.indices, self.indptr), shape=(self.n, self.n))


def _solve(A, b, fit_beta):
    """Solve A x = b, betas eliminated last."""
    n = A.shape[0]
    if fit_beta:
        perm = np.r_[NB:n, :NB]
        x = spl.spsolve(A[perm][:, perm].tocsc(), np.ascontiguousarray(b[perm]), permc_spec="NATURAL")
        out = np.empty_like(x)
        out[perm] = x
        return out
    return spl.spsolve(A.tocsc(), np.ascontiguousarray(b), permc_spec="NATURAL")


def gauss_newton(mano, mirror, obs, w_obs, rot, t_w, beta, K, B, cfg, fit_beta):
    """Levenberg-Marquardt fit of MANO to stereo keypoints.

    In:  obs (N, 21, 4) left u, v, right u, v px, w_obs (N, 21, 4) weights, initial rot (N, 16, 3), t_w (N, 3) m,
         beta (10,); cfg: iterations, Huber knee, priors, temporal sigmas, optional trust (N,) and R_c2w, t_c2w.
    Out: {beta, rot, t_w, kp3d (N, 21, 3), px (mean reprojection error), iters, cost_data, cost_reg, n_data}.
    """
    N = len(rot)
    base = NB if fit_beta else 0
    rot0 = rot.copy()
    huber = cfg["huber_px"]
    sb = cfg["sigma_beta_prior"]
    sprior = np.empty(48)
    sprior[SL_GROT] = cfg["sigma_prior_gr"]
    sprior[SL_FROT] = cfg["sigma_prior_fr"]
    sc_v, sc_a = np.empty(D), np.empty(D)
    for sl, key in ((SL_GROT, "gr"), (SL_FROT, "fr"), (SL_TRANS, "t")):
        sc_v[sl] = 1.0 / cfg[f"sigma_vel_{key}"]
        sc_a[sl] = 1.0 / cfg[f"sigma_acc_{key}"]

    Rw = cfg.get("R_c2w")
    world = Rw is not None
    tr = cfg.get("trust")
    tr = np.ones(N) if tr is None else np.asarray(tr, float).reshape(-1)[:N]
    rows, cols, vals, nr = [], [], [], 0
    n_vel = 0
    for stencil, sc in ((((0, -1.0), (1, 1.0)), sc_v), (((0, 1.0), (1, -2.0), (2, 1.0)), sc_a)):
        span = stencil[-1][0]
        for i in range(N - span):
            g = float(np.max(tr[i : i + span + 1]))  # the least-trusted endpoint tightens the link
            for k in range(48):
                for off, co in stencil:
                    rows.append(nr)
                    cols.append(base + (i + off) * D + k)
                    vals.append(co * sc[k] * g)
                nr += 1
            for c in range(3):
                for off, co in stencil:
                    f = i + off
                    if world:
                        for qq in range(3):
                            rows.append(nr)
                            cols.append(base + f * D + 48 + qq)
                            vals.append(co * Rw[f][c, qq] * sc[48 + c] * g)
                    else:
                        rows.append(nr)
                        cols.append(base + f * D + 48 + c)
                        vals.append(co * sc[48 + c] * g)
                nr += 1
        if n_vel == 0:
            n_vel = nr
    for i in range(N):
        for k in range(48):
            rows.append(nr)
            cols.append(base + i * D + k)
            vals.append(1.0 / sprior[k])
            nr += 1
    if fit_beta:
        for k in range(NB):
            rows.append(nr)
            cols.append(k)
            vals.append(1.0 / sb)
            nr += 1
    Jreg = sp.csr_matrix((vals, (rows, cols)), shape=(nr, base + N * D))
    JtJ_reg = (Jreg.T @ Jreg).tocsc()
    layout = _NormalEquationLayout(N, base, JtJ_reg, fit_beta)
    R0m_prior = rodrigues(rot0)
    gain_vel = np.maximum(tr[:-1], tr[1:])[:, None] if N > 1 else np.zeros((0, 1))
    gain_acc = np.maximum(np.maximum(tr[:-2], tr[1:-1]), tr[2:])[:, None] if N > 2 else np.zeros((0, 1))

    def eval_regularizers(rot_c, t_c, beta_c):
        out = np.zeros(nr)
        Rm_c = rodrigues(rot_c)
        if world:
            Rm_w_c = Rm_c.copy()
            Rm_w_c[:, 0] = np.einsum("nab,nbc->nac", Rw, Rm_c[:, 0])
            pw_c = np.einsum("nab,nb->na", Rw, t_c) + cfg["t_c2w"]
        if N > 1:
            vel_r_c = log_so3(np.einsum("njab,njac->njbc", Rm_c[:-1], Rm_c[1:]))
            vel_t_c = pw_c[1:] - pw_c[:-1] if world else t_c[1:] - t_c[:-1]
        else:
            vel_r_c, vel_t_c = np.zeros((0, 16, 3)), np.zeros((0, 3))
        if world and N > 1:
            vel_r_c[:, 0] = log_so3(np.einsum("nab,nbc->nac", Rm_w_c[:-1, 0].transpose(0, 2, 1), Rm_w_c[1:, 0]))
        p = 0
        if N > 1:
            vel = np.concatenate([vel_r_c.reshape(N - 1, 48), vel_t_c], axis=1)
            out[p : p + (N - 1) * D] = (vel * sc_v * gain_vel).reshape(-1)
            p += (N - 1) * D
        if N > 2:
            acc = np.concatenate([(vel_r_c[1:] - vel_r_c[:-1]).reshape(N - 2, 48), vel_t_c[1:] - vel_t_c[:-1]], axis=1)
            out[p : p + (N - 2) * D] = (acc * sc_a * gain_acc).reshape(-1)
            p += (N - 2) * D
        out[p : p + N * 48] = (log_so3(np.einsum("njab,njac->njbc", R0m_prior, Rm_c)).reshape(N, 48) / sprior).reshape(
            -1
        )
        p += N * 48
        if fit_beta:
            out[p : p + NB] = beta_c / sb
        return out

    lam = cfg["lm_init"]
    hist = []
    for it in range(cfg["iters"]):
        kp, G, Q, q = mano.fk(beta, rot, t_w, mirror)
        pred, dp = project_both(kp, K, B)
        res = pred - obs
        a = np.abs(res)
        W = w_obs * np.where(a <= huber, 1.0, np.sqrt(huber / np.maximum(a, 1e-9)))
        rd = (res * W).reshape(-1)
        dkr = mano.dkp_drot(G, Q, q, mirror)
        Jr = (dp @ dkr).reshape(N, 84, D) * W.reshape(N, 84, 1)
        Jb = None
        if fit_beta:
            dkb = mano.dkp_dbeta(G, mirror)
            Jb = (dp @ dkb).reshape(N, 84, NB) * W.reshape(N, 84, 1)
        Rm = rodrigues(rot)
        rreg = eval_regularizers(rot, t_w, beta)
        cd, cr = float(rd @ rd), float(rreg @ rreg)
        hist.append((cd, cr))
        JrT, rdN = Jr.transpose(0, 2, 1), rd.reshape(N, 84)
        g = np.zeros(base + N * D)
        g[base:] = (JrT @ rdN[:, :, None])[:, :, 0].reshape(-1)
        beta_blocks = None
        if fit_beta:
            JbT = Jb.transpose(0, 2, 1)
            cross = JbT @ Jr
            beta_blocks = np.concatenate([(JbT @ Jb).sum(0).reshape(-1), cross.reshape(-1), cross.reshape(-1)])
            g[:NB] = (JbT @ rdN[:, :, None])[:, :, 0].sum(0)
        A_data = layout.assemble(JrT @ Jr, beta_blocks)
        g += Jreg.T @ rreg

        accepted = False
        for _ in range(8):
            try:
                dx = _solve(layout.damped(A_data, lam), -g, fit_beta)
            except Exception:  # noqa: BLE001 -- a singular system: damp harder
                lam *= 10
                continue
            if not np.all(np.isfinite(dx)):
                lam *= 10
                continue
            b_n = beta + dx[:NB] if fit_beta else beta
            if fit_beta:
                b_n = np.clip(b_n, -cfg["beta_clip"], cfg["beta_clip"])
            dxr = dx[base:].reshape(N, D)
            rot_n = rot.copy()
            for j in range(16):
                rot_n[:, j] = log_so3(Rm[:, j] @ rodrigues(dxr[:, 3 * j : 3 * j + 3]))
            t_n = t_w + dxr[:, 48:]
            kp2, *_ = mano.fk(b_n, rot_n, t_n, mirror)
            pr2, _ = project_both(kp2, K, B)
            r2 = pr2 - obs
            a2 = np.abs(r2)
            W2 = w_obs * np.where(a2 <= huber, 1.0, np.sqrt(huber / np.maximum(a2, 1e-9)))
            cd2 = float(((r2 * W2).reshape(-1) ** 2).sum())
            rreg2 = eval_regularizers(rot_n, t_n, b_n)
            cr2 = float(rreg2 @ rreg2)
            if cd2 + cr2 <= (cd + cr) * (1.0 + 1e-9):
                beta, rot, t_w = b_n, rot_n, t_n
                lam = max(lam / 3.0, 1e-10)
                accepted = True
                break
            lam *= 5.0
        if not accepted:
            break
        if it > 1 and abs(sum(hist[-2]) - sum(hist[-1])) < cfg["tol"] * max(sum(hist[-1]), 1.0):
            break

    kp, *_ = mano.fk(beta, rot, t_w, mirror)
    pred, _ = project_both(kp, K, B)
    m = w_obs > 0
    px = float(np.abs((pred - obs)[m]).mean())
    return {
        "beta": beta,
        "rot": rot,
        "t_w": t_w,
        "kp3d": kp,
        "px": px,
        "iters": it + 1,
        "cost_data": hist[-1][0],
        "cost_reg": hist[-1][1],
        "n_data": int(m.sum()),
    }


# Reliability
def aligned_joint_error_mm(joints_by_view, valid):
    """Per-view joints (T, 2, 21, 3) -> (T, 21) error after rigid alignment, mm (NaN: not valid)."""
    joints = np.asarray(joints_by_view, np.float64)
    out = np.full((len(joints), 21), np.nan, np.float64)
    for t in np.flatnonzero(np.asarray(valid, bool)):
        x, y = joints[t, 0], joints[t, 1]
        xc, yc = x - x.mean(0), y - y.mean(0)
        u, _, vt = np.linalg.svd(xc.T @ yc)
        sign = np.sign(np.linalg.det(vt.T @ u.T))
        rot = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
        out[t] = np.linalg.norm(xc @ rot.T - yc, axis=-1) * 1000.0
    return out


def _consistency_reliability(error, valid, robust_z):
    """(T, 21) reliability in [0, 1] from a robust z-score of the two-view error."""
    error = np.asarray(error, np.float64)
    valid = np.asarray(valid, bool)
    out = np.ones_like(error)
    for joint in range(error.shape[1]):
        mask = valid[:, joint] & np.isfinite(error[:, joint])
        if mask.sum() < 10:
            continue
        values = error[mask, joint]
        centre = float(np.median(values))
        scale = max(1.4826 * float(np.median(np.abs(values - centre))), 1e-6)
        excess_z = np.maximum(error[:, joint] - centre, 0.0) / (max(robust_z, 1e-6) * scale)
        out[:, joint] = 1.0 / (1.0 + np.square(excess_z))
    return np.clip(np.nan_to_num(out, nan=1.0), 0.0, 1.0)


def op21_to_mano15_reliability(reliability21):
    """(..., 21) per-joint values -> (..., 15) per MANO finger rotation."""
    rel = np.asarray(reliability21, np.float64)
    parents = np.asarray(PARENTS)
    driver = np.asarray(OP21_DRIVER)
    tip = set(OP21_TIPS)
    out = np.zeros((*rel.shape[:-1], 15), np.float64)
    for local_index, mano_joint in enumerate(range(1, 16)):
        columns, weights = [], []
        for op_joint, descendant in enumerate(driver):
            distance, node = 0, int(descendant)
            while node >= 0 and node != mano_joint:
                node = int(parents[node])
                distance += 1
            if node != mano_joint:
                continue
            distance += int(op_joint in tip)
            columns.append(op_joint)
            weights.append(float((distance + 1) ** 2))
        weight = np.asarray(weights, np.float64)
        out[..., local_index] = np.sum(rel[..., columns] * weight, axis=-1) / weight.sum()
    return np.clip(out, 0.0, 1.0)


def _keep_long_true_runs(mask, minimum):
    """Mask with its True runs shorter than `minimum` frames cleared, per column."""
    out = np.asarray(mask, bool).copy()
    flat = out.reshape(len(out), -1)
    for column in range(flat.shape[1]):
        x = np.r_[False, flat[:, column], False]
        starts, ends = np.flatnonzero(~x[:-1] & x[1:]), np.flatnonzero(x[:-1] & ~x[1:])
        for start, end in zip(starts, ends):
            if end - start < minimum:
                flat[start:end, column] = False
    return flat.reshape(out.shape)


def mano15_segment_visibility(
    visibility21, *, threshold=0.2, min_occluded_run_frames=5, min_internal_visible_run_frames=45
):
    """(T, 21) joint visibility -> ((T, 15) bone visibility, (T, 15) observed)."""
    vis21 = np.asarray(visibility21, np.float64)
    segment = np.minimum(vis21[..., np.asarray(MANO15_ORIGIN_OP21)], vis21[..., np.asarray(MANO15_ENDPOINT_OP21)])
    hidden = _keep_long_true_runs(segment < threshold, max(1, int(min_occluded_run_frames)))
    flat = hidden.reshape(len(hidden), -1)
    minimum_visible = max(1, int(min_internal_visible_run_frames))
    for column in range(flat.shape[1]):
        x = np.r_[False, ~flat[:, column], False]
        starts, ends = np.flatnonzero(~x[:-1] & x[1:]), np.flatnonzero(x[:-1] & ~x[1:])
        for start, end in zip(starts, ends):
            bracketed = start > 0 and end < len(flat) and flat[start - 1, column] and flat[end, column]
            if bracketed and end - start < minimum_visible:
                flat[start:end, column] = True
    hidden = flat.reshape(hidden.shape)
    applied = np.where(hidden, segment, 1.0)
    return np.clip(applied, 0.0, 1.0).astype(np.float32), ~hidden


def stereo_fit_reliability(
    *,
    support_left,
    support_right,
    sigma_px,
    aligned_error_mm,
    disparity_px,
    min_disparity_px,
    config: Mapping[str, float] = RELIABILITY,
):
    """Per-joint reliability of the stereo fit -> {joint (T, 21), rotation (T, 15), position (T,)}."""
    mono_weight, metric_floor = float(config["mono_view_weight"]), float(config["metric_floor"])
    min_quality, robust_z = float(config["min_quality"]), float(config["robust_z"])
    left, right = np.asarray(support_left, bool), np.asarray(support_right, bool)
    stereo = left & right
    support = np.where(stereo, 1.0, np.where(left, mono_weight, 0.0))
    sigma = np.asarray(sigma_px, np.float64)
    reference = float(np.nanmedian(sigma[left])) if left.any() else 1.0
    noise = np.clip(reference / np.maximum(sigma, 1e-6), min_quality, 1.0)
    consistency = _consistency_reliability(aligned_error_mm, stereo, robust_z)
    disparity = np.asarray(disparity_px, np.float64)
    measurable = stereo & np.isfinite(disparity) & (disparity > min_disparity_px)
    depth = np.zeros_like(disparity)
    if measurable.any():
        reference_disp = float(np.nanmedian(disparity[measurable]))
        denominator = max(reference_disp - min_disparity_px, 1e-6)
        depth[measurable] = np.clip((disparity[measurable] - min_disparity_px) / denominator, 0.0, 1.0)
    metric = np.where(stereo, metric_floor + (1.0 - metric_floor) * depth, 1.0)
    joint = np.clip(np.nan_to_num(support * np.sqrt(noise * consistency) * metric), 0.0, 1.0)
    metric_joint = joint * stereo * depth
    count = stereo.sum(1)
    position = np.divide(metric_joint.sum(1), count, out=np.zeros(len(joint)), where=count > 0)
    return {"joint": joint, "rotation": op21_to_mano15_reliability(joint), "position": np.clip(position, 0.0, 1.0)}


def wrist_rotation_reliability(joint_reliability, sigma_theta_deg, valid):
    """(T,) wrist rotation reliability from the palm joints and the orientation sigma."""
    joint = np.asarray(joint_reliability, np.float64)
    sigma = np.asarray(sigma_theta_deg, np.float64)
    finite = np.asarray(valid, bool) & np.isfinite(sigma) & (sigma > 0)
    reference = float(np.median(sigma[finite])) if finite.any() else 1.0
    orientation = np.zeros(len(joint), np.float64)
    orientation[finite] = np.clip(reference / sigma[finite], 0.0, 1.0)
    palm = joint[:, np.asarray(OP21_PALM)].mean(1)
    return np.sqrt(np.clip(palm * orientation, 0.0, 1.0))


# Object visibility from step 01's depth
def object_tau_mm(n_joints: int = 21) -> np.ndarray:
    """(n_joints,) depth behind the observed surface before a joint counts as hidden, mm."""
    tau = np.full(n_joints, 20.0)
    tau[0] = 40.0
    for f in range(5):
        for p, v in enumerate((40.0, 26.0, 18.0, 12.0)):
            tau[1 + 4 * f + p] = v
    return tau


def stable_object_visibility(
    depth_gap_mm,
    depth_available,
    *,
    soft_mm,
    floor,
    median_window_frames,
    min_occluded_run_frames,
    visibility_threshold,
    force_visible_joints=(0,),
    **_,
):
    """Joint-to-surface depth gaps (T, ..., 21) mm -> {raw_visibility, smoothed_visibility, visibility, occluded}."""
    from scipy.ndimage import median_filter

    gap = np.asarray(depth_gap_mm, np.float64)
    available = np.asarray(depth_available, bool)
    excess = gap - object_tau_mm(21)
    logistic = 1.0 / (1.0 + np.exp(np.clip(excess / soft_mm, -60.0, 60.0)))
    raw = floor + (1.0 - floor) * logistic
    raw = np.where(available & np.isfinite(gap), raw, 1.0)
    raw[..., list(force_visible_joints)] = 1.0
    window = max(1, int(median_window_frames))
    if window % 2 == 0:
        window += 1
    smoothed = median_filter(raw, size=(window,) + (1,) * (raw.ndim - 1), mode="nearest")
    sustained = _keep_long_true_runs(smoothed < float(visibility_threshold), max(1, int(min_occluded_run_frames)))
    visibility = np.where(sustained, smoothed, 1.0)
    visibility[..., list(force_visible_joints)] = 1.0
    sustained[..., list(force_visible_joints)] = False
    return {
        "raw_visibility": raw.astype(np.float32),
        "smoothed_visibility": smoothed.astype(np.float32),
        "visibility": visibility.astype(np.float32),
        "occluded": sustained,
    }


def sample_joint_depth(depth_video, frame_idx, uv, *, patch_radius_px=3):
    """Step 01's median depth in a patch at each uv (T, ..., 2) px -> (depth (T, ...) m, available)."""
    from .disparity_video import iter_frames, read_meta

    meta = read_meta(depth_video)
    W, H = meta["image_size"]
    gw, gh = meta["grid_size"]
    sx, sy = gw / W, gh / H
    scale, fxb = float(meta["disparity_scale"]), meta["fx"] * meta["baseline_m"]
    points = np.asarray(uv, np.float64)
    sampled = np.full(points.shape[:-1], np.nan, np.float32)
    flat_out = sampled.reshape(len(frame_idx), -1)
    rx, ry = max(0, int(round(int(patch_radius_px) * sx))), max(0, int(round(int(patch_radius_px) * sy)))
    if sx == 1.0 and sy == 1.0:
        gu, gv = points[..., 0], points[..., 1]
    else:
        gu, gv = (points[..., 0] + 0.5) * sx - 0.5, (points[..., 1] + 0.5) * sy - 0.5
    flat_uv = np.stack([gu, gv], -1).reshape(len(frame_idx), -1, 2)
    finite = np.isfinite(flat_uv).all(-1)
    offset_y, offset_x = (
        o.ravel() for o in np.meshgrid(np.arange(-ry, ry + 1), np.arange(-rx, rx + 1), indexing="ij")
    )
    want = {int(f): t for t, f in enumerate(frame_idx) if finite[t].any()}
    pending = []
    for i, raw in enumerate(iter_frames(depth_video)):
        t = want.get(i)
        if t is None:
            continue
        height, width = raw.shape[:2]
        k = np.flatnonzero(finite[t])
        x, y = np.rint(flat_uv[t, k]).astype(np.int64).T
        xx, yy = x[:, None] + offset_x[None], y[:, None] + offset_y[None]
        inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
        stored = raw[np.clip(yy, 0, height - 1), np.clip(xx, 0, width - 1)]
        d = stored.astype(np.float32) / scale
        d = np.where(stored > 0, d, np.float32(np.nan)).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = (fxb / d).astype(np.float32)
        pending.append((np.full(len(k), t), k, values, inside & np.isfinite(values) & (values > 0)))
    if pending:
        t_idx, k_idx, values, valid = (np.concatenate(part) for part in zip(*pending, strict=True))
        counts = valid.sum(1)
        for n in np.unique(counts[counts > 0]):
            rows = np.flatnonzero(counts == n)
            patch = values[rows][valid[rows]].reshape(len(rows), int(n))
            flat_out[t_idx[rows], k_idx[rows]] = np.median(patch, axis=1)
    return sampled, np.isfinite(sampled)


def object_visibility(depth_video, frame_idx, uv, joint_z_m, config: Mapping = DEPTH_OCCLUSION):
    """uv (T, ..., 21, 2) px, joint_z_m (T, ..., 21) -> stable_object_visibility() + sampled depth and gaps."""
    sampled, available = sample_joint_depth(depth_video, frame_idx, uv, patch_radius_px=int(config["patch_radius_px"]))
    gap = (np.asarray(joint_z_m, np.float64) - sampled) * 1000.0
    out = stable_object_visibility(gap, available, **config)
    out.update(
        sampled_depth_m=sampled.astype(np.float32), depth_gap_mm=gap.astype(np.float32), depth_available=available
    )
    return out
