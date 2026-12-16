from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mano import OP21_BONES, OP21_PALM

# Identity settings
MAX_SPEED = 3.0  # m/s, palm speed above which two observations are not one hand's motion
MAX_PREDICT_GAP = 8  # frames a tracklet may skip and still continue
DY_MED_MAX = 25.0  # px, median row disagreement of a stereo pair
MIN_POS_FRAC = 0.8  # share of joints with positive disparity in a stereo pair
MIN_DISP = 0.5  # px
LAM_POSE_SHAPE = 8.0  # cost per unit of two-view bone-ratio disagreement
LAM_DET_CONF = 12.0  # cost per unit of -log(detector score)
WORKSPACE_DEPTH = (0.12, 1.20)  # m in front of the left camera
WORKSPACE_RADIUS = 1.35  # m from the left camera
LATERAL_MARGIN = 0.05  # m a hand may cross the camera centre at no cost
LAM_WORKSPACE = 500.0  # cost per metre outside the reach envelope
LAM_LATERAL = 120.0  # cost per metre on the other side of the body
LAM_ARM = 2.0  # cost per degree of forearm angle from vertical
ARM_VETO_DEG = 75.0  # deg; a tracklet whose median forearm angle exceeds it is not the wearer's
TRACKLET_MAX_COST = 200.0  # mean pair cost + wearer prior per frame above which a tracklet is not the wearer's
FRAME_REWARD = 150.0  # credit per frame of a selected tracklet; a frame whose wearer cost exceeds it counts against it
JUMP_PENALTY = 300.0  # cost of chaining two tracklets across a direction jump or a palm jump faster than MAX_SPEED
AMBIGUITY_COST = 10.0  # per-frame wearer cost difference below which two overlapping tracklets cannot be told apart
SAME_HAND_M = 0.05  # m; options whose palm centres are this close are one physical hand
REACQUIRE_FRAMES = 30  # frames within which two chained tracklets must plausibly be one hand
DIR_JUMP_DEG = 60.0  # deg; largest change of the image wrist-to-middle-MCP direction within one hand's motion
LR_MARGIN = 0.10  # m a hand may lie past the other hand (along the camera x axis) before the order counts as swapped
ENTRY_CORNER_MARGIN = 0.8  # a forearm enters through an image border only if it reaches it this much before the next
DUPLICATE_IOU = 0.8  # boxes overlapping this much in both views are one hand with two handedness hypotheses
MIN_VISIBLE_PALM_JOINTS = 1  # palm joints inside the image for a candidate to count

# Clip settings
GAP_COUNT = 10  # unusable frames in a row that end a clip
MIN_CLIP = 8  # frames; shorter clips are dropped
CONF_MIN = 0.70  # lowest detection score in either view
MIN_SEEN_JOINTS = 8  # joints inside the image, else the hand is truncated
OOV_MARGIN_PX = 160.0  # px; a gap is occluded if both its ends lie this far inside the image, else out of view

#: gap_reason codes
REASON = {
    "ok": 0,
    "no_detection": 1,
    "truncated": 2,
    "one_view_only": 3,
    "short_clip": 5,
    "low_confidence": 6,
    "out_of_view": 7,
    "occluded": 8,
}
REASON_NAME = {v: k for k, v in REASON.items()}

WRIST, MID_MCP = 0, 9
PALM_JOINTS = np.asarray(OP21_PALM, np.int64)


# Stereo geometry
def triangulate_midpoint(uvL, uvR, K, baseline, dy_thresh, min_disp, dy_offset=0.0):
    """Left/right pixels (..., 2) -> (points (..., 3) float32 m in the left camera, ok).

    ok: rows agree within dy_thresh (after dy_offset) and disparity exceeds min_disp; points are 0 elsewhere.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uL = np.asarray(uvL, np.float64)
    uR = np.asarray(uvR, np.float64)
    disp = np.abs(uL[..., 0] - uR[..., 0])
    ok = (np.abs((uL[..., 1] - uR[..., 1]) - dy_offset) <= dy_thresh) & (disp > min_disp)
    Z = np.where(ok, fx * baseline / np.where(disp > 1e-6, disp, 1e-6), 0.0)
    X = (uL[..., 0] - cx) * Z / fx
    Y = (0.5 * (uL[..., 1] + uR[..., 1]) - cy) * Z / fy
    return np.stack([X, Y, Z], -1).astype(np.float32), ok


# Identity
@dataclass(frozen=True)
class PairOption:
    """A left/right candidate pair for one hand: view rows, cost, palm centre, forearm angle, workspace, direction."""

    li: int
    ri: int
    hand: int
    cost: float
    centre: np.ndarray | None  # world
    arm: float
    workspace: float  # evaluated in the left camera
    direction: np.ndarray  # (2,) left-view wrist -> middle MCP, px


def _bbox_iou(a, b) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    inter = float(np.prod(np.maximum(0.0, hi - lo)))
    area_a = float(np.prod(np.maximum(0.0, a[2:] - a[:2])))
    area_b = float(np.prod(np.maximum(0.0, b[2:] - b[:2])))
    return inter / max(area_a + area_b - inter, 1e-12)


def _palm_admissible(kp, valid, image_wh, min_visible_palm_joints=MIN_VISIBLE_PALM_JOINTS):
    """Valid candidates with at least min_visible_palm_joints palm joints inside the image."""
    w, h = (int(v) for v in image_wh)
    palm = np.asarray(kp)[..., PALM_JOINTS, :]
    inside = (
        np.isfinite(palm).all(-1) & (palm[..., 0] >= 0) & (palm[..., 0] < w) & (palm[..., 1] >= 0) & (palm[..., 1] < h)
    )
    return np.asarray(valid, bool) & (inside.sum(axis=-1) >= int(min_visible_palm_joints))


def _group_duplicate_pairs(options, bbox, threshold=DUPLICATE_IOU):
    """Merge options whose boxes overlap in both views -> ([{hand: cheapest option}], merged count)."""
    options = list(options)
    if not options:
        return [], 0
    parent = list(range(len(options)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(options):
        for j in range(i + 1, len(options)):
            b = options[j]
            if (
                _bbox_iou(bbox[0, a.li], bbox[0, b.li]) >= threshold
                and _bbox_iou(bbox[1, a.ri], bbox[1, b.ri]) >= threshold
            ):
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
    grouped: dict[int, dict[int, PairOption]] = {}
    for i, option in enumerate(options):
        group = grouped.setdefault(find(i), {})
        previous = group.get(int(option.hand))
        if previous is None or option.cost < previous.cost:
            group[int(option.hand)] = option
    groups = list(grouped.values())
    return groups, len(options) - len(groups)


def forearm_angle_deg(kp21) -> float:
    """Keypoints (21, 2) -> angle of the MCP-to-wrist direction from image-down, deg (NaN if degenerate)."""
    v = np.asarray(kp21[WRIST], np.float64) - np.asarray(kp21[MID_MCP], np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return float("nan")
    v = v / n
    return float(np.degrees(np.arctan2(abs(v[0]), v[1])))


def _entry_border(kp21, image_wh) -> str | None:
    """Keypoints (21, 2), image (w, h) -> border the forearm enters through (top/bottom/left/right), or None."""
    w, h = image_wh
    p = np.asarray(kp21[WRIST], np.float64)
    d = p - np.asarray(kp21[MID_MCP], np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-6 or not np.isfinite(d).all():
        return None
    d /= n
    hits = sorted(
        x
        for x in (
            (-p[1] / d[1], "top") if d[1] < -1e-9 else None,
            ((h - p[1]) / d[1], "bottom") if d[1] > 1e-9 else None,
            (-p[0] / d[0], "left") if d[0] < -1e-9 else None,
            ((w - p[0]) / d[0], "right") if d[0] > 1e-9 else None,
        )
        if x is not None and x[0] >= 0
    )
    if not hits or (len(hits) > 1 and hits[0][0] > ENTRY_CORNER_MARGIN * hits[1][0]):
        return None
    return hits[0][1]


def _opposite_entry_veto(kp, pairs, image_wh):
    """kp (2, K, 21, 2) px, pairs [(left k, right k, hand, cost)], image (w, h) -> (kept pairs, dropped count)."""
    # Reject a top-entering pair when the opposite hand enters from below.
    top = [
        _entry_border(kp[0, p[0]], image_wh) == "top" and _entry_border(kp[1, p[1]], image_wh) == "top" for p in pairs
    ]
    from_bottom = {p[2] for p in pairs if _entry_border(kp[0, p[0]], image_wh) == "bottom"}
    kept = [p for p, is_top in zip(pairs, top) if not (is_top and 1 - p[2] in from_bottom)]
    return kept, len(pairs) - len(kept)


def _pair_cost(kL, kR, vL, vR, *, dy_offset, disparity_sign):
    """Row-disagreement cost (px) of a left/right keypoint pair, or None if it fails the stereo checks."""
    m = vL & vR
    if m.sum() < 5:
        return None
    dy = np.abs((kL[m, 1] - kR[m, 1]) - dy_offset)
    disp = disparity_sign * (kL[m, 0] - kR[m, 0])
    dy_med = float(np.median(dy))
    if dy_med > DY_MED_MAX:
        return None
    if float((disp > MIN_DISP).mean()) < MIN_POS_FRAC:
        return None
    return dy_med + 0.1 * float(np.percentile(dy, 90))


def _estimate_stereo_convention(kp, valid, is_right):
    """(median row offset px, disparity sign) of the episode's best same-handedness pairs."""
    dy_samples, disp_samples = [], []
    for t in range(len(kp)):
        for hand in (0, 1):
            best = None
            for li in np.flatnonzero(valid[t, 0] & (is_right[t, 0] == hand)):
                for ri in np.flatnonzero(valid[t, 1] & (is_right[t, 1] == hand)):
                    kL, kR = kp[t, 0, li], kp[t, 1, ri]
                    seen = (np.abs(kL).sum(-1) > 0) & (np.abs(kR).sum(-1) > 0)
                    if seen.sum() < 5:
                        continue
                    signed_dy = kL[seen, 1] - kR[seen, 1]
                    score = float(np.median(np.abs(signed_dy)))
                    if best is None or score < best[0]:
                        best = (score, signed_dy, kL[seen, 0] - kR[seen, 0])
            if best is not None:
                dy_samples.append(best[1])
                disp_samples.append(best[2])
    if not dy_samples:
        return 0.0, 1.0
    dy, disp = np.concatenate(dy_samples), np.concatenate(disp_samples)
    nonzero = disp[np.abs(disp) > 0.1]
    sign = float(np.sign(np.median(nonzero))) if nonzero.size else 1.0
    return float(np.median(dy)), sign or 1.0


def _normalised_bone_lengths(joints):
    """(20,) OP21 bone lengths divided by their median."""
    joints = np.asarray(joints, np.float64)
    lengths = np.asarray([np.linalg.norm(joints[b] - joints[a]) for a, b in OP21_BONES])
    scale = float(np.median(lengths[lengths > 1e-8])) if np.any(lengths > 1e-8) else 0.0
    return lengths / scale if scale > 0 else np.zeros_like(lengths)


def _match_frame(kp, valid, is_right, joints_local, det_conf, *, dy_offset, disparity_sign):
    """One frame's candidates -> [(li, ri, hand, cost)] left/right pairs matched per detected handedness."""
    from scipy.optimize import linear_sum_assignment

    out = []
    for hand in (0, 1):
        li = [i for i in range(kp.shape[1]) if valid[0, i] and int(is_right[0, i]) == hand]
        ri = [j for j in range(kp.shape[1]) if valid[1, j] and int(is_right[1, j]) == hand]
        if not li or not ri:
            continue
        BIG = 1e6
        C = np.full((len(li), len(ri)), BIG)
        for a, i in enumerate(li):
            for b, j in enumerate(ri):
                c = _pair_cost(
                    kp[0, i],
                    kp[1, j],
                    np.abs(kp[0, i]).sum(-1) > 0,
                    np.abs(kp[1, j]).sum(-1) > 0,
                    dy_offset=dy_offset,
                    disparity_sign=disparity_sign,
                )
                if c is not None:
                    a_, b_ = _normalised_bone_lengths(joints_local[0, i]), _normalised_bone_lengths(joints_local[1, j])
                    c += LAM_POSE_SHAPE * float(np.median(np.abs(a_ - b_)))
                    q = max(1e-4, float(np.sqrt(det_conf[0, i] * det_conf[1, j])))
                    c += LAM_DET_CONF * -np.log(q)
                    C[a, b] = c
        for a, b in zip(*linear_sum_assignment(C)):
            if C[a, b] < BIG:
                out.append((li[a], ri[b], hand, float(C[a, b])))
    return out


def _triangulated_centre(kp, li, ri, K, baseline, dy_offset):
    """Median triangulated palm point (3,) in the left camera (else of all joints), or None."""
    j3, ok = triangulate_midpoint(kp[0, li][None], kp[1, ri][None], K, baseline, DY_MED_MAX, MIN_DISP, dy_offset)
    j3, ok = j3[0], ok[0]
    palm_ok = ok[PALM_JOINTS]
    if palm_ok.sum() >= 3:
        return np.median(j3[PALM_JOINTS][palm_ok], axis=0)
    if ok.sum() < 3:
        return None
    return np.median(j3[ok], axis=0)


def _workspace_cost(centre, hand):
    """Cost of a palm centre outside the wearer's reach or on the wrong side (hand 0 = left)."""
    if centre is None or not np.isfinite(centre).all():
        return 0.0
    x, _y, z = (float(v) for v in centre)
    radius = float(np.linalg.norm(centre))
    lo, hi = WORKSPACE_DEPTH
    outside = max(0.0, lo - z) + max(0.0, z - hi) + max(0.0, radius - WORKSPACE_RADIUS)
    wrong_side = max(0.0, x - LATERAL_MARGIN) if int(hand) == 0 else max(0.0, -x - LATERAL_MARGIN)
    return LAM_WORKSPACE * outside + LAM_LATERAL * wrong_side


def _direction_change_deg(a, b) -> float:
    """Angle between two 2D vectors, deg (0 if either is degenerate)."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)) / (na * nb), -1.0, 1.0))))


def _sides_swapped(option, other_centre, x_axis) -> bool:
    """True if the option lies more than LR_MARGIN past the other hand's centre along x_axis (hand 0 = left)."""
    if option.centre is None or other_centre is None:
        return False
    right_of_other = float(np.dot(option.centre - other_centre, x_axis))
    return (right_of_other if option.hand == 0 else -right_of_other) > LR_MARGIN


def _wearer_cost(option) -> float:
    """Per-frame wearer-prior cost of an option: forearm angle, workspace and a quarter of the pair cost."""
    return (0.0 if np.isnan(option.arm) else LAM_ARM * option.arm) + option.workspace + 0.25 * option.cost


def _same_place(a, b) -> bool:
    """True if two options' palm centres are within SAME_HAND_M: one physical hand."""
    return a.centre is not None and b.centre is not None and float(np.linalg.norm(a.centre - b.centre)) < SAME_HAND_M


def _continues(prev, prev_t, option, t, fps) -> bool:
    """True if `option` at frame t can be the hand of `prev` at frame prev_t (direction and palm speed)."""
    if _direction_change_deg(option.direction, prev.direction) > DIR_JUMP_DEG:
        return False
    if prev.centre is None or option.centre is None:
        return t - prev_t == 1
    return float(np.linalg.norm(option.centre - prev.centre)) * fps / (t - prev_t) <= MAX_SPEED


def _build_tracklets(frames, hand, fps):
    """Chain one hand's options into tracklets of continuous motion -> [[(t, option), ...], ...]."""
    from scipy.optimize import linear_sum_assignment

    tracklets: list[list] = []
    active: list[int] = []
    for t, groups in enumerate(frames):
        active = [i for i in active if t - tracklets[i][-1][0] <= MAX_PREDICT_GAP]
        options = [g[hand] for g in groups if hand in g]
        if not options:
            continue
        taken = set()
        if active:
            C = np.full((len(active), len(options)), np.inf)
            for a, i in enumerate(active):
                prev_t, prev = tracklets[i][-1]
                for b, o in enumerate(options):
                    if _continues(prev, prev_t, o, t, fps):
                        C[a, b] = (
                            0.0
                            if prev.centre is None or o.centre is None
                            else float(np.linalg.norm(o.centre - prev.centre))
                        )
            for a, b in zip(*linear_sum_assignment(np.where(np.isfinite(C), C, 1e9))):
                if np.isfinite(C[a, b]):
                    tracklets[active[a]].append((t, options[b]))
                    taken.add(b)
        for b, o in enumerate(options):
            if b not in taken:
                tracklets.append([(t, o)])
                active.append(len(tracklets) - 1)
    return tracklets


def _tracklet_summary(items) -> dict:
    """Whole-tracklet evidence: median forearm angle, mean pair cost + wearer prior per frame."""
    arms = [o.arm for _, o in items if np.isfinite(o.arm)]
    return {
        "arm": float(np.median(arms)) if arms else 0.0,
        "mean_cost": float(
            np.mean([o.cost + (0.0 if np.isnan(o.arm) else LAM_ARM * o.arm) + o.workspace for _, o in items])
        ),
    }


def _transition_cost(prev_items, next_items, fps) -> float:
    """Cost of selecting `next_items` right after `prev_items` for one hand: JUMP_PENALTY per implausible jump."""
    t0, a = prev_items[-1]
    t1, b = next_items[0]
    if t1 - t0 > REACQUIRE_FRAMES:
        return 0.0
    cost = JUMP_PENALTY if _direction_change_deg(b.direction, a.direction) > DIR_JUMP_DEG else 0.0
    if (
        a.centre is not None
        and b.centre is not None
        and float(np.linalg.norm(b.centre - a.centre)) * fps / (t1 - t0) > MAX_SPEED
    ):
        cost += JUMP_PENALTY
    return cost


def _split_at_overlaps(tracklets) -> list[tuple[int, int, list]]:
    """Tracklets -> pieces [(tracklet, piece number, items)], cut wherever any tracklet starts or ends."""
    cuts = sorted({items[0][0] for items in tracklets} | {items[-1][0] + 1 for items in tracklets})
    pieces = []
    for i, items in enumerate(tracklets):
        start, end = items[0][0], items[-1][0]
        bounds = [start] + [c for c in cuts if start < c <= end] + [end + 1]
        parts = [[(t, o) for t, o in items if lo <= t < hi] for lo, hi in zip(bounds[:-1], bounds[1:])]
        pieces += [(i, k, part) for k, part in enumerate(p for p in parts if p)]
    return pieces


def _select_pieces(pieces, fps) -> list[int]:
    """One hand's pieces -> indices of the best-scoring chain of non-overlapping pieces."""
    span = [(items[0][0], items[-1][0]) for _, _, items in pieces]
    score = [float(sum(FRAME_REWARD - _wearer_cost(o) for _, o in items)) for _, _, items in pieces]
    order = sorted(range(len(pieces)), key=lambda i: span[i])
    best: dict[int, float] = {}
    prev: dict[int, int | None] = {}
    for i in order:
        best[i], prev[i] = score[i], None
        for j in best:
            if j == i or span[j][1] >= span[i][0]:
                continue
            same = pieces[j][0] == pieces[i][0] and pieces[j][1] + 1 == pieces[i][1]
            cost = 0.0 if same else _transition_cost(pieces[j][2], pieces[i][2], fps)
            if best[j] + score[i] - cost > best[i]:
                best[i], prev[i] = best[j] + score[i] - cost, j
    if not best or max(best.values()) <= 0:
        return []
    i = max(best, key=best.get)
    chain = []
    while i is not None:
        chain.append(i)
        i = prev[i]
    return chain[::-1]


def resolve_identity(
    kp, valid, is_right, K, baseline, *, joints_local, det_conf, bbox, image_wh, R_c2w, t_c2w, fps: float, log=print
):
    """The camera wearer's left and right hand in every frame.

    In:  per (frame, view, k) candidates kp (T, 2, K, 21, 2) px, valid, is_right, joints_local, det_conf, bbox;
         K, baseline m, image_wh, camera poses R_c2w (T, 3, 3), t_c2w (T, 3), fps.
    Out: (assign (T, hand, view) int16 candidate k, -1 = none; stats dict;
          {decision_code (T, 2) (0 none, 1 assigned, 2 dropped: ambiguous, 3 dropped: the two hands conflict),
           association_margin (T, 2), candidate_admissible (T, 2, K)}).
    """
    kp = np.asarray(kp)
    valid = np.asarray(valid, bool)
    is_right = np.asarray(is_right)
    R_c2w, t_c2w = np.asarray(R_c2w, np.float64), np.asarray(t_c2w, np.float64)
    T = valid.shape[0]
    if kp.shape[:3] != valid.shape or valid.shape[1] != 2 or R_c2w.shape != (T, 3, 3) or t_c2w.shape != (T, 3):
        raise ValueError(f"inconsistent shapes: kp {kp.shape}, valid {valid.shape}, R_c2w {R_c2w.shape}")
    if not (np.isfinite(R_c2w).all() and np.isfinite(t_c2w).all()):
        raise ValueError("camera poses contain NaN or infinity")

    admissible = _palm_admissible(kp, valid, image_wh)
    palm_filtered = valid & ~admissible
    dy_offset, disparity_sign = _estimate_stereo_convention(kp, admissible, is_right)
    frames: list[list] = [[] for _ in range(T)]
    n_amb = n_merged_total = n_opposite = 0
    for t in range(T):
        pairs = _match_frame(
            kp[t],
            admissible[t],
            is_right[t],
            joints_local[t],
            det_conf[t],
            dy_offset=dy_offset,
            disparity_sign=disparity_sign,
        )
        if len(pairs) > 2:
            n_amb += 1
        pairs, n_o = _opposite_entry_veto(kp[t], pairs, image_wh)
        n_opposite += n_o
        options = []
        for li, ri, hand, cost in pairs:
            arm = float(np.nanmean([forearm_angle_deg(kp[t, 0, li]), forearm_angle_deg(kp[t, 1, ri])]))
            centre_cam = _triangulated_centre(kp[t], li, ri, K, baseline, dy_offset)
            workspace = _workspace_cost(centre_cam, hand)
            centre = None if centre_cam is None else R_c2w[t] @ centre_cam + t_c2w[t]
            direction = np.asarray(kp[t, 0, li, MID_MCP], np.float64) - np.asarray(kp[t, 0, li, WRIST], np.float64)
            options.append(PairOption(li, ri, hand, cost, centre, arm, workspace, direction))
        groups, n_merged = _group_duplicate_pairs(options, np.asarray(bbox)[t])
        frames[t].extend(groups)
        n_merged_total += n_merged

    # Select a chain of tracklets for each hand.
    assign = np.full((T, 2, 2), -1, np.int16)
    decision_code = np.zeros((T, 2), np.uint8)
    margin = np.full((T, 2), np.nan, np.float32)
    chosen: dict[tuple[int, int], PairOption] = {}
    tstats = {}
    for h in (0, 1):
        tracklets = _build_tracklets(frames, h, fps)
        summaries = [_tracklet_summary(items) for items in tracklets]
        by_arm = [i for i, s in enumerate(summaries) if s["arm"] > ARM_VETO_DEG]
        by_cost = [
            i for i, s in enumerate(summaries) if s["arm"] <= ARM_VETO_DEG and s["mean_cost"] > TRACKLET_MAX_COST
        ]
        rejected = set(by_arm) | set(by_cost)
        accepted = [i for i in range(len(tracklets)) if i not in rejected]
        pieces = _split_at_overlaps([tracklets[i] for i in accepted])
        selected = _select_pieces(pieces, fps)
        # Drop frames shared by equally plausible tracklets.
        ambiguous = set()
        chosen_pieces = set(selected)
        for i in selected:
            own = dict(pieces[i][2])
            for j, (_, _, items) in enumerate(pieces):
                if j in chosen_pieces:
                    continue
                theirs = {t: o for t, o in items if t in own and not _same_place(o, own[t])}
                if (
                    theirs
                    and sum(FRAME_REWARD - _wearer_cost(o) for _, o in items) > 0
                    and np.mean([_wearer_cost(o) for o in theirs.values()])
                    - np.mean([_wearer_cost(own[t]) for t in theirs])
                    < AMBIGUITY_COST
                ):
                    ambiguous |= set(theirs)
        for i in selected:
            for t, o in pieces[i][2]:
                if t in ambiguous:
                    decision_code[t, h] = 2
                    continue
                chosen[(t, h)] = o
        tstats["left" if h == 0 else "right"] = {
            "tracklets": len(tracklets),
            "rejected_forearm": len(by_arm),
            "rejected_cost": len(by_cost),
            "selected_pieces": len(selected),
            "selected_frames": int(sum(len(pieces[i][2]) for i in selected)),
            "ambiguous_frames_dropped": len(ambiguous),
        }

    # Reject duplicate hands and left/right swaps.
    n_two_hand = 0
    x_axis = R_c2w[:, :, 0]
    for t in range(T):
        pick = {h: chosen.get((t, h)) for h in (0, 1)}
        if pick[0] is not None and pick[1] is not None:
            group_of = {(h, o.li, o.ri): g for g, group in enumerate(frames[t]) for h, o in group.items()}
            same = group_of.get((0, pick[0].li, pick[0].ri)) == group_of.get((1, pick[1].li, pick[1].ri))
            if same or _sides_swapped(pick[0], pick[1].centre, x_axis[t]):
                decision_code[t] = 3
                n_two_hand += 1
                continue
        for h, o in pick.items():
            if o is None:
                continue
            assign[t, h] = (o.li, o.ri)
            decision_code[t, h] = 1
            others = [_wearer_cost(g[h]) for g in frames[t] if h in g and (g[h].li, g[h].ri) != (o.li, o.ri)]
            if others:
                margin[t, h] = float(min(others) - _wearer_cost(o))

    stats = {
        "frames_with_extra_candidates": n_amb,
        "tracklets": tstats,
        "two_hand_conflict_frames_dropped": n_two_hand,
        "opposite_entry_vetoed": n_opposite,
        "duplicate_pair_hypotheses_merged": n_merged_total,
        "palm_edge_candidates_removed": int(palm_filtered.sum()),
        "assigned_slots": int((assign[:, :, 0] >= 0).sum()),
        "epipolar_dy_offset_px": dy_offset,
        "disparity_sign": int(disparity_sign),
        "fps": fps,
    }
    log(
        f"  identity: {stats['assigned_slots']} hand-frames assigned; {n_amb} frames had more candidate pairs than "
        f"the wearer has hands; {n_two_hand} frames dropped where the two hands conflict"
    )
    for name, s in tstats.items():
        log(
            f"    {name}: {s['tracklets']} tracklets, {s['rejected_forearm']} rejected by the forearm angle, "
            f"{s['rejected_cost']} by cost; {s['selected_pieces']} pieces selected ({s['selected_frames']} frames), "
            f"{s['ambiguous_frames_dropped']} ambiguous frames dropped"
        )
    log(
        f"    {n_opposite} pairs dropped entering from the top while the other hand enters from the bottom; "
        f"{n_merged_total} duplicate handedness hypotheses merged; {int(palm_filtered.sum())} candidates without a "
        f"palm joint in the image removed"
    )
    return (
        assign,
        stats,
        {"decision_code": decision_code, "association_margin": margin, "candidate_admissible": admissible},
    )


def majority_handedness(assign, is_right) -> np.ndarray:
    """(2,) int8 majority detected handedness of each track's left-view rows (-1 = never assigned)."""
    out = np.full(2, -1, np.int8)
    for h in range(2):
        votes = [int(is_right[t, 0, assign[t, h, 0]]) for t in range(len(assign)) if assign[t, h, 0] >= 0]
        if votes:
            out[h] = int(round(float(np.mean(votes))))
    return out


# Clips
def _box_radius(box, image_wh) -> float:
    """Distance of a box centre from the image centre, over the half-diagonal."""
    w, h = image_wh
    cx, cy = w / 2.0, h / 2.0
    return float(np.hypot((box[0] + box[2]) / 2.0 - cx, (box[1] + box[3]) / 2.0 - cy) / np.hypot(cx, cy))


def _visibility_counts(kpts, image_wh) -> tuple[int, int]:
    """(joints, palm joints) of (21, 2) keypoints inside the image."""
    w, h = image_wh
    uv = np.asarray(kpts, np.float64)
    if uv.shape != (21, 2) or not np.isfinite(uv).all():
        return 0, 0
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return int(inside.sum()), int(inside[list(OP21_PALM)].sum())


def usable_mask(boxes, confs, kpts, present, image_wh):
    """Usability of one hand per frame.

    In:  boxes (T, 2, 4), confs (T, 2), kpts (T, 2, 21, 2), present (T, 2), per view.
    Out: (usable (T,), reason (T,) REASON code, box radius (T,), box centre (T, 2) px, joints seen (T, 2),
          palm joints seen (T, 2)).
    """
    n = len(present)
    reason = np.full(n, REASON["ok"], np.int8)
    radius = np.full(n, np.nan)
    centre = np.full((n, 2), np.nan)
    trunc = np.zeros(n, bool)
    seen_joints = np.zeros((n, 2), np.int8)
    seen_palm = np.zeros((n, 2), np.int8)
    for i in range(n):
        views = [c for c in (0, 1) if present[i, c]]
        if not views:
            reason[i] = REASON["no_detection"]
            continue
        for c in views:
            seen_joints[i, c], seen_palm[i, c] = _visibility_counts(kpts[i, c], image_wh)
        # A partial hand (few joints, or no palm joint, in the image) is a hard boundary, even in one view only
        trunc[i] = any(seen_joints[i, c] < MIN_SEEN_JOINTS or seen_palm[i, c] == 0 for c in views)
        if len(views) < 2:
            reason[i] = REASON["one_view_only"]
            continue
        if min(float(confs[i, 0]), float(confs[i, 1])) < CONF_MIN:
            reason[i] = REASON["low_confidence"]
        b = np.asarray(boxes[i], np.float64)
        radius[i] = float(np.mean([_box_radius(b[c], image_wh) for c in (0, 1)]))
        centre[i] = np.mean([[(b[c, 0] + b[c, 2]) / 2.0, (b[c, 1] + b[c, 3]) / 2.0] for c in (0, 1)], axis=0)
    reason[trunc] = REASON["truncated"]
    return reason == REASON["ok"], reason, radius, centre, seen_joints, seen_palm


def split_clips(usable, gap_count: int = GAP_COUNT, min_clip: int = MIN_CLIP, *, hard_boundary=None):
    """Usable (T,) -> [(start, end)] clips, split at hard boundaries and gap_count unusable frames, >= min_clip long."""
    usable = np.asarray(usable, bool)
    hard = np.zeros_like(usable) if hard_boundary is None else np.asarray(hard_boundary, bool)
    out: list[tuple[int, int]] = []
    start, last_ok, run = None, None, 0
    for i, ok in enumerate(usable):
        if hard[i]:
            if start is not None:
                out.append((start, last_ok + 1))
            start, last_ok, run = None, None, 0
            continue
        if ok:
            if start is None:
                start = i
            last_ok, run = i, 0
        else:
            run += 1
            if run == gap_count and start is not None:
                out.append((start, last_ok + 1))
                start, last_ok = None, None
    if start is not None:
        out.append((start, last_ok + 1))
    if min_clip > 1:
        out = [(s, e) for s, e in out if e - s >= min_clip]
    return out


def clip_ids(clips, n_frames: int) -> np.ndarray:
    """(n_frames,) int32 clip index per frame, -1 outside clips."""
    out = np.full(int(n_frames), -1, np.int32)
    for k, (s, e) in enumerate(clips):
        out[s:e] = k
    return out


def classify_gaps(reason, clip_id, centre, image_wh, margin_px: float = OOV_MARGIN_PX):
    """reason (T,) with no_detection gaps between clips relabelled occluded or out_of_view, by box centre (T, 2)."""
    reason = np.asarray(reason).copy()
    w, h = image_wh
    n = len(reason)

    def inside(p):
        return bool(
            np.all(np.isfinite(p)) and margin_px <= p[0] <= w - margin_px and margin_px <= p[1] <= h - margin_px
        )

    i = 0
    while i < n:
        if clip_id[i] >= 0:
            i += 1
            continue
        j = i
        while j < n and clip_id[j] < 0:
            j += 1
        if i > 0 and j < n:
            code = REASON["occluded"] if inside(centre[i - 1]) and inside(centre[j]) else REASON["out_of_view"]
            seg = reason[i:j]
            seg[seg == REASON["no_detection"]] = code
            reason[i:j] = seg
        i = j
    return reason
