from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MANOTORCH_ROOT = REPO / "modules" / "manotorch"
MANO_ASSETS = MANOTORCH_ROOT / "assets" / "mano"

# Topology
WRIST = 0
OP21_FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
OP21_JOINT_NAMES = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)
OP21_BONES = tuple(
    (p, c) for chain in OP21_FINGER_CHAINS.values() for p, c in zip((WRIST, *chain)[:-1], (WRIST, *chain)[1:])
)
OP21_BONE_NAMES = tuple(OP21_JOINT_NAMES[c] for _, c in OP21_BONES)
OP21_TIPS = tuple(chain[-1] for chain in OP21_FINGER_CHAINS.values())
#: wrist + the five finger bases: the joints whose position depends on the global pose alone
OP21_PALM = (WRIST, *(chain[0] for chain in OP21_FINGER_CHAINS.values()))
#: the five bones leaving the wrist, as indices into OP21_BONES
OP21_PALM_BONES = tuple(i * 4 for i in range(5))

MANO16_PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14)
#: OP21 joint -> MANO16 joint (None for the five fingertips, which are surface vertices)
OP21_TO_MANO16 = (0, 13, 14, 15, None, 1, 2, 3, None, 4, 5, 6, None, 10, 11, 12, None, 7, 8, 9, None)
#: (OP21 tip, the MANO16 joint it moves with, template vertex): WiLoR's (smplx's) fingertip vertices
TIP_SPECS = ((4, 15, 744), (8, 3, 320), (12, 6, 443), (16, 12, 554), (20, 9, 671))
TIP_VERTICES = tuple(v for *_, v in TIP_SPECS)
MANO16_TERMINAL = tuple(j for _, j, _ in TIP_SPECS)
#: MANO's 15 finger rotations: the OP21 joint each one turns about, the OP21 joint at the end of its bone, its level
MANO15_ORIGIN_OP21 = (5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3)
MANO15_ENDPOINT_OP21 = (6, 7, 8, 10, 11, 12, 18, 19, 20, 14, 15, 16, 2, 3, 4)
MANO15_LEVEL = (0, 1, 2) * 5  # base (MCP/CMC), middle (PIP/MCP), distal (DIP/IP)

#: pose conventions: a left hand in the right model's (WiLoR's) or in its own MANO model
WILOR_RIGHT_POSE = "wilor_right"
SIDED_POSE = "sided"

#: How the layers are built; recorded in every output that holds MANO parameters.
MANO_CONFIG = {
    "implementation": "manotorch",
    "rot_mode": "axisang",
    "use_pca": False,
    "flat_hand_mean": True,
    "center_idx": None,
    "fix_left_shapedirs": True,
    "joints": "op21, fingertips = vertices " + str(TIP_VERTICES),
}


def conj_aa(aa):
    """Mirror axis-angle rotations (..., 3k) through the x = 0 plane: negate y and z (numpy or torch)."""
    a = aa.clone() if hasattr(aa, "clone") else np.array(aa, copy=True)
    shape = a.shape
    a = a.reshape(*shape[:-1], shape[-1] // 3, 3)
    a[..., 1] = -a[..., 1]
    a[..., 2] = -a[..., 2]
    return a.reshape(shape)


def wilor_to_sided(pose: np.ndarray, is_right: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """(..., 48) poses in WiLoR's right-model convention -> each hand's own model (left hands mirrored)."""
    out = np.array(pose, copy=True)
    left = ~np.broadcast_to(np.asarray(is_right, bool), out.shape[:-1])
    if valid is not None:
        left = left & np.broadcast_to(np.asarray(valid, bool), out.shape[:-1])
    if left.any():
        out[left] = conj_aa(out[left])
    return out


# Layers
def check_assets() -> None:
    """Raise FileNotFoundError unless MANO_RIGHT.pkl and MANO_LEFT.pkl are in place."""
    for side in ("RIGHT", "LEFT"):
        p = MANO_ASSETS / "models" / f"MANO_{side}.pkl"
        if not p.is_file():
            raise FileNotFoundError(
                f"MANO model not found: {p}\n  copy MANO_RIGHT.pkl and MANO_LEFT.pkl there as INSTALL.md describes"
            )


def _manolayer_class():
    """manotorch's ManoLayer class, after checking the assets and the submodule."""
    check_assets()
    if not (MANOTORCH_ROOT / "manotorch" / "manolayer.py").is_file():
        raise FileNotFoundError(f"{MANOTORCH_ROOT} is empty: run `git submodule update --init modules/manotorch`")
    if str(MANOTORCH_ROOT) not in sys.path:
        sys.path.insert(0, str(MANOTORCH_ROOT))  # manotorch and its MANO loader (`mano.webuser`) live at its root
    from manotorch.manolayer import ManoLayer

    return ManoLayer


class ManoLayers:
    """Right and left manotorch MANO layers; joints in OP21 order, fingertips from vertices."""

    def __init__(self, device: str = "cuda"):
        import torch

        ManoLayer = _manolayer_class()
        self.device = device
        self.layers = {}
        for side in ("right", "left"):
            layer = ManoLayer(
                rot_mode="axisang",
                side=side,
                center_idx=None,
                mano_assets_root=str(MANO_ASSETS),
                use_pca=False,
                flat_hand_mean=True,
            )
            if side == "left":
                # Fix MANO_LEFT.pkl's shapedirs x sign (smplx issue #48): left(conj(pose)) mirrors right(pose)
                layer.th_shapedirs[:, 0, :] *= -1
            self.layers[side] = layer.to(device).eval()
        self.right, self.left = self.layers["right"], self.layers["left"]
        self.tip_joints = torch.as_tensor(OP21_TIPS, dtype=torch.long, device=device)
        self.tip_vertices = torch.as_tensor(TIP_VERTICES, dtype=torch.long, device=device)

    def forward(self, side: str, betas, global_orient, hand_pose, want_verts: bool = False):
        """betas (N, 10), global_orient (N, 3), hand_pose (N, 45) -> (joints (N, 21, 3), verts (N, 778, 3) or None)."""
        import torch

        out = self.layers[side](torch.cat([global_orient, hand_pose], dim=1), betas)
        joints = out.joints.clone().index_copy(1, self.tip_joints, out.verts.index_select(1, self.tip_vertices))
        return joints, (out.verts if want_verts else None)


def mano_local(
    mano: ManoLayers,
    betas,
    global_orient,
    hand_pose,
    mirror,
    want_verts: bool = False,
    pose_convention: str = SIDED_POSE,
):
    """Per-row MANO (left where mirror < 0) -> (joints (N, 21, 3) m, verts (N, 778, 3) or None); inputs as forward()."""
    n = global_orient.shape[0]
    if betas.dim() == 1:
        betas = betas[None].expand(n, -1)
    is_left = mirror < 0
    joints = global_orient.new_zeros((n, 21, 3))
    verts = global_orient.new_zeros((n, 778, 3)) if want_verts else None
    import torch

    for left in (False, True):
        sel = torch.nonzero(is_left if left else ~is_left, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        go, hp, be = global_orient[sel], hand_pose[sel], betas[sel]
        if left and pose_convention == WILOR_RIGHT_POSE:
            go, hp = conj_aa(go), conj_aa(hp)
        j, v = mano.forward("left" if left else "right", be, go, hp, want_verts)
        joints = joints.index_copy(0, sel, j)
        if want_verts:
            verts = verts.index_copy(0, sel, v)
    return joints, verts
