from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .files import save_npz, sha256
from .hand_detection import CAMERAS, N_KPTS

REPO = Path(__file__).resolve().parents[1]
WILOR_ROOT = REPO / "modules" / "WiLoR"
CHECKPOINT = WILOR_ROOT / "pretrained_models" / "wilor_final.ckpt"
MODEL_CONFIG = WILOR_ROOT / "pretrained_models" / "model_config.yaml"
MANO_DIR = WILOR_ROOT / "mano_data"

#: WiLoR crops this many times the box (its demo's --rescale_factor default).
RESCALE = 2.0
IMAGE_SIZE = 256
BBOX_SHAPE = (192, 256)  # (w, h) aspect the crop is expanded to, as wilor.models.load_wilor sets it
MEAN = 255.0 * np.array([0.485, 0.456, 0.406])
STD = 255.0 * np.array([0.229, 0.224, 0.225])
FORMAT = "egoreach.wilor_hand_pose/1"


# Crop
# Adapted from HaMeR (hamer/datasets/utils.py, hamer/datasets/vitdet_dataset.py), MIT License, Copyright (c) 2023
# UC Regents, Georgios Pavlakos; see NOTICE.
def _expand_to_aspect_ratio(wh, target):
    """Box size (w, h) grown to the aspect ratio of `target`."""
    w, h = wh
    w_t, h_t = target
    if h / w < h_t / w_t:
        return np.array([w, max(w * h_t / w_t, h)])
    return np.array([max(h * w_t / h_t, w), h])


def _rotate_2d(pt, rot_rad):
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    return np.array([pt[0] * cs - pt[1] * sn, pt[0] * sn + pt[1] * cs], dtype=np.float32)


def _patch_transform(c_x, c_y, src_w, src_h, dst_w, dst_h):
    """2x3 affine taking a (src_w, src_h) box centred at (c_x, c_y) onto a (dst_w, dst_h) patch."""
    import cv2

    src_center = np.array([c_x, c_y], dtype=np.float32)
    src_down = _rotate_2d(np.array([0, src_h * 0.5], dtype=np.float32), 0.0)
    src_right = _rotate_2d(np.array([src_w * 0.5, 0], dtype=np.float32), 0.0)
    dst_center = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32)
    src = np.stack([src_center, src_center + src_down, src_center + src_right]).astype(np.float32)
    dst = np.stack(
        [
            dst_center,
            dst_center + np.array([0, dst_h * 0.5], np.float32),
            dst_center + np.array([dst_w * 0.5, 0], np.float32),
        ]
    ).astype(np.float32)
    return cv2.getAffineTransform(src, dst)


# Bit-identical to WiLoR's ViTDetDataset crops: keep the warp in absolute coordinates and the source in float64.
def crop_hands(img_bgr: np.ndarray, boxes: np.ndarray, right: np.ndarray, rescale: float = RESCALE) -> list[dict]:
    """WiLoR inputs for the hands in one image.

    In:  img_bgr (H, W, 3) uint8, boxes (N, 4) px, right (N,) 1 = right hand.
    Out: per box {img (3, 256, 256) float32, normalised RGB, mirrored if left; box_center, box_size, img_size, right}.
    """
    import cv2
    from skimage.filters import gaussian

    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    right = np.asarray(right, np.float32).reshape(-1)
    center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0
    scale = rescale * (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
    H, W = img_bgr.shape[:2]
    img_f64 = None
    items = []
    for i in range(len(boxes)):
        c_x, c_y = float(center[i, 0]), float(center[i, 1])
        bbox_size = _expand_to_aspect_ratio(scale[i] * 200, BBOX_SHAPE).max()
        src, restore = img_bgr, None
        factor = bbox_size / IMAGE_SIZE / 2.0
        if factor > 1.1:
            sigma = (factor - 1) / 2
            if img_f64 is None:
                img_f64 = img_bgr.astype(np.float64)
            src = img_f64
            radius = int(4.0 * sigma + 0.5)  # scipy's kernel radius at skimage's truncate=4; 0 = no blur at all
            if radius > 0:
                pad = radius + 2
                half = bbox_size / 2.0 + pad + 2.0
                x0, x1 = int(max(0, np.floor(c_x - half))), int(min(W, np.ceil(c_x + half)))
                y0, y1 = int(max(0, np.floor(c_y - half))), int(min(H, np.ceil(c_y + half)))
                if x1 > x0 and y1 > y0:
                    win = gaussian(img_f64[y0:y1, x0:x1], sigma=sigma, channel_axis=2, preserve_range=True)
                    # Pixels within `pad` of a cut edge saw the cut; the warp never reads them
                    ix0, iy0 = (x0 + pad if x0 > 0 else x0), (y0 + pad if y0 > 0 else y0)
                    ix1, iy1 = (x1 - pad if x1 < W else x1), (y1 - pad if y1 < H else y1)
                    if ix1 > ix0 and iy1 > iy0:
                        restore = (slice(iy0, iy1), slice(ix0, ix1)), img_f64[iy0:iy1, ix0:ix1].copy()
                        img_f64[restore[0]] = win[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
                else:  # the box lies entirely outside the frame
                    src = gaussian(img_f64, sigma=sigma, channel_axis=2, preserve_range=True)
        cx = c_x
        if right[i] == 0:  # left hand: mirror the frame, as WiLoR's dataset does
            src = src[:, ::-1, :]
            cx = W - c_x - 1
        trans = _patch_transform(cx, c_y, bbox_size, bbox_size, IMAGE_SIZE, IMAGE_SIZE)
        patch = cv2.warpAffine(
            src, trans, (IMAGE_SIZE, IMAGE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        if restore is not None:
            img_f64[restore[0]] = restore[1]
        patch = np.transpose(patch[:, :, ::-1], (2, 0, 1)).astype(np.float32)  # BGR -> RGB, CHW
        for c in range(3):
            patch[c] = (patch[c] - MEAN[c]) / STD[c]
        items.append(
            {
                "img": np.ascontiguousarray(patch),
                "box_center": center[i].copy(),
                "box_size": float(bbox_size),
                "img_size": np.array([W, H], np.float32),
                "right": float(right[i]),
            }
        )
    return items


# Model
class WilorPoseModel:
    """WiLoR's MANO regressor."""

    def __init__(self, device: str = "cuda", checkpoint: Path = CHECKPOINT):
        import torch

        for p in (checkpoint, MODEL_CONFIG, MANO_DIR / "MANO_RIGHT.pkl", MANO_DIR / "mano_mean_params.npz"):
            if not Path(p).is_file():
                raise FileNotFoundError(f"WiLoR asset not found: {p} (see INSTALL.md)")
        if str(WILOR_ROOT) not in sys.path:
            sys.path.insert(0, str(WILOR_ROOT))
        from wilor.configs import get_config
        from wilor.models import WiLoR

        # As wilor.models.load_wilor, with absolute MANO paths and no training-time renderers
        cfg = get_config(str(MODEL_CONFIG), update_cachedir=True)
        cfg.defrost()
        if "vit" in cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in cfg.MODEL:
            cfg.MODEL.BBOX_SHAPE = list(BBOX_SHAPE)
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
        cfg.MANO.DATA_DIR = str(MANO_DIR)
        cfg.MANO.MODEL_PATH = str(MANO_DIR)
        cfg.MANO.MEAN_PARAMS = str(MANO_DIR / "mano_mean_params.npz")
        cfg.freeze()
        if tuple(cfg.MODEL.BBOX_SHAPE) != BBOX_SHAPE or cfg.MODEL.IMAGE_SIZE != IMAGE_SIZE:
            raise ValueError(
                f"unexpected WiLoR model config: BBOX_SHAPE {cfg.MODEL.BBOX_SHAPE}, IMAGE_SIZE {cfg.MODEL.IMAGE_SIZE}"
            )
        self.cfg = cfg
        self.model = (
            WiLoR.load_from_checkpoint(
                str(checkpoint), strict=False, cfg=cfg, init_renderer=False, map_location="cpu", weights_only=False
            )
            .to(device)
            .eval()
        )
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint)

    def describe(self) -> dict:
        """Model settings and checkpoint hash, for output metadata."""
        return {
            "name": "WiLoR",
            "checkpoint": self.checkpoint.name,
            "checkpoint_sha256": sha256(self.checkpoint),
            "rescale": RESCALE,
            "image_size": IMAGE_SIZE,
        }

    def infer(self, items: list[dict], focal: float) -> dict[str, np.ndarray]:
        """WiLoR on crop_hands() items, focal length px.

        Out: {kpts2d (N, 21, 2) px, cam_t (N, 3) m, joints_local (N, 21, 3) m, rotmat (N, 16, 3, 3), betas (N, 10)};
             left hands mirrored back except rotmat, which stays in WiLoR's right-model convention.
        """
        import torch
        from wilor.utils.renderer import cam_crop_to_full

        b = len(items)
        imgs = torch.stack([torch.as_tensor(it["img"]) for it in items]).to(self.device)
        with torch.inference_mode():
            out = self.model({"img": imgs})
        right = np.asarray([it["right"] for it in items], np.float32)
        mult = torch.as_tensor(2.0 * right - 1.0, device=self.device)  # +1 right, -1 left
        box_c = torch.tensor(np.stack([it["box_center"] for it in items]), dtype=torch.float32, device=self.device)
        box_s = torch.tensor([it["box_size"] for it in items], dtype=torch.float32, device=self.device)
        img_size = torch.tensor(np.stack([it["img_size"] for it in items]), dtype=torch.float32, device=self.device)
        pred_cam = out["pred_cam"].clone()
        pred_cam[:, 1] = mult * pred_cam[:, 1]
        cam_t = cam_crop_to_full(pred_cam, box_c, box_s, img_size, float(focal))
        k = out["pred_keypoints_2d"].clone()
        k[:, :, 0] *= mult[:, None]  # un-mirror left hands
        k = k * box_s[:, None, None] + box_c[:, None, :]
        joints = out["pred_keypoints_3d"].cpu().numpy()
        joints[:, :, 0] *= (2 * right - 1)[:, None]
        mp = out["pred_mano_params"]
        rot = torch.cat([mp["global_orient"].reshape(b, 1, 3, 3), mp["hand_pose"].reshape(b, 15, 3, 3)], 1)
        return {
            "kpts2d": k.cpu().numpy(),
            "cam_t": cam_t.cpu().numpy(),
            "joints_local": joints,
            "rotmat": rot.cpu().numpy(),
            "betas": mp["betas"].reshape(b, 10).cpu().numpy(),
        }


def rotmat_to_aa(rotmat: np.ndarray) -> np.ndarray:
    """(N, 16, 3, 3) rotation matrices -> (N, 48) float32 axis-angle; all-zero matrices -> 0."""
    from scipy.spatial.transform import Rotation

    flat = rotmat.reshape(-1, 3, 3)
    nz = np.abs(flat).sum(axis=(1, 2)) > 0
    aa = np.zeros((len(flat), 3), np.float32)
    if nz.any():
        aa[nz] = Rotation.from_matrix(flat[nz]).as_rotvec().astype(np.float32)
    return aa.reshape(len(rotmat), 48)


# Storage
@dataclass
class HandPoses:
    """Step 04's WiLoR hands, one per step-03 detection row, in the same row layout."""

    frame_idx: np.ndarray  # (T,)
    offsets: np.ndarray  # (T, 2, 2) [start, count] per frame and view
    bbox: np.ndarray  # (N, 4)
    score: np.ndarray  # (N,)
    is_right: np.ndarray  # (N,) bool, the detector's handedness, which WiLoR was run with
    valid: np.ndarray  # (N,) bool, WiLoR returned a hand
    kpts2d: np.ndarray  # (N, 21, 2) float32 px, in the hand's own view
    mano_pose: np.ndarray  # (N, 48) float32 axis-angle, WiLoR's right-model convention
    mano_pose_sided: np.ndarray  # (N, 48) float32 axis-angle, each hand's own model
    mano_betas: np.ndarray  # (N, 10) float32
    cam_t: np.ndarray  # (N, 3) float32 m, MANO origin in the view's camera
    joints_local: np.ndarray  # (N, 21, 3) float32 m, MANO joints before cam_t
    meta: dict = field(default_factory=dict)

    KEYS = (
        "frame_idx",
        "offsets",
        "bbox",
        "score",
        "is_right",
        "valid",
        "kpts2d",
        "mano_pose",
        "mano_pose_sided",
        "mano_betas",
        "cam_t",
        "joints_local",
    )

    def validate(self) -> None:
        """Raise ValueError if the arrays disagree."""
        n = len(self.score)
        shapes = {
            "bbox": (n, 4),
            "is_right": (n,),
            "valid": (n,),
            "kpts2d": (n, N_KPTS, 2),
            "mano_pose": (n, 48),
            "mano_pose_sided": (n, 48),
            "mano_betas": (n, 10),
            "cam_t": (n, 3),
            "joints_local": (n, N_KPTS, 3),
        }
        for k, s in shapes.items():
            if getattr(self, k).shape != s:
                raise ValueError(f"{k} has shape {getattr(self, k).shape}, expected {s}")
        if self.offsets.shape != (len(self.frame_idx), len(CAMERAS), 2) or int(self.offsets[..., 1].sum()) != n:
            raise ValueError("offsets do not cover the rows")

    def save(self, path: Path) -> None:
        """Write to an .npz."""
        self.validate()
        save_npz(
            path,
            compressed=True,
            cameras=np.asarray(CAMERAS),
            meta=json.dumps(self.meta),
            **{k: getattr(self, k) for k in self.KEYS},
        )

    def candidates(self) -> dict[str, np.ndarray]:
        """Per (frame, view, k) arrays, k-th hand by descending score, then box area.

        Out: {row (T, 2, K) (-1 = none), attempted, valid, is_right (-1 = none), det_conf, bbox, kpts2d, mano_pose,
              mano_pose_sided, mano_betas, cam_t, joints_local}.
        """
        T, n_cam = len(self.frame_idx), len(CAMERAS)
        K = max(1, int(self.offsets[..., 1].max(initial=0)))
        row = np.full((T, n_cam, K), -1, np.int64)
        for t in range(T):
            for c in range(n_cam):
                start, count = (int(v) for v in self.offsets[t, c])
                rows = list(range(start, start + count))
                b = self.bbox[rows].astype(np.float32)
                area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                order = sorted(range(count), key=lambda k: (-float(self.score[rows[k]]), -float(area[k])))
                row[t, c, :count] = [rows[k] for k in order]
        has = row >= 0

        def take(a, empty=0):
            return self.gather_rows(a, row, has, empty)

        return {
            "row": row,
            "attempted": has,
            "valid": take(self.valid, False),
            "is_right": take(self.is_right.astype(np.int8), -1),
            "det_conf": take(self.score.astype(np.float32)),
            "bbox": take(self.bbox.astype(np.float32)),
            "kpts2d": take(self.kpts2d),
            "mano_pose": take(self.mano_pose),
            "mano_pose_sided": take(self.mano_pose_sided),
            "mano_betas": take(self.mano_betas),
            "cam_t": take(self.cam_t),
            "joints_local": take(self.joints_local),
        }

    @staticmethod
    def assigned_rows(assignment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Step 05's assignment (T, hand, view) -> (row per (T, view, hand), 0 where none; present (T, view, hand))."""
        rows = assignment.transpose(0, 2, 1)
        present = rows >= 0
        return np.where(present, rows, 0), present

    @staticmethod
    def gather_rows(values: np.ndarray, rows: np.ndarray, present: np.ndarray, fill=0) -> np.ndarray:
        """Gather present rows and fill missing slots, even when there are no detections."""
        out = np.full((*rows.shape, *values.shape[1:]), fill, dtype=values.dtype)
        out[present] = values[rows[present]]
        return out

    @classmethod
    def load(cls, path: Path) -> HandPoses:
        """Read an .npz written by save()."""
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path}: format {meta.get('format')!r}, expected {FORMAT!r}")
            out = cls(**{k: d[k] for k in cls.KEYS}, meta=meta)
        out.validate()
        return out
