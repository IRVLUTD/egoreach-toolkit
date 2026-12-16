from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .files import save_npz, sha256

REPO = Path(__file__).resolve().parents[1]
WILOR_ROOT = REPO / "modules" / "WiLoR"
DEFAULT_WEIGHTS = WILOR_ROOT / "pretrained_models" / "detector.pt"

#: detector input size, px (the checkpoint's training size)
IMGSZ = 512
#: lowest detection score stored (best F1 for the wearer's hands on our labelled frames; WiLoR's demo uses 0.3)
MIN_SCORE = 0.45
CAMERAS = ("stereo_left", "stereo_right")
N_KPTS = 21
FORMAT = "egoreach.hand_detection/1"


class ImageDetections(NamedTuple):
    """The hands detected in one image."""

    bbox: np.ndarray  # (n, 4) float32 [x1, y1, x2, y2] px
    score: np.ndarray  # (n,) float32
    is_right: np.ndarray  # (n,) bool
    kpts2d: np.ndarray  # (n, 21, 3) float32 [x, y, confidence] px


class WilorHandDetector:
    """WiLoR's YOLO hand detector: classes 0 = left, 1 = right, 21 keypoints per hand."""

    def __init__(
        self,
        weights: Path = DEFAULT_WEIGHTS,
        device: str = "cuda",
        min_score: float = MIN_SCORE,
        imgsz: int = IMGSZ,
        agnostic_nms: bool = True,
    ):
        # Before importing Ultralytics: offline, no analytics or auto-installs
        os.environ.setdefault("YOLO_OFFLINE", "1")
        os.environ.setdefault("YOLO_AUTOINSTALL", "0")
        import ultralytics
        from ultralytics import YOLO

        self.weights = Path(weights)
        if not self.weights.is_file():
            raise FileNotFoundError(
                f"WiLoR detector not found: {self.weights}\n  download it as INSTALL.md describes "
                "(modules/WiLoR/pretrained_models/detector.pt)"
            )
        self.model = YOLO(str(self.weights), task="pose")
        names = {int(k): v for k, v in self.model.names.items()}
        kpt_shape = list(getattr(self.model.model, "kpt_shape", None) or self.model.model.yaml.get("kpt_shape", []))
        if self.model.task != "pose" or names != {0: "left", 1: "right"} or kpt_shape != [N_KPTS, 3]:
            raise ValueError(
                f"{self.weights} is not WiLoR's hand detector (task {self.model.task}, classes {names}, "
                f"keypoints {kpt_shape})"
            )
        self.model.to(device)
        self.device = device
        self.min_score, self.imgsz, self.agnostic_nms = float(min_score), int(imgsz), bool(agnostic_nms)
        self.ultralytics_version = ultralytics.__version__

    def describe(self) -> dict:
        """Detector settings and checkpoint hash, for output metadata."""
        return {
            "name": "WiLoR hand detector (YOLOv8m-pose)",
            "checkpoint": self.weights.name,
            "checkpoint_sha256": sha256(self.weights),
            "imgsz": self.imgsz,
            "min_score": self.min_score,
            "agnostic_nms": self.agnostic_nms,
            "classes": {"0": "left", "1": "right"},
            "ultralytics": self.ultralytics_version,
        }

    def detect(self, images_bgr: list[np.ndarray]) -> list[ImageDetections]:
        """BGR images (H, W, 3) uint8 -> one ImageDetections per image."""
        if not images_bgr:
            return []
        results = self.model.predict(
            list(images_bgr),
            conf=self.min_score,
            imgsz=self.imgsz,
            agnostic_nms=self.agnostic_nms,
            device=self.device,
            verbose=False,
        )
        out = []
        for r in results:
            b = r.boxes
            n = len(b)
            kpts = (
                r.keypoints.data.cpu().numpy().astype(np.float32)
                if r.keypoints is not None and n
                else np.zeros((n, N_KPTS, 3), np.float32)
            )
            out.append(
                ImageDetections(
                    bbox=b.xyxy.cpu().numpy().astype(np.float32).reshape(n, 4),
                    score=b.conf.cpu().numpy().astype(np.float32).reshape(n),
                    is_right=(b.cls.cpu().numpy().reshape(n) == 1),
                    kpts2d=kpts.reshape(n, N_KPTS, 3),
                )
            )
        return out


@dataclass
class HandDetections:
    """Step 03's detections, one row per hand; offsets[t, view] = [start, count] of frame t's rows in that view."""

    frame_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # (T,)
    offsets: np.ndarray = field(default_factory=lambda: np.zeros((0, len(CAMERAS), 2), np.int32))  # (T, 2, 2)
    bbox: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # (N, 4)
    score: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # (N,)
    is_right: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # (N,)
    kpts2d: np.ndarray = field(default_factory=lambda: np.zeros((0, N_KPTS, 3), np.float32))  # (N, 21, 3)
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_frames(cls, frames: list[tuple[int, list[ImageDetections]]], meta: dict) -> HandDetections:
        """[(frame_idx, [left-view, right-view ImageDetections])] -> HandDetections."""
        offsets = np.zeros((len(frames), len(CAMERAS), 2), np.int32)
        parts: list[ImageDetections] = []
        start = 0
        for t, (_, per_camera) in enumerate(frames):
            if len(per_camera) != len(CAMERAS):
                raise ValueError(f"frame {frames[t][0]}: {len(per_camera)} views, expected {len(CAMERAS)}")
            for c, d in enumerate(per_camera):
                offsets[t, c] = start, len(d.score)
                start += len(d.score)
                parts.append(d)

        def cat(name, shape, dtype):
            arrays = [getattr(p, name) for p in parts]
            return np.concatenate(arrays).astype(dtype) if arrays else np.zeros(shape, dtype)

        out = cls(
            np.asarray([f for f, _ in frames], np.int64),
            offsets,
            cat("bbox", (0, 4), np.float32),
            cat("score", (0,), np.float32),
            cat("is_right", (0,), bool),
            cat("kpts2d", (0, N_KPTS, 3), np.float32),
            dict(meta),
        )
        out.validate()
        return out

    def validate(self) -> None:
        """Raise ValueError if the arrays disagree."""
        t, n = len(self.frame_idx), len(self.score)
        if self.offsets.shape != (t, len(CAMERAS), 2):
            raise ValueError(f"offsets has shape {self.offsets.shape}, expected {(t, len(CAMERAS), 2)}")
        if (self.bbox.shape, self.is_right.shape, self.kpts2d.shape) != ((n, 4), (n,), (n, N_KPTS, 3)):
            raise ValueError(
                f"row arrays disagree: bbox {self.bbox.shape}, score {self.score.shape}, "
                f"is_right {self.is_right.shape}, kpts2d {self.kpts2d.shape}"
            )
        flat = self.offsets.reshape(-1, 2).astype(np.int64)
        starts = np.concatenate(([0], np.cumsum(flat[:-1, 1]))) if len(flat) else flat[:, 0]
        if not np.array_equal(flat[:, 0], starts) or int(flat[:, 1].sum()) != n:
            raise ValueError("offsets must cover every row once, in frame then camera order")
        if t and np.any(np.diff(self.frame_idx) <= 0):
            raise ValueError("frame_idx must be strictly increasing")

    def rows(self, t: int, camera: int | str) -> slice:
        """Row slice of frame t's hands in `camera` (index or name)."""
        c = CAMERAS.index(camera) if isinstance(camera, str) else int(camera)
        start, count = (int(v) for v in self.offsets[t, c])
        return slice(start, start + count)

    def save(self, path: Path) -> None:
        """Write to an .npz."""
        self.validate()
        save_npz(
            path,
            frame_idx=self.frame_idx,
            cameras=np.asarray(CAMERAS),
            offsets=self.offsets,
            bbox=self.bbox,
            score=self.score,
            is_right=self.is_right,
            kpts2d=self.kpts2d,
            meta=json.dumps(self.meta),
        )

    @classmethod
    def load(cls, path: Path) -> HandDetections:
        """Read an .npz written by save()."""
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path}: format {meta.get('format')!r}, expected {FORMAT!r}")
            if tuple(str(c) for c in d["cameras"]) != CAMERAS:
                raise ValueError(f"{path}: cameras {list(d['cameras'])}, expected {list(CAMERAS)}")
            out = cls(d["frame_idx"], d["offsets"], d["bbox"], d["score"], d["is_right"], d["kpts2d"], meta)
        out.validate()
        return out
