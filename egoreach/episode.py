from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

#: Input files of an episode (docs/episode_format.md).
LEFT_VIDEO = "stereo_left.mp4"
RIGHT_VIDEO = "stereo_right.mp4"
CALIB = "calib.yaml"
TIMESTAMPS = "timestamps.jsonl"
IMU = "imu.jsonl"

#: Output file of each step (01-08), written into the episode directory.
FFS_STEREO_DEPTH = "ffs_stereo_depth.mkv"
DROIDW_CAMERA_POSE = "droidw_camera_pose.npz"
WILOR_HAND_DETECTION = "wilor_hand_detection.npz"
WILOR_HAND_POSE = "wilor_hand_pose.npz"
HAND_TRACKS = "hand_tracks.npz"
MANO_STEREO_FIT = "mano_stereo_fit.npz"
HAND_POSE = "hand_pose.npz"
POSE_TEASER = "pose_teaser.mp4"


class EpisodeError(ValueError):
    pass


@dataclass(frozen=True)
class StereoCalib:
    """Rectified stereo calibration of an episode (calib.yaml)."""

    width: int
    height: int
    K: np.ndarray  # (3, 3), px
    baseline_m: float
    T_left_imu: np.ndarray | None  # (4, 4): X_left = T_left_imu @ X_imu, rectified left camera frame
    timeshift_cam_imu_s: float = 0.0  # t_imu = t_cam + shift (Kalibr's timeshift_cam_imu)

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @classmethod
    def load(cls, path: Path) -> StereoCalib:
        """Read and check calib.yaml; raises EpisodeError if it is malformed."""
        import yaml

        d = yaml.safe_load(Path(path).read_text())
        try:
            width, height = (int(v) for v in d["image_size"])
            K = np.asarray(d["K"], dtype=np.float64)
            baseline = float(d["baseline_m"])
        except (KeyError, TypeError, ValueError) as e:
            raise EpisodeError(f"{path}: needs image_size [w, h], K (3x3) and baseline_m ({e})") from e
        if K.shape != (3, 3) or not np.allclose(K[2], [0, 0, 1]) or K[0, 1] != 0 or K[1, 0] != 0:
            raise EpisodeError(f"{path}: K must be a 3x3 pinhole matrix [[fx,0,cx],[0,fy,cy],[0,0,1]]")
        if min(K[0, 0], K[1, 1], width, height, baseline) <= 0:
            raise EpisodeError(f"{path}: fx, fy, image_size and baseline_m must be positive")
        T = d.get("T_left_imu")
        if T is not None:
            T = np.asarray(T, dtype=np.float64)
            if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
                raise EpisodeError(f"{path}: T_left_imu must be a 4x4 rigid transform")
            R = T[:3, :3]
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
                raise EpisodeError(f"{path}: T_left_imu's rotation is not a rotation matrix")
        try:
            shift = float(d.get("timeshift_cam_imu_s") or 0.0)
        except (TypeError, ValueError) as e:
            raise EpisodeError(f"{path}: timeshift_cam_imu_s must be a number of seconds ({e})") from e
        if not np.isfinite(shift):
            raise EpisodeError(f"{path}: timeshift_cam_imu_s must be finite")
        return cls(width, height, K, baseline, T, shift)


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


class Episode:
    """An episode directory: input paths, calibration, timestamps and IMU, each loaded on first use."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.is_dir():
            raise EpisodeError(f"episode directory not found: {self.root}")

    def path(self, name: str) -> Path:
        return self.root / name

    @property
    def left_video(self) -> Path:
        return self._required(LEFT_VIDEO)

    @property
    def right_video(self) -> Path:
        return self._required(RIGHT_VIDEO)

    def _required(self, name: str) -> Path:
        p = self.root / name
        if not p.is_file():
            raise EpisodeError(f"missing {name} in {self.root} (see docs/episode_format.md)")
        return p

    @cached_property
    def calib(self) -> StereoCalib:
        return StereoCalib.load(self._required(CALIB))

    @cached_property
    def timestamps_ns(self) -> np.ndarray:
        """(T,) int64 frame capture times, ns."""
        rows = _read_jsonl(self._required(TIMESTAMPS))
        if [r.get("frame_idx") for r in rows] != list(range(len(rows))):
            raise EpisodeError(f"{TIMESTAMPS}: frame_idx must be 0, 1, 2, ... with one line per frame")
        ts = np.array([r["ts_ns"] for r in rows], dtype=np.int64)
        if len(ts) and np.any(np.diff(ts) <= 0):
            raise EpisodeError(f"{TIMESTAMPS}: ts_ns must be strictly increasing")
        return ts

    @property
    def num_frames(self) -> int:
        return len(self.timestamps_ns)

    @cached_property
    def imu(self) -> dict[str, np.ndarray] | None:
        """{ts_ns (N,), accel (N, 3) m/s^2, gyro (N, 3) rad/s, frame_clock_ns (N,)}, or None without imu.jsonl."""
        p = self.root / IMU
        if not p.is_file():
            return None
        rows = _read_jsonl(p)
        try:
            out = {
                "ts_ns": np.array([r["ts_ns"] for r in rows], dtype=np.int64),
                "accel": np.array([r["accel"] for r in rows], dtype=np.float64).reshape(-1, 3),
                "gyro": np.array([r["gyro"] for r in rows], dtype=np.float64).reshape(-1, 3),
            }
        except (KeyError, ValueError) as e:
            raise EpisodeError(f"{IMU}: every line needs ts_ns, accel [3] and gyro [3] ({e})") from e
        if len(rows) and np.any(np.diff(out["ts_ns"]) <= 0):
            raise EpisodeError(f"{IMU}: ts_ns must be strictly increasing")
        out["frame_clock_ns"] = out["ts_ns"] - int(round(self.calib.timeshift_cam_imu_s * 1e9))
        return out

    def check_videos(self) -> None:
        """Raise EpisodeError unless both videos match calib.yaml's image size and the frame count."""
        from .video import video_info

        for name in (LEFT_VIDEO, RIGHT_VIDEO):
            info = video_info(self._required(name))
            if (info["width"], info["height"]) != (self.calib.width, self.calib.height):
                raise EpisodeError(
                    f"{name} is {info['width']}x{info['height']}, calib.yaml image_size is "
                    f"{self.calib.width}x{self.calib.height}"
                )
            if info["frames"] and info["frames"] != self.num_frames:
                raise EpisodeError(f"{name} has {info['frames']} frames, {TIMESTAMPS} has {self.num_frames}")
