from __future__ import annotations

import random
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

REPO = Path(__file__).resolve().parents[1]
DROIDW_ROOT = REPO / "modules" / "DROID-W"
DEFAULT_WEIGHTS = DROIDW_ROOT / "pretrained" / "droid.pth"
CONFIG = DROIDW_ROOT / "configs" / "droid_w.yaml"

#: DROID-W's 1/8 feature grid reads the depth prior at pixels 3, 11, 19, ... (DepthVideo.slice_h/_w)
CELL = 8
CELL_PIX = CELL // 2 - 1


def import_droidw():
    """Put modules/DROID-W on sys.path."""
    if str(DROIDW_ROOT) not in sys.path:
        sys.path.insert(0, str(DROIDW_ROOT))


def proc_size(width: int, height: int, proc_long: int = 640) -> tuple[int, int]:
    """(w, h) DROID-W tracks at: long side at most proc_long, both multiples of 8."""
    s = min(1.0, proc_long / max(width, height))
    return max(8, int(round(width * s / 8)) * 8), max(8, int(round(height * s / 8)) * 8)


def prior_lut(image_wh, grid_wh, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(row, column) indices into step 01's grid for every pixel of a (w, h) DROID-W frame."""
    iw, ih = image_wh
    gw, gh = grid_wh

    def axis(n: int, image_n: int, grid_n: int) -> np.ndarray:
        x = np.arange(n, dtype=np.float64)
        # Feature-grid pixels read their 8x8 cell's centre, the others the nearest cell
        x[CELL_PIX::CELL] += 0.5
        u = (x + 0.5) / (n / image_n) - 0.5  # image coordinate shown at DROID-W pixel x
        g = (u + 0.5) * (grid_n / image_n) - 0.5  # grid coordinate of that image point
        return np.clip(np.rint(g).astype(np.int64), 0, grid_n - 1)

    return axis(h, ih, gh), axis(w, iw, gw)


class StereoDepthPrior:
    """Step 01's depth for DROID-W: frame index (non-decreasing) -> (h, w) float32 depth tensor, m (0 = none)."""

    def __init__(self, path: Path, size_wh: tuple[int, int], device: str = "cuda"):
        from .disparity_video import iter_frames, read_meta

        self.meta = read_meta(path)
        self.path, self.device = Path(path), device
        self.scale = float(self.meta["disparity_scale"])
        self.fxb = float(self.meta["fx"]) * float(self.meta["baseline_m"])
        self.lut = prior_lut(self.meta["image_size"], self.meta["grid_size"], *size_wh)
        self._frames = iter_frames(path)
        self._pos, self._cur = -1, None

    def __call__(self, index) -> torch.Tensor:
        import torch

        i = int(round(float(index)))
        if i < self._pos:
            raise RuntimeError(f"depth prior asked for frame {i} after frame {self._pos}")
        while self._pos < i:
            try:
                self._cur = next(self._frames)
            except StopIteration:
                raise RuntimeError(f"{self.path} has no frame {i}") from None
            self._pos += 1
        raw = self._cur[np.ix_(*self.lut)]
        d = raw.astype(np.float32) / self.scale
        depth = np.where(raw > 0, self.fxb / np.maximum(d, 1e-6), 0.0).astype(np.float32)
        return torch.from_numpy(depth).to(self.device)


class LeftFrames:
    """Left-video frames decoded on demand, resized to `size_wh` and cached until evicted."""

    def __init__(self, path: Path, size_wh: tuple[int, int], n: int):
        self.path, self.size_wh, self.n = Path(path), tuple(size_wh), int(n)
        self._source = self._decode()
        self._cache: dict[int, np.ndarray] = {}
        self._next = 0

    def _decode(self):
        import av
        import cv2

        with av.open(str(self.path)) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for i, f in enumerate(c.decode(s)):
                if i >= self.n:
                    break
                yield cv2.resize(f.to_ndarray(format="bgr24"), self.size_wh, interpolation=cv2.INTER_LINEAR)

    def __len__(self) -> int:
        return self.n

    def color(self, i: int) -> torch.Tensor:
        """Frame i as a (1, 3, h, w) float RGB tensor in [0, 1]."""
        import torch

        while self._next <= i:
            try:
                self._cache[self._next] = next(self._source)
            except StopIteration:
                raise RuntimeError(f"{self.path} ended at frame {self._next}, expected {self.n}") from None
            self._next += 1
        bgr = self._cache[i]
        rgb = np.ascontiguousarray(bgr[..., ::-1].transpose(2, 0, 1), dtype=np.float32)
        rgb /= 255.0
        return torch.from_numpy(rgb[None])

    def evict_before(self, i: int) -> None:
        """Drop the cached frames before frame i."""
        for k in [k for k in self._cache if k < i]:
            del self._cache[k]


class _Printer:
    """Silent stand-in for DROID-W's printer."""

    def print(self, msg, color=None):
        pass

    def update_pbar(self):
        pass

    def pbar_ready(self):
        pass


def make_config(
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    weights: Path,
    buffer: int,
    out_dir: Path,
    force_keyframe: int = 9,
    gamma_depth: float = 0.01,
) -> dict:
    """DROID-W's config (configs/droid_w.yaml) for this camera, keyframe buffer and output directory."""
    import_droidw()
    from src import config

    cfg = config.load_config(str(CONFIG))
    cfg["scene"] = "egoreach"
    cfg["data"]["output"] = str(out_dir)
    cfg["cam"].update(H=height, W=width, fx=fx, fy=fy, cx=cx, cy=cy, H_out=height, W_out=width, H_edge=0, W_edge=0)
    t = cfg["tracking"]
    t["pretrained"] = str(weights)
    t["buffer"] = int(buffer)
    t["force_keyframe_every_n_frames"] = int(force_keyframe)
    t["backend"]["metric_depth_reg"] = True
    t["uncertainty_params"]["gamma_depth"] = float(gamma_depth)
    t["uncertainty_params"]["visualize"] = False
    return cfg


# Adapted from DROID-W (src/backend.py, Backend.dense_ba and backend_ba), Copyright 2024 The GlORIE-SLAM Authors,
# Apache License 2.0; changed to hold keyframes [0, t_fix) fixed. See NOTICE.
def dense_ba(net, video, cfg, steps: int, t_fix: int | None = None, enable_udba: bool = False) -> int:
    """DROID-W's global BA over every buffered keyframe, [0, t_fix) held fixed; returns the edge count."""
    import torch
    from src.backend import Backend
    from src.factor_graph import FactorGraph

    be = Backend(net, video, cfg)
    t_start, t_end = 0, video.counter.value
    max_factors = ((be.backend_radius + 2) * 2) * (t_end - t_start)
    if be.backend_normalize:
        video.normalize()
    graph = FactorGraph(video, be.update_op, device=be.device, corr_impl="alt", max_factors=max_factors)
    edges = graph.add_backend_proximity_factors(
        t_start, t_end, be.backend_nms, be.backend_radius, be.backend_thresh, max_factors, be.beta, t_start, False
    )
    if edges:
        graph.update_lowmem(
            t0=t_start + 1 if t_fix is None else max(t_start + 1, int(t_fix)),
            t1=t_end,
            itrs=2,
            use_inactive=False,
            steps=steps,
            enable_wq=True,
            enable_update_uncer=False,
            enable_udba=enable_udba,
            visualization_stage=False,
            save_edges_weights=False,
        )
    graph.clear_edges()
    del graph
    torch.cuda.empty_cache()
    video.set_dirty(t_start, t_end)
    video.update_valid_depth_mask()
    return edges


class StreamTracker:
    """DROID-W over a bounded keyframe buffer.

    trig: buffered keyframes that trigger a global BA; keep: newest keyframes kept after it; fix: oldest kept
    keyframes held fixed in the next one. run() -> (T, 4, 4) camera-to-world pose of every frame.
    """

    def __init__(
        self,
        cfg: dict,
        frames: LeftFrames,
        depth_prior: Callable,
        intrinsic,
        *,
        trig: int = 320,
        keep: int = 96,
        fix: int = 32,
        fill_batch: int = 16,
        chunk_metric: bool = True,
        log=print,
    ):
        import torch

        import_droidw()
        import src.motion_filter as motion_filter
        from src.depth_video import DepthVideo
        from src.frontend import Frontend
        from src.modules.droid_net import DroidNet
        from src.trajectory_filler import PoseTrajectoryFiller

        # Use step 01's stereo depth with DROID-W's callback signatures.
        motion_filter.get_metric_depth_estimator = lambda cfg: None
        motion_filter.predict_metric_depth = lambda model, idx, image, cfg, device, save_depth=False: depth_prior(idx)

        self.cfg, self.frames, self.log = cfg, frames, log
        self.intrinsic = intrinsic
        self.device = cfg["device"]
        self.trig, self.keep, self.fix, self.fill_batch = int(trig), int(keep), int(fix), int(fill_batch)
        self.capacity = int(cfg["tracking"]["buffer"])
        if self.capacity < self.trig + self.fill_batch + 1:
            raise ValueError(f"buffer {self.capacity} < trig {self.trig} + fill batch {self.fill_batch} + 1")
        if not (int(cfg["tracking"]["frontend"]["window"]) + 5 < self.keep < self.trig):
            raise ValueError(f"keep {self.keep} must exceed the frontend window + 5 and stay below trig {self.trig}")
        self.chunk_metric = bool(chunk_metric)

        net = DroidNet()
        state = OrderedDict(
            (k.replace("module.", ""), v)
            for k, v in torch.load(cfg["tracking"]["pretrained"], weights_only=True).items()
        )
        for k in ("update.weight.2.weight", "update.weight.2.bias", "update.delta.2.weight", "update.delta.2.bias"):
            state[k] = state[k][:2]  # as upstream SLAM.load_pretrained
        net.load_state_dict(state)
        self.net = net.to(self.device).eval()

        printer = _Printer()
        self.video = DepthVideo(cfg, printer)
        self.motion_filter = motion_filter.MotionFilter(
            self.net, self.video, cfg, thresh=cfg["tracking"]["motion_filter"]["thresh"], device=self.device
        )
        self.frontend = Frontend(self.net, self.video, cfg)
        self.filler = PoseTrajectoryFiller(
            cfg=cfg, net=self.net, video=self.video, printer=printer, device=self.device
        )
        self.filler.setup_feature_extractor()
        # Keep initial slot values because depth_filter reads beyond the newest keyframe.
        self.slots = [
            (k, v)
            for k, v in vars(self.video).items()
            if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == self.capacity and k != "affine_weights"
        ]
        self.fresh = {k: v[-1].clone() for k, v in self.slots}

        self.traj = np.full((len(frames), 4, 4), np.nan)
        self.n_fixed = None  # first BA: only keyframe 0 fixed, as upstream's final BA
        self.next_fill = 0
        self.keyframes: list[int] = []
        self.chunks: list[dict] = []

    def run(self) -> np.ndarray:
        """Track every frame -> (T, 4, 4) camera-to-world poses."""
        import torch

        n = len(self.frames)
        prev_kf = 0
        t0 = time.time()
        for i in range(n):
            image = self.frames.color(i)
            with torch.no_grad():
                force = self.motion_filter.track(i, image, self.intrinsic)
                self.frontend(force, None)
            kf = self.video.counter.value - 1
            if kf != prev_kf and self.frontend.is_initialized and self.video.counter.value == self.frontend.warmup:
                self.frontend.initialize_second_stage(None)
            prev_kf = kf
            if self.frontend.is_initialized and self.video.counter.value >= self.trig:
                prev_kf -= self._chunk(final=False)
            if (i + 1) % 500 == 0:
                self.log(
                    f"  {i + 1}/{n} frames, {len(self.keyframes) + self.video.counter.value} keyframes, "
                    f"{(i + 1) / (time.time() - t0):.1f} fps"
                )
        self._chunk(final=True)
        missing = int(np.isnan(self.traj[:, 0, 0]).sum())
        if missing:
            raise RuntimeError(f"{missing} frames have no pose")
        return self.traj

    def _chunk(self, final: bool) -> int:
        """Global BA, then poses for the retired keyframes' frames; returns the retired count."""
        import torch
        from lietorch import SE3

        n = self.video.counter.value
        t0 = time.time()
        reg = self.video.metric_depth_reg
        self.video.metric_depth_reg = self.chunk_metric and reg
        udba = self.cfg["tracking"]["frontend"]["enable_opt_dyn_mask"]
        torch.cuda.empty_cache()
        dense_ba(self.net, self.video, self.cfg, 7, t_fix=self.n_fixed, enable_udba=udba)
        torch.cuda.empty_cache()
        dense_ba(self.net, self.video, self.cfg, 12, t_fix=self.n_fixed, enable_udba=udba)
        self.video.metric_depth_reg = reg
        ba_s = time.time() - t0

        retire = n if final else n - self.keep
        ts = self.video.timestamp[:n].round().long().cpu().numpy()
        frame_hi = len(self.frames) if final else int(ts[retire])
        self._fill(range(self.next_fill, frame_hi))
        self.traj[ts[:retire]] = SE3(self.video.poses[:retire].clone()).inv().matrix().data.cpu().numpy()
        self.keyframes.extend(int(t) for t in ts[:retire])
        self.chunks.append(
            {
                "keyframes_in_buffer": n,
                "retired": retire,
                "frames_published": frame_hi - self.next_fill,
                "ba_s": round(ba_s, 2),
                "total_s": round(time.time() - t0, 2),
            }
        )
        self.next_fill = frame_hi
        if not final:
            self._compact(retire)
            self.frames.evict_before(frame_hi)
            self.n_fixed = self.fix
        self.log(f"  chunk {len(self.chunks)}: {self.chunks[-1]}")
        return retire

    def _fill(self, frames) -> None:
        """Poses of `frames` from DROID-W's trajectory filler; the buffer is restored afterwards."""
        import torch

        frames = list(frames)
        if not frames:
            return
        n = self.video.counter.value
        span = slice(n, n + self.fill_batch)
        saved = {k: v[span].clone() for k, v in self.slots}
        disps_up = self.video.disps_up[:n].clone()
        fill = self.filler._PoseTrajectoryFiller__fill
        with torch.no_grad():
            for b in range(0, len(frames), self.fill_batch):
                ids = frames[b : b + self.fill_batch]
                (gs,) = fill(ids, [self.frames.color(f) for f in ids], None, [self.intrinsic] * len(ids), None)
                self.traj[ids] = gs.inv().matrix().data.cpu().numpy()
        for k, v in self.slots:
            v[span] = saved[k]
        self.video.disps_up[:n] = disps_up

    def _compact(self, r: int) -> None:
        """Drop the oldest r keyframes from the video buffer and the frontend graph."""
        cap = self.capacity
        with self.video.get_lock():
            for k, v in self.slots:
                v[: cap - r] = v[r:].clone()
                v[cap - r :] = self.fresh[k]
            self.video.counter.value -= r
        g = self.frontend.graph
        old = (g.ii < r) | (g.jj < r)
        if bool(old.any()):
            g.rm_factors(old, store=False)
        g.ii, g.jj = g.ii - r, g.jj - r
        # Edges touching dropped keyframes are dead: FactorGraph.update reuses an edge only with both ends >= t0 - 3
        keep = (g.ii_inac >= r) & (g.jj_inac >= r)
        g.ii_inac, g.jj_inac = g.ii_inac[keep] - r, g.jj_inac[keep] - r
        g.target_inac, g.weight_inac = g.target_inac[:, keep], g.weight_inac[:, keep]
        keep_bad = (g.ii_bad >= r) & (g.jj_bad >= r)
        g.ii_bad, g.jj_bad = g.ii_bad[keep_bad] - r, g.jj_bad[keep_bad] - r
        g.damping[: cap - r] = g.damping[r:].clone()
        g.damping[cap - r :] = 1e-6
        self.frontend.t1 -= r


def seed_everything(seed: int) -> None:
    """Seed torch, numpy and random; deterministic cuDNN."""
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
