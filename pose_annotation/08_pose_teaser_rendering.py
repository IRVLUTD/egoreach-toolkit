#!/usr/bin/env python3
"""Step 08: a teaser video of the final hand poses and the head (camera) trajectory.

In:  <episode>/stereo_left.mp4, calib.yaml, timestamps.jsonl, droidw_camera_pose.npz, hand_pose.npz
Out: <episode>/pose_teaser.mp4: camera view with the MANO hands | world view from one fixed camera with the head
     trajectory and the hands; <episode>/pose_teaser_stills.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from egoreach import render as rd  # noqa: E402
from egoreach.episode import DROIDW_CAMERA_POSE, HAND_POSE, POSE_TEASER, Episode  # noqa: E402
from egoreach.files import load_camera_poses  # noqa: E402
from egoreach.video import iter_video_range, prefetch  # noqa: E402

HAND_ALPHA = 0.85  # opacity of the hands over the video
BAR = 56  # px, header bar
TRAIL_S = 10.0  # s of head path drawn bright
FRUSTUM_M = 0.10
GRID_M = 0.10  # grid spacing; every 5th line is brighter
FIT_PCT = 99.5  # % of the head and wrist positions the fixed world camera keeps in view
SOURCE = {1: "seen in both views", 2: "seen in the left view", 3: "filled over time", 4: "filled over time"}


def hand_vertices(hp, mano, device):
    """hand_pose.npz arrays, MANO layers -> (camera-frame vertices (T, 2, 778, 3), NaN where no hand; faces)."""
    import torch

    from egoreach.mano import mano_local

    T = len(hp["mano_valid"])
    verts = np.full((T, 2, 778, 3), np.nan, np.float32)
    faces = {s: mano.layers[side].get_mano_closed_faces().numpy() for s, side in enumerate(("left", "right"))}
    for s in (0, 1):
        idx = np.flatnonzero(hp["mano_valid"][:, s])
        for a in range(0, len(idx), 512):
            sel = idx[a : a + 512]
            n = len(sel)
            with torch.no_grad():
                _, v = mano_local(
                    mano,
                    torch.as_tensor(hp["mano_betas"][s], device=device),
                    torch.zeros((n, 3), device=device),
                    torch.as_tensor(hp["mano_pose"][sel, s, 3:], device=device),
                    torch.full((n,), -1.0 if s == 0 else 1.0, device=device),
                    want_verts=True,
                )
            v = np.einsum("nij,nkj->nki", hp["mano_cam_R"][sel, s], v.cpu().numpy())
            verts[sel, s] = v + hp["mano_trans"][sel, s, None]
    return verts, faces


def fixed_view(points, up, heading, yaw_deg, elev_deg, fov_deg, W, H):
    """World view behind the wearer that keeps FIT_PCT % of the points in view.

    In:  points (N, 3), up and heading (3,), yaw, elevation and field of view deg, panel W, H px.
    Out: world-to-camera R (3, 3), t (3,), intrinsics K (3, 3), OpenCV axes.
    """
    a, e = np.radians(yaw_deg), np.radians(elev_deg)
    side = np.cross(up, heading)
    h = np.cos(a) * heading + np.sin(a) * side
    f = np.cos(e) * h - np.sin(e) * up
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])
    ty = np.tan(np.radians(fov_deg) / 2) * 0.92
    tx = ty * W / H
    centre = np.median(points, axis=0)
    for _ in range(6):  # alternate: distance that fits FIT_PCT % of the points, then re-centre their image box
        rel = points - centre
        x, y, z = rel @ r, rel @ u, rel @ f
        dist = float(np.percentile(np.maximum(np.abs(x) / tx, np.abs(y) / ty) - z, FIT_PCT))
        d = np.maximum(dist + z, 1e-3)
        mx = 0.5 * sum(np.percentile(x / d, (100 - FIT_PCT, FIT_PCT)))
        my = 0.5 * sum(np.percentile(y / d, (100 - FIT_PCT, FIT_PCT)))
        centre = centre + dist * (mx * r + my * u)
    eye = centre - dist * f
    fpx = (H / 2) / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[fpx, 0, (W - 1) / 2], [0, fpx, (H - 1) / 2], [0, 0, 1]])
    return R, -R @ eye, K


def project(P, R, t, K):
    """World points (..., 3) -> (pixels (..., 2), depth (...))."""
    c = P @ R.T + t
    z = c[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([K[0, 0] * c[..., 0] / z + K[0, 2], K[1, 1] * c[..., 1] / z + K[1, 2]], -1), z


def draw_grid(img, R, t, K, origin, e1, e2, half, fade_m):
    """Grid lines every GRID_M on the plane origin + a e1 + b e2, |a|, |b| <= half, fading away from origin."""
    import cv2

    n = int(round(half / GRID_M))
    s = np.linspace(-half, half, 4 * n + 1)
    for k in range(-n, n + 1):
        major = k % 5 == 0
        for p in (origin + k * GRID_M * e1 + s[:, None] * e2, origin + k * GRID_M * e2 + s[:, None] * e1):
            uv, z = project(p, R, t, K)
            for j in range(len(p) - 1):
                if min(z[j], z[j + 1]) < 0.05:
                    continue
                d = np.linalg.norm(0.5 * (p[j] + p[j + 1]) - origin)
                w = np.clip(1.0 - d / fade_m, 0.0, 1.0) * (1.0 if major else 0.6)
                c = tuple(int(v * w * (1.6 if major else 1.0)) for v in rd.GRID_RGB[::-1])
                a, b = tuple(np.round(uv[j]).astype(int)), tuple(np.round(uv[j + 1]).astype(int))
                cv2.line(img, a, b, c, 1, cv2.LINE_AA)


def legend(img, rows, note=()):
    """Swatches and plain text on a solid dark box, bottom left."""
    import cv2

    h = 14 + 24 * len(rows) + (6 + 22 * len(note) if note else 0)
    top = img.shape[0] - 14 - h
    cv2.rectangle(img, (14, top), (330, top + h), (34, 34, 34), -1)
    for i, (text, rgb) in enumerate(rows):
        y = top + 26 + 24 * i
        cv2.rectangle(img, (26, y - 13), (44, y + 3), tuple(int(c) for c in rgb[::-1]), -1)
        cv2.putText(img, text, (56, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for j, text in enumerate(note):
        y = top + 26 + 24 * len(rows) + 6 + 22 * j
        cv2.putText(img, text, (26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)


def nvenc_available(width: int, height: int) -> bool:
    """Whether the GPU's H.264 encoder opens at this size."""
    import av

    try:
        cc = av.CodecContext.create("h264_nvenc", "w")
        cc.width, cc.height, cc.pix_fmt, cc.time_base = width, height, "yuv420p", Fraction(1, 30)
        cc.encode(av.VideoFrame(width, height, "yuv420p"))
        return True
    except Exception:  # noqa: BLE001 -- no NVENC: fall back to libx264
        return False


class VideoWriter:
    """H.264 (NVENC, else libx264; yuv420p) from BGR frames, written to a partial file and renamed on close."""

    def __init__(self, path: Path, width: int, height: int, fps: float):
        import av

        self.path, self.tmp = path, path.with_name(path.stem + ".partial" + path.suffix)
        self.c = av.open(str(self.tmp), "w")
        self.codec = "h264_nvenc" if nvenc_available(width, height) else "libx264"
        self.s = self.c.add_stream(self.codec, rate=Fraction(round(fps * 1000), 1000))
        self.s.width, self.s.height, self.s.pix_fmt = width, height, "yuv420p"
        self.s.options = (
            {"preset": "p5", "rc": "vbr", "cq": "21", "b": "0"}
            if self.codec == "h264_nvenc"
            else {"crf": "20", "preset": "veryfast"}
        )

    def write(self, bgr: np.ndarray) -> None:
        import av

        for p in self.s.encode(av.VideoFrame.from_ndarray(bgr, format="bgr24")):
            self.c.mux(p)

    def close(self) -> None:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
        self.tmp.replace(self.path)

    def abort(self) -> None:
        try:
            self.c.close()
        finally:
            self.tmp.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Step 08: a teaser video of the final hand poses and the head trajectory."
    )
    ap.add_argument("episode", type=Path, help="episode directory (docs/episode_format.md)")
    ap.add_argument("--out", type=Path, default=None, help=f"output video (default: <episode>/{POSE_TEASER})")
    ap.add_argument("--start", type=int, default=0, help="first frame (default 0)")
    ap.add_argument("--end", type=int, default=None, help="frame after the last one (default: all)")
    ap.add_argument("--panel-height", type=int, default=720, help="height of both panels, px (default 720)")
    ap.add_argument("--yaw-deg", type=float, default=30.0, help="world view: turn from behind the wearer (default 30)")
    ap.add_argument("--elev-deg", type=float, default=35.0, help="world view: look-down angle (default 35)")
    ap.add_argument("--fov-deg", type=float, default=40.0, help="world view: vertical field of view (default 40)")
    ap.add_argument("--device", default="cuda", help="CUDA device for MANO and rendering (default cuda)")
    args = ap.parse_args()

    import cv2
    import torch

    from egoreach.mano import ManoLayers

    ep = Episode(args.episode)
    calib = ep.calib
    out = args.out or ep.path(POSE_TEASER)
    with np.load(ep.path(HAND_POSE), allow_pickle=False) as z:
        hp = {k: z[k] for k in z.files if k != "meta"}
    T = len(hp["frame_idx"])
    R_c2w, t_c2w, gravity_aligned = load_camera_poses(ep.path(DROIDW_CAMERA_POSE), hp["frame_idx"])
    start = args.start
    end = T if args.end is None else min(T, args.end)
    if not 0 <= start < end:
        ap.error(f"expected a nonempty frame range within the {T} annotated frames")
    if args.panel_height <= 0 or args.panel_height % 2:
        ap.error("--panel-height must be a positive even number for H.264")
    ts = ep.timestamps_ns
    fps = 1e9 / float(np.median(np.diff(ts))) if len(ts) > 1 else 30.0
    t0 = time.time()

    cam_verts, faces = hand_vertices(hp, ManoLayers(args.device), args.device)
    world_verts = np.einsum("tij,tskj->tski", R_c2w, cam_verts) + t_c2w[:, None, None]
    print(
        f"episode {ep.root}: frames {start}-{end - 1} of {T}, {hp['mano_valid'].sum(0).tolist()} hand frames (L, R), "
        f"gravity-aligned world: {bool(gravity_aligned)}; MANO vertices in {time.time() - t0:.0f} s"
    )

    # World view: one fixed camera for the whole episode, framing the head path and all hands
    H = args.panel_height
    W = int(round(H * calib.width / calib.height / 2)) * 2
    up = np.array([0.0, 0.0, 1.0]) if gravity_aligned else -R_c2w[0][:, 1]
    heading = np.cross(up, R_c2w[:, :, 0])  # the wearer's facing direction: up x camera right
    heading -= (heading @ up)[:, None] * up
    heading = heading[np.linalg.norm(heading, axis=1) > 1e-6]
    heading = heading / np.linalg.norm(heading, axis=1, keepdims=True)
    heading = heading.mean(0) / np.linalg.norm(heading.mean(0))
    wrists = hp["joints_world"][:, :, 0][hp["mano_valid"]]
    points = np.concatenate([t_c2w[start:end], wrists])
    Rv, tv, Kv = fixed_view(points, up, heading, args.yaw_deg, args.elev_deg, args.fov_deg, W, H)
    floor = float(np.percentile(points @ up, 0.5)) - 0.03
    lo, hi = np.percentile(points, 0.5, axis=0), np.percentile(points, 99.5, axis=0)
    centre = 0.5 * (lo + hi)
    side = np.cross(up, heading)
    origin = centre - (centre @ up - floor) * up
    # Grid lines on the GRID_M lattice
    origin = origin - (origin @ heading % GRID_M) * heading - (origin @ side % GRID_M) * side
    half = np.ceil((0.5 * np.linalg.norm(hi - lo) + 0.6) / GRID_M) * GRID_M
    background = np.zeros((H, W, 3), np.uint8)
    draw_grid(background, Rv, tv, Kv, origin, heading, side, half, half)
    note = () if gravity_aligned else ("world not gravity-aligned:", "up = the first frame's camera up")
    chrome = np.zeros((H, W, 3), np.uint8)  # 3D scene legend
    legend(
        chrome,
        [
            ("left hand", rd.HAND_LEGEND_RGB[0]),
            ("right hand", rd.HAND_LEGEND_RGB[1]),
            ("head: camera frustum, axes x y z", rd.FRUSTUM_RGB),
            (f"head path, last {TRAIL_S:g} s bright", rd.PATH_RGB),
            (f"grid {GRID_M * 100:g} cm, below the hands", (150, 150, 150)),
        ],
        note,
    )
    dev = torch.device(args.device)
    background_t = torch.as_tensor(background, device=dev)
    chrome_t = torch.as_tensor(chrome, device=dev)
    over_t = torch.as_tensor(chrome.any(-1), device=dev)[..., None]
    path_v, path_f = rd.cylinders(t_c2w[:-1], t_c2w[1:], 0.002, sides=6)
    per_seg = 12  # vertices and faces per path segment (2 rings of 6)
    trail_n = int(round(TRAIL_S * fps))
    fr = rd.frustum_points(FRUSTUM_M)

    # Camera view: the video with the hands, rendered with the episode's intrinsics scaled to the panel
    sx, sy = W / calib.width, H / calib.height
    Ka = np.array(
        [
            [calib.K[0, 0] * sx, 0, (calib.K[0, 2] + 0.5) * sx - 0.5],
            [0, calib.K[1, 1] * sy, (calib.K[1, 2] + 0.5) * sy - 0.5],
            [0, 0, 1],
        ]
    )
    ren = rd.Rasterizer(W, H, args.device)

    writer = VideoWriter(out, 2 * W, H + BAR, fps)
    stills_at = set(np.linspace(start, end - 1, 8).round().astype(int).tolist())
    stills = []
    last_frame = start - 1
    try:
        for i, frame in prefetch(iter_video_range(ep.left_video, start, end)):
            ok = [s for s in (0, 1) if hp["mano_valid"][i, s]]
            A = torch.as_tensor(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), device=dev)
            sc = rd.Scene()
            for s in ok:
                sc.add(cam_verts[i, s], faces[s], rd.HAND_RGB[s], rd.GLOSSY)
            A = rd.composite(A, ren.render(sc, np.eye(3), np.zeros(3), Ka), HAND_ALPHA)

            sc = rd.Scene()
            if i > start:
                sc.add(
                    path_v[start * per_seg : i * per_seg],
                    path_f[start * per_seg : i * per_seg] - start * per_seg,
                    (95, 95, 95),
                )
            k0 = max(start, i - trail_n)
            if i > k0:
                v, f = rd.cylinders(t_c2w[k0:i], t_c2w[k0 + 1 : i + 1], 0.0035, sides=6)
                age = np.repeat(np.arange(k0, i) - (i - trail_n), per_seg) / trail_n
                sc.add(v, f, 95 + (np.array(rd.PATH_RGB) - 95) * age[:, None] ** 1.2)
            corners = fr @ R_c2w[i].T + t_c2w[i]
            e = np.array(rd.FRUSTUM_EDGES)
            v, f = rd.cylinders(corners[e[:, 0]], corners[e[:, 1]], 0.003, sides=6)
            sc.add(v, f, rd.FRUSTUM_RGB)
            for a in range(3):
                v, f = rd.cylinders(t_c2w[i], t_c2w[i] + 0.6 * FRUSTUM_M * R_c2w[i][:, a], 0.0035, sides=6)
                sc.add(v, f, rd.AXES_RGB[a])
            for s in ok:
                sc.add(world_verts[i, s], faces[s], rd.HAND_RGB[s], rd.GLOSSY)
            B = torch.where(over_t, chrome_t, rd.composite(background_t, ren.render(sc, Rv, tv, Kv)))

            bar = np.zeros((BAR, 2 * W, 3), np.uint8)
            state = "    ".join(
                f"{('left', 'right')[s]} hand: {SOURCE.get(int(hp['state_source'][i, s]), '-')}" for s in ok
            )
            cv2.putText(
                bar,
                f"{ep.root.name}    t = {(i - start) / fps:6.2f} s    frame {i}    {state}",
                (14, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                bar,
                "camera view: MANO hands over the left image",
                (14, 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                bar,
                "world view (fixed camera): head trajectory and hands",
                (W + 14, 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            img = np.vstack([bar, torch.cat([A, B], dim=1).cpu().numpy()])
            writer.write(img)
            last_frame = i
            if i in stills_at:
                stills.append(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            if (i - start + 1) % 500 == 0:
                rate = (i - start + 1) / (time.time() - t0)
                print(f"  {i - start + 1}/{end - start} frames, {rate:.1f} fps", flush=True)
        if last_frame != end - 1:
            raise RuntimeError(f"{ep.left_video} ended before frame {end - 1}")
    except BaseException:
        writer.abort()
        raise
    else:
        writer.close()
    if stills:
        while len(stills) % 2:
            stills.append(np.zeros_like(stills[0]))
        sheet = np.vstack([np.hstack(stills[k : k + 2]) for k in range(0, len(stills), 2)])
        sheet_path = out.with_name(out.stem + "_stills.jpg")
        if not cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"could not write {sheet_path}")
    print(f"done: {end - start} frames in {time.time() - t0:.0f} s ({writer.codec}) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
