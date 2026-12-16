from __future__ import annotations

import numpy as np

HAND_RGB = ((0, 220, 0), (0, 60, 235))  # left green, right blue: the opaque MANO surface
HAND_LEGEND_RGB = ((110, 240, 90), (70, 170, 255))
PATH_RGB = (176, 176, 176)
FRUSTUM_RGB = (255, 255, 255)
AXES_RGB = ((255, 0, 0), (0, 128, 0), (0, 0, 255))  # camera +X, +Y, +Z
GRID_RGB = (90, 90, 90)
DIFFUSE, GLOSSY = 1.0, 2.0


def frustum_points(size: float) -> np.ndarray:
    """(5, 3) camera-frame apex and far corners of a frustum glyph `size` m deep (OpenCV axes)."""
    hw, hh = 0.6 * size, 0.4 * size
    return np.array([[0, 0, 0], [-hw, -hh, size], [hw, -hh, size], [hw, hh, size], [-hw, hh, size]], np.float64)


FRUSTUM_EDGES = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))


def cylinders(p0, p1, radius, sides: int = 8):
    """Uncapped cylinders between p0 and p1 (S, 3) -> (vertices (S*2*sides, 3), faces); degenerate ones collapse."""
    p0, p1 = np.asarray(p0, np.float64).reshape(-1, 3), np.asarray(p1, np.float64).reshape(-1, 3)
    radius = np.broadcast_to(np.asarray(radius, np.float64), (len(p0),))
    axis = p1 - p0
    length = np.linalg.norm(axis, axis=1)
    ok = np.isfinite(length) & (length > 1e-9)
    axis = np.where(ok[:, None], axis / np.maximum(length, 1e-9)[:, None], [0.0, 0.0, 1.0])
    ref = np.where(np.abs(axis[:, 2:]) > 0.88, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    u = np.cross(axis, ref)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    v = np.cross(axis, u)
    a = np.arange(sides) * (2 * np.pi / sides)
    ring = (u[:, None] * np.cos(a)[None, :, None] + v[:, None] * np.sin(a)[None, :, None]) * radius[:, None, None]
    anchor = np.where(np.isfinite(p0), p0, 0.0)[:, None]
    verts = np.concatenate(
        (
            np.where(ok[:, None, None], p0[:, None] + ring, anchor),
            np.where(ok[:, None, None], p1[:, None] + ring, anchor),
        ),
        axis=1,
    )
    j = np.arange(sides)
    q = (j + 1) % sides
    local = np.concatenate((np.stack((j, sides + j, q), 1), np.stack((q, sides + j, sides + q), 1)))
    faces = local[None] + (np.arange(len(p0)) * 2 * sides)[:, None, None]
    return verts.reshape(-1, 3), faces.reshape(-1, 3)


class Scene:
    """Triangles with one colour and shading mode per vertex, gathered for a single rasterization."""

    def __init__(self):
        self.parts = []

    def add(self, vertices, faces, rgb, mode=DIFFUSE):
        """vertices (V, 3), faces (F, 3), rgb 0-255 per part or per vertex, mode DIFFUSE or GLOSSY."""
        v = np.asarray(vertices, np.float32).reshape(-1, 3)
        if len(v):
            c = np.broadcast_to(np.asarray(rgb, np.float32) / 255.0, (len(v), 3))
            self.parts.append((v, np.asarray(faces, np.int32), c, np.full(len(v), mode, np.float32)))
        return self

    def arrays(self):
        """(vertices (N, 3), faces (F, 3), colours (N, 3), modes (N,)) or None when empty."""
        if not self.parts:
            return None
        offsets = np.cumsum([0] + [len(p[0]) for p in self.parts[:-1]])
        return (
            np.concatenate([p[0] for p in self.parts]),
            np.concatenate([p[1] + o for p, o in zip(self.parts, offsets)]).astype(np.int32),
            np.concatenate([p[2] for p in self.parts]),
            np.concatenate([p[3] for p in self.parts]),
        )


class Rasterizer:
    """nvdiffrast rendering of a Scene seen by an OpenCV pinhole camera -> RGBA float image (H, W, 4)."""

    def __init__(self, width: int, height: int, device: str = "cuda"):
        import nvdiffrast.torch as dr
        import torch

        self.dr, self.torch = dr, torch
        self.W, self.H = int(width), int(height)
        self.device = torch.device(device)
        self.ctx = dr.RasterizeCudaContext(device=self.device)

    def render(self, scene: Scene, R, t, K):
        """World-to-camera R (3, 3), t (3,), intrinsics K (3, 3) -> RGBA (H, W, 4) float CUDA tensor, or None."""
        arrays = scene.arrays()
        if arrays is None:
            return None
        dr, torch = self.dr, self.torch
        v, f, c, m = arrays
        with torch.no_grad():
            dev = self.device
            vt = torch.as_tensor(v, device=dev) @ torch.as_tensor(
                np.asarray(R, np.float32), device=dev
            ).T + torch.as_tensor(np.asarray(t, np.float32), device=dev)
            ft = torch.as_tensor(f, device=dev)
            pos = self._clip(vt, K)[None]
            rast, _ = dr.rasterize(self.ctx, pos, ft, (self.H, self.W), grad_db=False)
            attrs = torch.cat(
                (vt, self._normals(vt, ft), torch.as_tensor(c, device=dev), torch.as_tensor(m, device=dev)[:, None]),
                dim=1,
            )[None]
            frag, _ = dr.interpolate(attrs, rast, ft)
            rgb = shade(frag[..., :3], frag[..., 3:6], frag[..., 6:9], frag[..., 9])
            rgba = torch.cat((rgb, (rast[..., 3:] > 0).to(rgb.dtype)), dim=-1)
            return dr.antialias(rgba, rast, pos, ft)[0].clamp(0.0, 1.0)

    def _clip(self, v, K, near: float = 0.01, far: float = 100.0):
        """Camera-frame vertices (N, 3), intrinsics K -> clip coordinates (N, 4)."""
        torch = self.torch
        z = v[:, 2]
        x = (2.0 * K[0][0] / self.W) * v[:, 0] + (2.0 * (K[0][2] + 0.5) / self.W - 1.0) * z
        y = (2.0 * K[1][1] / self.H) * v[:, 1] + (2.0 * (K[1][2] + 0.5) / self.H - 1.0) * z
        depth = (far + near) / (far - near) * z - 2.0 * far * near / (far - near)
        return torch.stack((x, y, depth, z), -1).contiguous()

    def _normals(self, v, f):
        """Vertices (N, 3), faces (F, 3) -> unit vertex normals (N, 3)."""
        torch = self.torch
        fn = torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n = torch.zeros_like(v)
        for k in range(3):
            n.index_add_(0, f[:, k].long(), fn)
        return torch.nn.functional.normalize(n, dim=1, eps=1e-8)


def shade(position, normal, base, mode):
    """Per-pixel camera-space position, normal, base RGB (..., 3), mode (...) -> shaded RGB (..., 3) in [0, 1]."""
    import torch
    import torch.nn.functional as F

    view = F.normalize(-position, dim=-1, eps=1e-8)
    n = F.normalize(normal, dim=-1, eps=1e-8)
    n = torch.where((n * view).sum(-1, keepdim=True) < 0.0, -n, n)  # two-sided: mirrored hands flip the winding
    key = F.normalize(torch.tensor((-0.42, -0.55, -1.0), device=n.device), dim=0)
    fill = F.normalize(torch.tensor((0.65, 0.25, -0.75), device=n.device), dim=0)
    lamp = F.normalize(torch.tensor((-0.35, -0.45, -1.0), device=n.device), dim=0)
    diffuse = base * (0.38 + 0.70 * (n * lamp).sum(-1).abs())[..., None]
    ndk, ndf = (n * key).sum(-1).clamp_min(0.0), (n * fill).sum(-1).clamp_min(0.0)
    ndv = (n * view).sum(-1).clamp(0.0, 1.0)
    spec_key = (n * F.normalize(key + view, dim=-1, eps=1e-8)).sum(-1).clamp_min(0.0).pow(38.0)
    spec_fill = (n * F.normalize(fill + view, dim=-1, eps=1e-8)).sum(-1).clamp_min(0.0).pow(18.0)
    spec = 0.62 * spec_key + 0.16 * spec_fill + 0.16 * (0.04 + 0.96 * (1.0 - ndv).pow(5.0)) * spec_key
    lin = base.clamp_min(0.0).pow(2.2)  # lit in linear RGB, gamma-encoded at the end
    g = lin * (0.30 + 0.72 * ndk + 0.26 * ndf + (1.0 - ndv).pow(2.2) * 0.22)[..., None] + spec[..., None]
    g = ((g * (1.0 + g / 4.0)) / (1.0 + g) / 1.08).clamp(0.0, 1.0).pow(1.0 / 2.2)
    return torch.where(mode[..., None] > 1.5, g, diffuse).clamp(0.0, 1.0)


def composite(image, rgba, alpha: float = 1.0):
    """BGR uint8 CUDA image (H, W, 3) with an RGBA rendering laid over it at opacity alpha -> new uint8 image."""
    import torch

    if rgba is None:
        return image
    a = rgba[..., 3:] * float(alpha)
    return (image.float() * (1.0 - a) + rgba[..., [2, 1, 0]] * (255.0 * a)).round_().clamp_(0, 255).to(torch.uint8)
