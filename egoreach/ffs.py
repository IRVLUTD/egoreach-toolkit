from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .files import sha256

REPO = Path(__file__).resolve().parents[1]
FFS_ROOT = REPO / "modules" / "Fast-FoundationStereo"
DEFAULT_WEIGHTS = FFS_ROOT / "weights" / "23-36-37" / "model_best_bp2_serialize.pth"


class FastFoundationStereo:
    """Fast-FoundationStereo on rectified image pairs."""

    def __init__(
        self,
        weights: Path = DEFAULT_WEIGHTS,
        input_long: int = 640,
        valid_iters: int = 8,
        max_disp: int = 224,
        device: str = "cuda",
        deterministic: bool = True,
    ):
        import torch

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(
                f"Fast-FoundationStereo checkpoint not found: {weights}\n"
                "  download it as modules/Fast-FoundationStereo/readme.md describes (folder weights/23-36-37/)"
            )
        if max_disp % 32 or not 0 < max_disp <= 416:
            raise ValueError(f"max_disp must be a multiple of 32 in (0, 416], got {max_disp}")
        if deterministic:
            # Deterministic cuDNN algorithms for the 3D cost-volume convolutions
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        if str(FFS_ROOT) not in sys.path:
            sys.path.insert(0, str(FFS_ROOT))
        import core.foundation_stereo  # noqa: F401 -- the pickle refers to these classes
        from core.utils.utils import InputPadder
        from Utils import AMP_DTYPE

        self._torch, self._InputPadder, self._amp_dtype = torch, InputPadder, AMP_DTYPE
        self.device = torch.device(device)
        self.weights, self.input_long, self.valid_iters, self.max_disp = weights, input_long, valid_iters, max_disp
        self.cost_volume = "pytorch1"  # upstream's deterministic cost-volume path (the demo's choice)

        model = torch.load(str(weights), map_location="cpu", weights_only=False)
        model.args.valid_iters = valid_iters
        model.args.max_disp = max_disp
        self.model = model.to(self.device).eval()

    def grid_size(self, width: int, height: int) -> tuple[int, int]:
        """(w, h) the model runs at for a (width, height) image: long side at most input_long."""
        scale = min(1.0, self.input_long / max(width, height))
        return int(round(width * scale)), int(round(height * scale))

    def describe(self) -> dict:
        """Model settings and checkpoint hash, for output metadata."""
        return {
            "name": "Fast-FoundationStereo",
            "checkpoint": f"{self.weights.parent.name}/{self.weights.name}",
            "checkpoint_sha256": sha256(self.weights),
            "input_long": self.input_long,
            "valid_iters": self.valid_iters,
            "max_disp_model_px": self.max_disp,
            "cost_volume": self.cost_volume,
            "amp_dtype": str(self._amp_dtype).replace("torch.", ""),
            "resize": "area, rounded to uint8",
        }

    def disparity(self, left: np.ndarray, right: np.ndarray):
        """Left, right (H, W, 3) uint8 RGB -> (h, w) float32 disparity tensor on the model grid, full-resolution px."""
        torch = self._torch
        import torch.nn.functional as F

        H, W = left.shape[:2]
        w, h = self.grid_size(W, H)
        with torch.inference_mode():
            pair = torch.from_numpy(np.stack([left, right])).to(self.device, non_blocking=True)
            pair = pair.permute(0, 3, 1, 2).float()
            if (w, h) != (W, H):
                pair = F.interpolate(pair, size=(h, w), mode="area")
            pair = pair.round().clamp(0, 255)
            padder = self._InputPadder(pair[:1].shape, divis_by=32, force_square=False)
            x0, x1 = padder.pad(pair[:1], pair[1:])
            with torch.amp.autocast("cuda", enabled=True, dtype=self._amp_dtype):
                disp = self.model.forward(
                    x0, x1, iters=self.valid_iters, test_mode=True, optimize_build_volume=self.cost_volume
                )
            disp = padder.unpad(disp.float()).reshape(h, w)
            return disp * (W / w)
