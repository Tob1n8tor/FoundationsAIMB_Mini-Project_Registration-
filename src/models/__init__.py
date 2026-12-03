"""Unified model factory for all TransMorph variants (Tasks 2, 3, and Bonus).

Important architectural note discovered in the official repository:
- The official OASIS checkpoints (`OASIS/TransMorph/models/TransMorph.py`) use a
  4-stage decoder (`up0..up3`) that predicts a half-resolution flow field and
  trilinearly upsamples it 2x (`align_corners=False`).
- The official IXI checkpoints (`IXI/TransMorph/models/TransMorph.py`) use a
  5-stage decoder (`up0..up4`) that predicts a full-resolution flow field
  (`align_corners=True`).

This factory loads every official checkpoint without altering weights or architecture,
and exposes a single `forward_pair(model, moving, fixed)` helper across all variants.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from . import TransMorph as TM_IXI
from . import TransMorph_oasis as TM_OASIS
from . import TransMorph_bspl as TM_BSPL
from . import TransMorph_diff as TM_DIFF
from . import TransMorph_Bayes as TM_BAYES


SUPPORTED_VARIANTS = (
    "TransMorph-OASIS",
    "TransMorph-Large-OASIS",
    "TransMorph-IXI",
    "TransMorph-bspl",
    "TransMorph-diff",
    "TransMorph-Bayes",
)


def get_device(prefer: Optional[str] = None) -> torch.device:
    """Select computation device cleanly (CUDA -> MPS if 3D grid_sample works -> CPU)."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            x = torch.zeros((1, 1, 4, 4, 4), device="mps")
            g = torch.zeros((1, 4, 4, 4, 3), device="mps")
            torch.nn.functional.grid_sample(x, g, align_corners=True)
            return torch.device("mps")
        except Exception:
            pass
    return torch.device("cpu")


def build_transmorph(
    variant: str,
    img_size: Tuple[int, int, int] = (160, 192, 224),
) -> nn.Module:
    """Instantiate an official TransMorph architecture by variant name."""
    if variant == "TransMorph-OASIS":
        cfg = TM_OASIS.CONFIGS["TransMorph"]
        cfg.img_size = img_size
        return TM_OASIS.TransMorph(cfg)
    if variant == "TransMorph-Large-OASIS":
        cfg = TM_OASIS.CONFIGS["TransMorph-Large"]
        cfg.img_size = img_size
        return TM_OASIS.TransMorph(cfg)
    if variant == "TransMorph-IXI":
        cfg = TM_IXI.CONFIGS["TransMorph"]
        cfg.img_size = img_size
        return TM_IXI.TransMorph(cfg)
    if variant == "TransMorph-bspl":
        cfg = TM_BSPL.CONFIGS["TransMorphBSpline"]
        cfg.img_size = img_size
        return TM_BSPL.TranMorphBSplineNet(cfg)
    if variant == "TransMorph-diff":
        cfg = TM_DIFF.CONFIGS["TransMorphDiff"]
        cfg.img_size = img_size
        return TM_DIFF.TransMorphDiff(cfg)
    if variant == "TransMorph-Bayes":
        cfg = TM_BAYES.CONFIGS["TransMorphBayes"]
        cfg.img_size = img_size
        return TM_BAYES.TransMorphBayes(cfg)
    raise ValueError(
        f"Unknown variant {variant!r}. Supported variants: {SUPPORTED_VARIANTS}"
    )


def load_transmorph(
    variant: str,
    checkpoint_path: Union[str, Path],
    device: Optional[torch.device] = None,
    img_size: Tuple[int, int, int] = (160, 192, 224),
) -> nn.Module:
    """Build a TransMorph variant and load its official pretrained weights.

    Args:
        variant: One of SUPPORTED_VARIANTS.
        checkpoint_path: Path to `.pth` / `.pth.tar` file (or directory containing one).
        device: Target torch.device (auto-detected if None).
        img_size: Input 3D volume shape `(H, W, D)`.
    """
    device = device or get_device()
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.is_dir():
        candidates = sorted(
            [p for p in ckpt_path.iterdir() if p.suffix in (".tar", ".pth", ".pt")]
        )
        if not candidates:
            raise FileNotFoundError(f"No checkpoint file found in {ckpt_path}")
        ckpt_path = candidates[-1]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = build_transmorph(variant, img_size=img_size)
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw

    # Load cleanly without mutating pretrained weights
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def forward_pair(
    model: nn.Module,
    variant: str,
    moving: torch.Tensor,
    fixed: torch.Tensor,
    mc_samples: int = 25,
) -> Dict[str, torch.Tensor]:
    """Run a single (moving, fixed) pair through any TransMorph variant.

    Args:
        model: Loaded TransMorph model on the same device as inputs.
        variant: Variant name from SUPPORTED_VARIANTS.
        moving: Tensor of shape `(1, 1, H, W, D)`.
        fixed: Tensor of shape `(1, 1, H, W, D)`.
        mc_samples: Number of MC dropout passes (only used for `TransMorph-Bayes`).

    Returns:
        Dict with keys:
          - `warped`: `(1, 1, H, W, D)` registered moving image
          - `flow`: `(1, 3, H, W, D)` dense displacement field in voxel units
          - Optional extra keys for specific variants (e.g., `appearance_uncert`,
            `transform_uncert` for `TransMorph-Bayes`, `deform_field` for `TransMorph-diff`).
    """
    model.eval()

    if variant in ("TransMorph-OASIS", "TransMorph-Large-OASIS", "TransMorph-IXI"):
        x_in = torch.cat((moving, fixed), dim=1)
        warped, flow = model(x_in)
        return {"warped": warped, "flow": flow}

    if variant == "TransMorph-bspl":
        warped, _ctrl_flow, disp = model((moving, fixed))
        return {"warped": warped, "flow": disp}

    if variant == "TransMorph-diff":
        warped, deform_field, disp_field = model((moving, fixed))
        return {"warped": warped, "flow": disp_field, "deform_field": deform_field}

    if variant == "TransMorph-Bayes":
        # Official TransMorph-Bayes keeps MC dropout active inside the encoder
        # (TransMorphBayes uses F.dropout(..., training=True) inside its layers).
        x_in = torch.cat((moving, fixed), dim=1)
        warped_list = []
        flow_list = []
        mse_errs = []
        for _ in range(mc_samples):
            w, fl = model(x_in)
            warped_list.append(w)
            flow_list.append(fl)
            mse_errs.append(torch.mean((w - fixed) ** 2).item())

        warped_stack = torch.cat(warped_list, dim=0)  # (T, 1, H, W, D)
        flow_stack = torch.cat(flow_list, dim=0)      # (T, 3, H, W, D)
        best_idx = int(torch.tensor(mse_errs).argmin().item())
        return {
            "warped": warped_list[best_idx],
            "flow": flow_list[best_idx],
            "warped_mean": warped_stack.mean(dim=0, keepdim=True),
            "flow_mean": flow_stack.mean(dim=0, keepdim=True),
            # Eq. (25) calibrated appearance uncertainty & Eq. (22) transformation uncertainty
            "appearance_uncert": ((warped_stack - fixed) ** 2).mean(dim=0, keepdim=True),
            "transform_uncert": flow_stack.var(dim=0, keepdim=True),
        }

    raise ValueError(f"Unsupported variant: {variant!r}")
