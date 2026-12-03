"""Official dataset-specific and shared registration quality metrics.

Implements:
1. OASIS official Learn2Reg Task 03 metrics (`OASIS/evaluation.py`):
   - Mean & per-structure Dice over 35 anatomical structures (using `surface_distance`)
   - 95th-percentile Hausdorff distance (HD95, in voxels = mm at 1 mm isotropic spacing)
   - SDlogJ: std of log((J + 3).clip(1e-9, 1e9)) using central differences on [2:-2, 2:-2, 2:-2]
2. IXI official TransMorph metrics (`IXI/TransMorph/infer_TransMorph.py` + `IXI/analysis.py`):
   - Per-structure Dice over 46 classes (trilinear one-hot warping + argmax)
   - 30 evaluated VOI structures & 17 bilateral/midline groups (`outstruct`)
   - Percentage of voxels with non-positive Jacobian determinant (`%|J| <= 0`, VoxelMorph `np.gradient`)
3. Shared cross-dataset metrics (consistent implementation for Task 2 comparison & Task 3):
   - Dice, `%|J| <= 0`, and `SDlogJ`
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.ndimage
from scipy.ndimage import map_coordinates, zoom
import torch
import torch.nn.functional as F

from .config import IXI_LABELS, IXI_OUTSTRUCT_GROUPS, IXI_VOI_LBLS, OASIS_LABELS
from .surface_distance import (
    compute_dice_coefficient,
    compute_robust_hausdorff,
    compute_surface_distances,
)


# ---------------------------------------------------------------------------
# Spatial warping helpers (device-agnostic)
# ---------------------------------------------------------------------------

def _build_sampling_grid(
    flow: torch.Tensor,
) -> torch.Tensor:
    """Convert displacement field `(B, 3, H, W, D)` into normalized `grid_sample` coords."""
    shape = flow.shape[2:]
    vectors = [torch.arange(0, s, device=flow.device, dtype=flow.dtype) for s in shape]
    grids = torch.meshgrid(vectors, indexing="ij")
    grid = torch.stack(grids).unsqueeze(0)  # (1, 3, H, W, D)

    new_locs = grid + flow
    for i in range(len(shape)):
        new_locs[:, i, ...] = 2.0 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

    return new_locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]


def warp_tensor(
    src: torch.Tensor,
    flow: torch.Tensor,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    """Warp a 5D tensor `(B, C, H, W, D)` using a displacement field `(B, 3, H, W, D)`."""
    new_locs = _build_sampling_grid(flow)
    return F.grid_sample(src, new_locs, align_corners=align_corners, mode=mode)


def warp_label_onehot_trilinear(
    label: torch.Tensor,
    flow: torch.Tensor,
    num_classes: int,
    align_corners: bool = True,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Official IXI label warping: one-hot encode -> trilinear warp -> argmax.

    Computes the sampling grid once and streams classes in small chunks to produce
    results bit-for-bit identical to full 46-channel one-hot warping while using
    <150 MB RAM instead of ~4 GB.
    """
    new_locs = _build_sampling_grid(flow.float())
    best_val = torch.full(
        label.shape, -1.0, device=flow.device, dtype=torch.float32
    )
    best_idx = torch.zeros(label.shape, device=flow.device, dtype=torch.long)

    present_classes = torch.unique(label).tolist()
    for start in range(0, len(present_classes), chunk_size):
        chunk_cls = present_classes[start : start + chunk_size]
        chunk_oh = torch.cat(
            [(label == c).float() for c in chunk_cls], dim=1
        )
        warped_chunk = F.grid_sample(
            chunk_oh, new_locs, align_corners=align_corners, mode="bilinear"
        )
        chunk_max_val, chunk_argmax = warped_chunk.max(dim=1, keepdim=True)
        # Map local chunk argmax indices back to global class IDs
        cls_tensor = torch.tensor(chunk_cls, device=flow.device, dtype=torch.long)
        chunk_global_idx = cls_tensor[chunk_argmax]
        # Tie-breaking: strictly greater preserves lowest class index (matching torch.argmax)
        better = chunk_max_val > best_val
        best_val = torch.where(better, chunk_max_val, best_val)
        best_idx = torch.where(better, chunk_global_idx, best_idx)

    return best_idx


def warp_label_map_coordinates(moving_seg_np: np.ndarray, disp_np: np.ndarray) -> np.ndarray:
    """Official OASIS Learn2Reg `evaluation.py` nearest-neighbor label warping via SciPy."""
    d, h, w = moving_seg_np.shape
    identity = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    return map_coordinates(moving_seg_np, identity + disp_np, order=0)


# ---------------------------------------------------------------------------
# Jacobian determinant metrics
# ---------------------------------------------------------------------------

def jacobian_determinant_vxm(disp: np.ndarray) -> np.ndarray:
    """Official VoxelMorph / IXI Jacobian determinant using `np.gradient`.

    Args:
        disp: Displacement field of shape `(3, H, W, D)`.
    Returns:
        3D Jacobian determinant array of shape `(H, W, D)`.
    """
    disp_hwc = disp.transpose(1, 2, 3, 0)
    volshape = disp_hwc.shape[:-1]
    grid_lst = np.meshgrid(*[np.arange(s) for s in volshape], indexing="ij")
    grid = np.stack(grid_lst, axis=len(volshape))

    J = np.gradient(disp_hwc + grid)
    dx, dy, dz = J[0], J[1], J[2]

    jdet0 = dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
    jdet1 = dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
    jdet2 = dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])
    return jdet0 - jdet1 + jdet2


def nonpos_jacobian_pct(disp: np.ndarray) -> float:
    """Percentage (%) of voxels with non-positive Jacobian determinant `|J_phi| <= 0`."""
    jac_det = jacobian_determinant_vxm(disp)
    return float(np.sum(jac_det <= 0) / jac_det.size * 100.0)


def jacobian_determinant_l2r(disp: np.ndarray) -> np.ndarray:
    """Official Learn2Reg `OASIS/evaluation.py` central-difference Jacobian determinant.

    Args:
        disp: Displacement field of shape `(3, H, W, D)`.
    Returns:
        Interior Jacobian determinant array of shape `(H-4, W-4, D-4)`.
    """
    disp5 = disp[np.newaxis, :, :, :, :]
    gradx = np.array([-0.5, 0.0, 0.5]).reshape(1, 3, 1, 1)
    grady = np.array([-0.5, 0.0, 0.5]).reshape(1, 1, 3, 1)
    gradz = np.array([-0.5, 0.0, 0.5]).reshape(1, 1, 1, 3)

    gradx_disp = np.stack(
        [scipy.ndimage.correlate(disp5[:, c], gradx, mode="constant", cval=0.0) for c in range(3)],
        axis=1,
    )
    grady_disp = np.stack(
        [scipy.ndimage.correlate(disp5[:, c], grady, mode="constant", cval=0.0) for c in range(3)],
        axis=1,
    )
    gradz_disp = np.stack(
        [scipy.ndimage.correlate(disp5[:, c], gradz, mode="constant", cval=0.0) for c in range(3)],
        axis=1,
    )
    grad_disp = np.concatenate([gradx_disp, grady_disp, gradz_disp], axis=0)
    jacobian = grad_disp + np.eye(3, 3).reshape(3, 3, 1, 1, 1)
    jacobian = jacobian[:, :, 2:-2, 2:-2, 2:-2]

    jacdet = (
        jacobian[0, 0] * (jacobian[1, 1] * jacobian[2, 2] - jacobian[1, 2] * jacobian[2, 1])
        - jacobian[1, 0] * (jacobian[0, 1] * jacobian[2, 2] - jacobian[0, 2] * jacobian[2, 1])
        + jacobian[2, 0] * (jacobian[0, 1] * jacobian[1, 2] - jacobian[0, 2] * jacobian[1, 1])
    )
    return jacdet


def compute_sdlogj_l2r(disp: np.ndarray) -> float:
    """Official Learn2Reg Task 03 SDlogJ (`OASIS/evaluation.py` lines 189-190)."""
    jac_det = (jacobian_determinant_l2r(disp) + 3.0).clip(1e-9, 1e9)
    return float(np.log(jac_det).std())


# ---------------------------------------------------------------------------
# Dice & HD95 helpers
# ---------------------------------------------------------------------------

def dice_binary(pred: np.ndarray, true: np.ndarray, eps: float = 1e-5) -> float:
    """Standard Dice overlap between two binary masks (matches TransMorph `utils.py`)."""
    inter = float(np.sum(pred & true))
    union = float(np.sum(pred) + np.sum(true))
    return (2.0 * inter) / (union + eps)


def compute_oasis_pair_metrics(
    moving_seg: np.ndarray,
    fixed_seg: np.ndarray,
    flow: np.ndarray,
    l2r_halfres_roundtrip: bool = True,
    compute_hd95: bool = True,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute exact official OASIS Learn2Reg Task 03 metrics + shared metrics.

    Args:
        moving_seg: `(H, W, D)` integer array (labels 0..35).
        fixed_seg: `(H, W, D)` integer array (labels 0..35).
        flow: `(3, H, W, D)` float32 displacement field.
        l2r_halfres_roundtrip: If True, replicates the official `submit_TransMorph.py` ->
            `evaluation.py` 0.5x float16 compression & 2x spline upsampling roundtrip.
        compute_hd95: Whether to compute HD95 via `surface_distance` (slower, ~2s/pair).

    Returns:
        `(metrics_dict, warped_seg_np)`
    """
    if l2r_halfres_roundtrip:
        flow_half = np.array([zoom(flow[i], 0.5, order=2) for i in range(3)], dtype=np.float16)
        disp_eval = np.array([zoom(flow_half[i].astype(np.float32), 2.0, order=2) for i in range(3)])
    else:
        disp_eval = flow.astype(np.float32)

    warped_seg = warp_label_map_coordinates(moving_seg, disp_eval)

    # Shared & official deformation regularity
    sdlogj = compute_sdlogj_l2r(disp_eval)
    nonpos_pct = nonpos_jacobian_pct(disp_eval)

    # Per-structure Dice & HD95 (official evaluation.py skips labels absent in fixed or moving)
    dices: List[float] = []
    raw_dices: List[float] = []
    hd95s: List[float] = []
    struct_metrics: Dict[str, float] = {}

    for lbl_id in range(1, 36):
        name = OASIS_LABELS[lbl_id]
        f_mask = fixed_seg == lbl_id
        m_mask = moving_seg == lbl_id
        w_mask = warped_seg == lbl_id

        if f_mask.sum() == 0 or m_mask.sum() == 0:
            struct_metrics[f"dice_{name}"] = np.nan
            continue

        d_val = float(compute_dice_coefficient(f_mask, w_mask))
        d_raw = float(compute_dice_coefficient(f_mask, m_mask))
        dices.append(d_val)
        raw_dices.append(d_raw)
        struct_metrics[f"dice_{name}"] = d_val

        if compute_hd95:
            if w_mask.sum() == 0:
                hd_val = np.nan
            else:
                sd = compute_surface_distances(f_mask, w_mask, spacing_mm=np.ones(3))
                hd_val = float(compute_robust_hausdorff(sd, 95.0))
                hd95s.append(hd_val)
            struct_metrics[f"hd95_{name}"] = hd_val

    metrics: Dict[str, float] = {
        "dice_mean": float(np.mean(dices)) if dices else np.nan,
        "dice_raw_mean": float(np.mean(raw_dices)) if raw_dices else np.nan,
        "hd95_mean": float(np.mean(hd95s)) if hd95s else np.nan,
        "sdlogj": sdlogj,
        "nonpos_jac_pct": nonpos_pct,
        "n_structures_eval": float(len(dices)),
    }
    metrics.update(struct_metrics)
    return metrics, warped_seg


def compute_ixi_pair_metrics(
    moving_seg_t: torch.Tensor,
    fixed_seg_t: torch.Tensor,
    flow_t: torch.Tensor,
    warp_mode: str = "trilinear",
    align_corners: bool = True,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute exact official IXI metrics (`infer_TransMorph.py` + `analysis.py`) + shared metrics.

    Args:
        moving_seg_t: `(1, 1, H, W, D)` int tensor (Seg_norm indices 0..45).
        fixed_seg_t: `(1, 1, H, W, D)` int tensor (Seg_norm indices 0..45).
        flow_t: `(1, 3, H, W, D)` float tensor.
        warp_mode: `"trilinear"` (official post-09/2022 default) or `"nearest"`.
        align_corners: Grid sampling alignment (`True` matches official IXI `utils.py`).

    Returns:
        `(metrics_dict, warped_seg_np)`
    """
    if warp_mode == "trilinear":
        warped_seg_t = warp_label_onehot_trilinear(
            moving_seg_t, flow_t, num_classes=46, align_corners=align_corners
        )
    elif warp_mode == "nearest":
        warped_seg_t = warp_tensor(
            moving_seg_t.float(), flow_t.float(), mode="nearest", align_corners=align_corners
        ).long()
    else:
        raise ValueError(f"Unsupported warp_mode: {warp_mode!r}")

    warped_np = warped_seg_t.detach().cpu().numpy()[0, 0]
    fixed_np = fixed_seg_t.detach().cpu().numpy()[0, 0]
    moving_np = moving_seg_t.detach().cpu().numpy()[0, 0]
    flow_np = flow_t.detach().cpu().numpy()[0]

    # Deformation regularity (official IXI %|J|<=0 + shared SDlogJ)
    nonpos_pct = nonpos_jacobian_pct(flow_np)
    sdlogj = compute_sdlogj_l2r(flow_np)

    # Per-class Dice across all 46 classes (matches official `dice_val_substruct`)
    class_dices: Dict[int, float] = {}
    class_raw_dices: Dict[int, float] = {}
    for c in range(46):
        class_dices[c] = dice_binary(warped_np == c, fixed_np == c)
        class_raw_dices[c] = dice_binary(moving_np == c, fixed_np == c)

    # 30 VOI substructures mean (exact `utils.dice_val_VOI`)
    voi_30_mean = float(np.mean([class_dices[c] for c in IXI_VOI_LBLS]))
    voi_30_raw_mean = float(np.mean([class_raw_dices[c] for c in IXI_VOI_LBLS]))

    # 17 bilateral/midline groups (exact `IXI/analysis.py` `outstruct`)
    group_metrics: Dict[str, float] = {}
    group_vals: List[float] = []
    group_raw_vals: List[float] = []
    for gname, c_ids in IXI_OUTSTRUCT_GROUPS:
        g_val = float(np.mean([class_dices[c] for c in c_ids]))
        g_raw = float(np.mean([class_raw_dices[c] for c in c_ids]))
        group_metrics[f"group_{gname}"] = g_val
        group_vals.append(g_val)
        group_raw_vals.append(g_raw)

    metrics: Dict[str, float] = {
        "dice_mean_17groups": float(np.mean(group_vals)),
        "dice_raw_17groups": float(np.mean(group_raw_vals)),
        "dice_mean_30voi": voi_30_mean,
        "dice_raw_30voi": voi_30_raw_mean,
        "nonpos_jac_pct": nonpos_pct,
        "sdlogj": sdlogj,
    }
    metrics.update(group_metrics)
    for c in IXI_VOI_LBLS:
        metrics[f"dice_{IXI_LABELS[c]}"] = class_dices[c]

    return metrics, warped_np


def summarize_ixi_official(per_case_df: pd.DataFrame) -> Dict[str, float]:
    """Replicate exact `IXI/analysis.py` aggregation (17 x N matrix mean & std)
    alongside standard across-case mean & std."""
    group_cols = [f"group_{gname}" for gname, _ in IXI_OUTSTRUCT_GROUPS]
    mat = per_case_df[group_cols].to_numpy()  # (N, 17)
    return {
        # Exact `analysis.py` lines 55-56 (std over all 17 x N entries, matching paper Table 3)
        "dice_official_17xN_mean": float(mat.mean()),
        "dice_official_17xN_std": float(mat.std()),
        # Per-case mean & std across the N test scans
        "dice_per_case_17groups_mean": float(per_case_df["dice_mean_17groups"].mean()),
        "dice_per_case_17groups_std": float(per_case_df["dice_mean_17groups"].std(ddof=0)),
        "dice_per_case_30voi_mean": float(per_case_df["dice_mean_30voi"].mean()),
        "dice_per_case_30voi_std": float(per_case_df["dice_mean_30voi"].std(ddof=0)),
        "dice_raw_17groups_mean": float(per_case_df["dice_raw_17groups"].mean()),
        "nonpos_jac_pct_mean": float(per_case_df["nonpos_jac_pct"].mean()),
        "nonpos_jac_pct_std": float(per_case_df["nonpos_jac_pct"].std(ddof=0)),
        "sdlogj_mean": float(per_case_df["sdlogj"].mean()),
        "sdlogj_std": float(per_case_df["sdlogj"].std(ddof=0)),
    }
