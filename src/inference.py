"""Unified, dataset- & model-agnostic registration inference and export runner.

Designed so:
  - Task 2 runs in-dataset OASIS and IXI reproduction.
  - Task 3 runs cross-dataset OASIS -> IXI and IXI -> OASIS with the exact same API.
  - Task 4 directly loads saved deformation fields, example registered volumes,
    and per-case metric CSVs from `results/predictions/` and `results/metrics/`.
  - Bonus Task swaps `variant` (`TransMorph-bspl`, `TransMorph-diff`, `TransMorph-Bayes`)
    without changing evaluation logic.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import zoom
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .config import (
    IXI_LABELS,
    IXI_OUTSTRUCT_GROUPS,
    IXI_VOI_LBLS,
    METRICS_DIR,
    OASIS_LABELS,
    PREDICTIONS_DIR,
)
from .metrics import (
    compute_ixi_pair_metrics,
    compute_oasis_pair_metrics,
    summarize_ixi_official,
)
from .models import forward_pair, get_device


def _save_flow_npz(flow_np: np.ndarray, out_path: Path, halfres_fp16: bool = True) -> None:
    """Save a 3D displacement field `(3, H, W, D)` compactly as `.npz`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if halfres_fp16:
        arr = np.array([zoom(flow_np[i], 0.5, order=2) for i in range(3)], dtype=np.float16)
    else:
        arr = flow_np.astype(np.float16)
    np.savez_compressed(out_path, flow=arr)


def _save_example_bundle(
    out_dir: Path,
    tag: str,
    pair_id: str,
    moving: np.ndarray,
    fixed: np.ndarray,
    warped: np.ndarray,
    moving_seg: np.ndarray,
    fixed_seg: np.ndarray,
    warped_seg: np.ndarray,
    flow: np.ndarray,
    extra: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """Save all arrays needed by Task 4 qualitative plots for a representative case."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / f"{tag}_{pair_id}.npz"
    payload = {
        "moving": moving.astype(np.float16),
        "fixed": fixed.astype(np.float16),
        "warped": warped.astype(np.float16),
        "moving_seg": moving_seg.astype(np.int16),
        "fixed_seg": fixed_seg.astype(np.int16),
        "warped_seg": warped_seg.astype(np.int16),
        "flow": flow.astype(np.float16),
    }
    if extra:
        for k, v in extra.items():
            payload[k] = v.astype(np.float16)
    np.savez_compressed(bundle_path, **payload)
    return bundle_path


def run_oasis_evaluation(
    model: torch.nn.Module,
    variant: str,
    dataset: Dataset,
    experiment_name: str,
    device: Optional[torch.device] = None,
    l2r_halfres_roundtrip: bool = True,
    compute_hd95: bool = True,
    save_flows: bool = True,
    save_all_examples: bool = False,
    n_best_worst_examples: int = 3,
    max_cases: Optional[int] = None,
    mc_samples: int = 25,
) -> Dict[str, pd.DataFrame]:
    """Run inference & official Learn2Reg evaluation on OASIS pairs.

    Exports:
      - `results/metrics/<experiment_name>_per_case.csv`
      - `results/metrics/<experiment_name>_per_structure.csv`
      - `results/metrics/<experiment_name>_summary.csv`
      - `results/predictions/<experiment_name>/flows/disp_<pair_id>.npz`
      - `results/predictions/<experiment_name>/examples/{best,median,worst}_<pair_id>.npz`
    """
    device = device or get_device()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pred_dir = PREDICTIONS_DIR / experiment_name
    flows_dir = pred_dir / "flows"
    examples_dir = pred_dir / "examples"

    n_total = len(dataset) if max_cases is None else min(len(dataset), max_cases)
    rows: List[Dict[str, object]] = []
    cached_outputs: Dict[str, Dict[str, np.ndarray]] = {}

    t_start = time.perf_counter()
    for idx in tqdm(range(n_total), desc=f"{experiment_name} (OASIS)"):
        sample = dataset[idx]
        pair_id = str(sample["pair_id"])
        moving = sample["moving"].unsqueeze(0).to(device)
        fixed = sample["fixed"].unsqueeze(0).to(device)
        moving_seg_np = sample["moving_seg"].numpy()[0]
        fixed_seg_np = sample["fixed_seg"].numpy()[0]

        t0 = time.perf_counter()
        out = forward_pair(model, variant, moving, fixed, mc_samples=mc_samples)
        elapsed = time.perf_counter() - t0

        warped_np = out["warped"].detach().cpu().numpy()[0, 0]
        flow_np = out["flow"].detach().cpu().numpy()[0]

        metrics, warped_seg_np = compute_oasis_pair_metrics(
            moving_seg=moving_seg_np,
            fixed_seg=fixed_seg_np,
            flow=flow_np,
            l2r_halfres_roundtrip=l2r_halfres_roundtrip,
            compute_hd95=compute_hd95,
        )
        row = {"pair_id": pair_id, "runtime_sec": round(elapsed, 3), **metrics}
        rows.append(row)

        if save_flows:
            _save_flow_npz(flow_np, flows_dir / f"disp_{pair_id}.npz", halfres_fp16=True)

        extra = {}
        for extra_key in ("appearance_uncert", "transform_uncert"):
            if extra_key in out:
                extra[extra_key] = out[extra_key].detach().cpu().numpy()[0]

        if save_all_examples:
            _save_example_bundle(
                examples_dir, "case", pair_id,
                sample["moving"].numpy()[0], sample["fixed"].numpy()[0], warped_np,
                moving_seg_np, fixed_seg_np, warped_seg_np, flow_np, extra=extra,
            )
        else:
            # OASIS has only 19 pairs, so keeping lightweight references or re-saving top/bottom is cheap
            cached_outputs[pair_id] = {
                "moving": sample["moving"].numpy()[0].astype(np.float16),
                "fixed": sample["fixed"].numpy()[0].astype(np.float16),
                "warped": warped_np.astype(np.float16),
                "moving_seg": moving_seg_np.astype(np.int16),
                "fixed_seg": fixed_seg_np.astype(np.int16),
                "warped_seg": warped_seg_np.astype(np.int16),
                "flow": flow_np.astype(np.float16),
                **{k: v.astype(np.float16) for k, v in extra.items()},
            }

    total_sec = time.perf_counter() - t_start
    per_case_df = pd.DataFrame(rows)

    # Save representative best / median / worst examples for Task 4
    if not save_all_examples and len(per_case_df) > 0:
        ranked = per_case_df.sort_values("dice_mean", ascending=True).reset_index(drop=True)
        k = min(n_best_worst_examples, len(ranked))
        selected = []
        for rank_i in range(k):
            selected.append((f"worst{rank_i + 1}", ranked.iloc[rank_i]["pair_id"]))
        mid = len(ranked) // 2
        selected.append(("median", ranked.iloc[mid]["pair_id"]))
        for rank_i in range(k):
            selected.append((f"best{rank_i + 1}", ranked.iloc[-(rank_i + 1)]["pair_id"]))
        seen_ids = set()
        for tag, pid in selected:
            if pid in seen_ids or pid not in cached_outputs:
                continue
            seen_ids.add(pid)
            bundle = cached_outputs[pid]
            examples_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(examples_dir / f"{tag}_{pid}.npz", **bundle)

    # Per-structure summary table (35 OASIS structures)
    struct_rows = []
    for lbl_id, name in OASIS_LABELS.items():
        d_col = f"dice_{name}"
        h_col = f"hd95_{name}"
        struct_rows.append(
            {
                "label_id": lbl_id,
                "structure": name,
                "dice_mean": float(per_case_df[d_col].mean()) if d_col in per_case_df else np.nan,
                "dice_std": float(per_case_df[d_col].std(ddof=0)) if d_col in per_case_df else np.nan,
                "hd95_mean": float(per_case_df[h_col].mean()) if h_col in per_case_df else np.nan,
                "hd95_std": float(per_case_df[h_col].std(ddof=0)) if h_col in per_case_df else np.nan,
            }
        )
    per_struct_df = pd.DataFrame(struct_rows)

    summary_df = pd.DataFrame(
        [
            {
                "experiment": experiment_name,
                "variant": variant,
                "dataset": "OASIS",
                "n_pairs": len(per_case_df),
                "dice_mean": float(per_case_df["dice_mean"].mean()),
                "dice_std": float(per_case_df["dice_mean"].std(ddof=0)),
                "dice_raw_mean": float(per_case_df["dice_raw_mean"].mean()),
                "hd95_mean": float(per_case_df["hd95_mean"].mean()),
                "hd95_std": float(per_case_df["hd95_mean"].std(ddof=0)),
                "sdlogj_mean": float(per_case_df["sdlogj"].mean()),
                "sdlogj_std": float(per_case_df["sdlogj"].std(ddof=0)),
                "nonpos_jac_pct_mean": float(per_case_df["nonpos_jac_pct"].mean()),
                "nonpos_jac_pct_std": float(per_case_df["nonpos_jac_pct"].std(ddof=0)),
                "total_runtime_sec": round(total_sec, 2),
                "avg_runtime_sec": round(float(per_case_df["runtime_sec"].mean()), 3),
            }
        ]
    )

    per_case_df.to_csv(METRICS_DIR / f"{experiment_name}_per_case.csv", index=False)
    per_struct_df.to_csv(METRICS_DIR / f"{experiment_name}_per_structure.csv", index=False)
    summary_df.to_csv(METRICS_DIR / f"{experiment_name}_summary.csv", index=False)

    return {"per_case": per_case_df, "per_structure": per_struct_df, "summary": summary_df}


def run_ixi_evaluation(
    model: torch.nn.Module,
    variant: str,
    dataset: Dataset,
    experiment_name: str,
    device: Optional[torch.device] = None,
    warp_mode: str = "trilinear",
    align_corners: bool = True,
    save_flows: bool = True,
    save_flow_halfres_fp16: bool = True,
    n_best_worst_examples: int = 3,
    max_cases: Optional[int] = None,
    mc_samples: int = 25,
) -> Dict[str, pd.DataFrame]:
    """Run inference & official TransMorph evaluation on IXI atlas-to-patient pairs.

    Exports:
      - `results/metrics/<experiment_name>_per_case.csv`
      - `results/metrics/<experiment_name>_per_structure.csv`
      - `results/metrics/<experiment_name>_per_group17.csv`
      - `results/metrics/<experiment_name>_summary.csv`
      - `results/predictions/<experiment_name>/flows/disp_<pair_id>.npz`
      - `results/predictions/<experiment_name>/examples/{best,median,worst}_<pair_id>.npz`
    """
    device = device or get_device()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pred_dir = PREDICTIONS_DIR / experiment_name
    flows_dir = pred_dir / "flows"
    examples_dir = pred_dir / "examples"

    n_total = len(dataset) if max_cases is None else min(len(dataset), max_cases)
    rows: List[Dict[str, object]] = []
    pair_indices: Dict[str, int] = {}

    t_start = time.perf_counter()
    for idx in tqdm(range(n_total), desc=f"{experiment_name} (IXI)"):
        sample = dataset[idx]
        pair_id = str(sample["pair_id"])
        pair_indices[pair_id] = idx

        moving = sample["moving"].unsqueeze(0).to(device)
        fixed = sample["fixed"].unsqueeze(0).to(device)
        moving_seg = sample["moving_seg"].unsqueeze(0).to(device)
        fixed_seg = sample["fixed_seg"].unsqueeze(0).to(device)

        t0 = time.perf_counter()
        out = forward_pair(model, variant, moving, fixed, mc_samples=mc_samples)
        elapsed = time.perf_counter() - t0

        flow_t = out["flow"]
        metrics, _warped_seg_np = compute_ixi_pair_metrics(
            moving_seg_t=moving_seg,
            fixed_seg_t=fixed_seg,
            flow_t=flow_t,
            warp_mode=warp_mode,
            align_corners=align_corners,
        )
        rows.append({"pair_id": pair_id, "runtime_sec": round(elapsed, 3), **metrics})

        if save_flows:
            flow_np = flow_t.detach().cpu().numpy()[0]
            _save_flow_npz(
                flow_np,
                flows_dir / f"disp_{pair_id}.npz",
                halfres_fp16=save_flow_halfres_fp16,
            )

    total_sec = time.perf_counter() - t_start
    per_case_df = pd.DataFrame(rows)

    # Re-run only the selected best/median/worst cases to save full example bundles for Task 4
    # (avoids holding all 115 3D volumes in RAM!)
    if len(per_case_df) > 0:
        ranked = per_case_df.sort_values("dice_mean_17groups", ascending=True).reset_index(drop=True)
        k = min(n_best_worst_examples, len(ranked))
        selected = [(f"worst{i + 1}", ranked.iloc[i]["pair_id"]) for i in range(k)]
        selected.append(("median", ranked.iloc[len(ranked) // 2]["pair_id"]))
        selected.extend([(f"best{i + 1}", ranked.iloc[-(i + 1)]["pair_id"]) for i in range(k)])

        seen = set()
        for tag, pid in selected:
            if pid in seen:
                continue
            seen.add(pid)
            sample = dataset[pair_indices[pid]]
            moving = sample["moving"].unsqueeze(0).to(device)
            fixed = sample["fixed"].unsqueeze(0).to(device)
            moving_seg = sample["moving_seg"].unsqueeze(0).to(device)
            fixed_seg = sample["fixed_seg"].unsqueeze(0).to(device)
            out = forward_pair(model, variant, moving, fixed, mc_samples=mc_samples)
            _, warped_seg_np = compute_ixi_pair_metrics(
                moving_seg, fixed_seg, out["flow"], warp_mode=warp_mode, align_corners=align_corners
            )
            extra = {
                ek: out[ek].detach().cpu().numpy()[0]
                for ek in ("appearance_uncert", "transform_uncert")
                if ek in out
            }
            _save_example_bundle(
                examples_dir, tag, pid,
                sample["moving"].numpy()[0], sample["fixed"].numpy()[0],
                out["warped"].detach().cpu().numpy()[0, 0],
                sample["moving_seg"].numpy()[0], sample["fixed_seg"].numpy()[0],
                warped_seg_np, out["flow"].detach().cpu().numpy()[0], extra=extra,
            )

    # Per-structure table (30 VOI substructures)
    struct_rows = []
    for c in IXI_VOI_LBLS:
        name = IXI_LABELS[c]
        col = f"dice_{name}"
        struct_rows.append(
            {
                "seg_norm_id": c,
                "structure": name,
                "dice_mean": float(per_case_df[col].mean()),
                "dice_std": float(per_case_df[col].std(ddof=0)),
            }
        )
    per_struct_df = pd.DataFrame(struct_rows)

    # Per-group table (17 bilateral/midline groups from official IXI/analysis.py)
    group_rows = []
    for gname, c_ids in IXI_OUTSTRUCT_GROUPS:
        col = f"group_{gname}"
        group_rows.append(
            {
                "group": gname,
                "seg_norm_ids": str(c_ids),
                "dice_mean": float(per_case_df[col].mean()),
                "dice_std": float(per_case_df[col].std(ddof=0)),
            }
        )
    per_group_df = pd.DataFrame(group_rows)

    agg = summarize_ixi_official(per_case_df)
    summary_df = pd.DataFrame(
        [
            {
                "experiment": experiment_name,
                "variant": variant,
                "dataset": "IXI",
                "n_cases": len(per_case_df),
                "warp_mode": warp_mode,
                **agg,
                "total_runtime_sec": round(total_sec, 2),
                "avg_runtime_sec": round(float(per_case_df["runtime_sec"].mean()), 3),
            }
        ]
    )

    per_case_df.to_csv(METRICS_DIR / f"{experiment_name}_per_case.csv", index=False)
    per_struct_df.to_csv(METRICS_DIR / f"{experiment_name}_per_structure.csv", index=False)
    per_group_df.to_csv(METRICS_DIR / f"{experiment_name}_per_group17.csv", index=False)
    summary_df.to_csv(METRICS_DIR / f"{experiment_name}_summary.csv", index=False)

    return {
        "per_case": per_case_df,
        "per_structure": per_struct_df,
        "per_group17": per_group_df,
        "summary": summary_df,
    }
