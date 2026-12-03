"""Dataset loaders and diagnostic utilities for OASIS and IXI (.pkl format).

Both datasets are loaded in a unified `(pair_id, moving, fixed, moving_seg, fixed_seg)`
format so the same inference and evaluation pipeline works seamlessly for:
  - Task 2: In-dataset reproduction (OASIS inter-patient, IXI atlas-to-patient)
  - Task 3: Cross-dataset evaluation (OASIS model on IXI, IXI model on OASIS)
  - Task 4: Qualitative visual inspection
  - Bonus:  Comparing TransMorph variants
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from natsort import natsorted
from torch.utils.data import Dataset

from .config import IXI_DIR, IXI_SEG_TABLE, OASIS_DIR


def pkload(path: Path | str):
    """Load a preprocessed TransMorph `.pkl` volume/pair file."""
    with open(path, "rb") as f:
        return pickle.load(f)


def seg_norm_ixi(seg: np.ndarray) -> np.ndarray:
    """Map raw FreeSurfer segmentation IDs to contiguous indices 0..45 (official IXI Seg_norm)."""
    out = np.zeros_like(seg, dtype=np.int16)
    for idx, fs_id in enumerate(IXI_SEG_TABLE):
        out[seg == fs_id] = idx
    return out


def find_oasis_eval_dir(oasis_root: Path = OASIS_DIR, split: str = "Test") -> Path:
    """Locate the OASIS `.pkl` evaluation split directory under `data/oasis/`.

    Note: In the official `OASIS_L2R_2021_task03.zip` archive, the labeled 19-pair
    validation split is stored inside `Test/` (each `.pkl` contains `(x, y, x_seg, y_seg)`).
    This helper searches standard extracted paths automatically.
    """
    candidates = [
        oasis_root / split,
        oasis_root / "OASIS_L2R_2021_task03" / split,
        oasis_root / "OASIS_L2R_2021_task03" / "Test",
        oasis_root / "OASIS_L2R_2021_task03" / "Val",
        oasis_root / "Test",
        oasis_root / "Val",
    ]
    for cand in candidates:
        if cand.is_dir() and list(cand.glob("*.pkl")):
            return cand

    # Fallback recursive search
    for pkl_dir in sorted({p.parent for p in oasis_root.rglob("*.pkl")}):
        if pkl_dir.name.lower() in (split.lower(), "test", "val"):
            return pkl_dir

    raise FileNotFoundError(
        f"Could not find OASIS `{split}` .pkl files under {oasis_root}. "
        f"Download and extract OASIS_L2R_2021_task03.zip into {oasis_root}."
    )


def find_ixi_paths(ixi_root: Path = IXI_DIR, split: str = "Test") -> Tuple[Path, Path]:
    """Locate `atlas.pkl` and the IXI split directory (`Test/` or `Val/`) under `data/ixi/`."""
    atlas_candidates = [
        ixi_root / "atlas.pkl",
        ixi_root / "IXI_data" / "atlas.pkl",
    ]
    atlas_path = next((p for p in atlas_candidates if p.is_file()), None)
    if atlas_path is None:
        matches = list(ixi_root.rglob("atlas.pkl"))
        if matches:
            atlas_path = matches[0]
    if atlas_path is None:
        raise FileNotFoundError(
            f"Could not find IXI `atlas.pkl` under {ixi_root}. "
            f"Download and extract IXI_data.zip into {ixi_root}."
        )

    split_dir = atlas_path.parent / split
    if not (split_dir.is_dir() and list(split_dir.glob("*.pkl"))):
        raise FileNotFoundError(
            f"Could not find IXI `{split}` .pkl files in {split_dir}."
        )
    return atlas_path, split_dir


class OASISValDataset(Dataset):
    """Official OASIS Learn2Reg Task 03 inter-patient validation dataset.

    Each `.pkl` file holds a 4-tuple `(moving_img, fixed_img, moving_seg, fixed_seg)`
    with integer labels in `{0, 1, ..., 35}` and intensities in `[0, 1]`.
    """

    def __init__(self, split_dir: Path | str):
        self.split_dir = Path(split_dir)
        self.paths: List[Path] = [
            Path(p) for p in natsorted(str(p) for p in self.split_dir.glob("*.pkl"))
        ]
        if not self.paths:
            raise FileNotFoundError(f"No .pkl files found in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Dict[str, object]:
        path = self.paths[index]
        raw = pkload(path)
        if len(raw) != 4:
            raise ValueError(
                f"Expected 4-tuple (x, y, x_seg, y_seg) in OASIS eval file {path}, got len={len(raw)}"
            )
        x, y, x_seg, y_seg = raw
        x = np.ascontiguousarray(x[None, ...], dtype=np.float32)
        y = np.ascontiguousarray(y[None, ...], dtype=np.float32)
        x_seg = np.ascontiguousarray(x_seg[None, ...], dtype=np.int16)
        y_seg = np.ascontiguousarray(y_seg[None, ...], dtype=np.int16)

        return {
            "pair_id": path.stem,
            "moving": torch.from_numpy(x),
            "fixed": torch.from_numpy(y),
            "moving_seg": torch.from_numpy(x_seg),
            "fixed_seg": torch.from_numpy(y_seg),
        }


class IXITestDataset(Dataset):
    """Official IXI atlas-to-patient registration dataset (`moving = atlas`, `fixed = patient`).

    Applies official `Seg_norm` mapping raw FreeSurfer IDs to contiguous indices `0..45`.
    """

    def __init__(self, atlas_path: Path | str, split_dir: Path | str):
        self.atlas_path = Path(atlas_path)
        self.split_dir = Path(split_dir)
        self.paths: List[Path] = [
            Path(p) for p in natsorted(str(p) for p in self.split_dir.glob("*.pkl"))
        ]
        if not self.paths:
            raise FileNotFoundError(f"No .pkl files found in {self.split_dir}")

        # Pre-load atlas once into memory
        atlas_img, atlas_seg = pkload(self.atlas_path)
        self.atlas_img = np.ascontiguousarray(atlas_img[None, ...], dtype=np.float32)
        self.atlas_seg = np.ascontiguousarray(seg_norm_ixi(atlas_seg)[None, ...], dtype=np.int16)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Dict[str, object]:
        path = self.paths[index]
        y, y_seg = pkload(path)
        y = np.ascontiguousarray(y[None, ...], dtype=np.float32)
        y_seg = np.ascontiguousarray(seg_norm_ixi(y_seg)[None, ...], dtype=np.int16)

        return {
            "pair_id": path.stem,
            "moving": torch.from_numpy(self.atlas_img.copy()),
            "fixed": torch.from_numpy(y),
            "moving_seg": torch.from_numpy(self.atlas_seg.copy()),
            "fixed_seg": torch.from_numpy(y_seg),
        }


def inspect_dataset(dataset: Dataset, name: str = "Dataset") -> Dict[str, object]:
    """Print and return shape, intensity, and label diagnostics for the first pair.

    Helpful for verifying data integrity in Task 2 and checking domain/orientation/intensity
    compatibility in Task 3.
    """
    sample = dataset[0]
    m = sample["moving"].numpy()[0]
    f = sample["fixed"].numpy()[0]
    ms = sample["moving_seg"].numpy()[0]
    fs = sample["fixed_seg"].numpy()[0]
    info = {
        "name": name,
        "num_pairs": len(dataset),
        "first_pair_id": sample["pair_id"],
        "moving_shape": m.shape,
        "fixed_shape": f.shape,
        "moving_min_max_mean": (float(m.min()), float(m.max()), float(m.mean())),
        "fixed_min_max_mean": (float(f.min()), float(f.max()), float(f.mean())),
        "moving_unique_labels": int(len(np.unique(ms))),
        "fixed_unique_labels": int(len(np.unique(fs))),
        "fixed_label_min_max": (int(fs.min()), int(fs.max())),
    }
    print(f"=== {name} ===")
    for k, v in info.items():
        if k != "name":
            print(f"  {k}: {v}")
    return info
