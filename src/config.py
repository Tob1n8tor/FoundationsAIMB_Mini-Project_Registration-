"""Central configuration, dataset metadata, label definitions, and published benchmarks.

Shared across Task 2 (in-dataset reproduction), Task 3 (cross-dataset generalization),
Task 4 (qualitative inspection & reproducibility), and the Bonus Task (TransMorph variants).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Repository paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OASIS_DIR = DATA_DIR / "oasis"
IXI_DIR = DATA_DIR / "ixi"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
RESULTS_DIR = REPO_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
LABEL_INFO_PATH = REPO_ROOT / "src" / "label_info.txt"

IMG_SIZE: Tuple[int, int, int] = (160, 192, 224)

# ---------------------------------------------------------------------------
# Official Google Drive download links (from official TransMorph repo)
# ---------------------------------------------------------------------------
DOWNLOAD_LINKS: Dict[str, Dict[str, str]] = {
    # Datasets
    "oasis_data": {
        "gdrive_id": "1BdEaylMDpeXtyuX5QH8l_Ut4OgenKss4",
        "url": "https://drive.google.com/uc?export=download&id=1BdEaylMDpeXtyuX5QH8l_Ut4OgenKss4",
        "dest": str(OASIS_DIR / "OASIS_L2R_2021_task03.zip"),
        "size": "1.3 GB",
        "description": "Preprocessed OASIS Learn2Reg 2021 Task 03 dataset (.pkl format)",
    },
    "ixi_data": {
        "gdrive_id": "1-VQewCVNj5eTtc3eQGhTM2yXBQmgm8Ol",
        "url": "https://drive.google.com/uc?export=download&id=1-VQewCVNj5eTtc3eQGhTM2yXBQmgm8Ol",
        "dest": str(IXI_DIR / "IXI_data.zip"),
        "size": "1.44 GB",
        "description": "Preprocessed IXI dataset + atlas.pkl (.pkl format)",
    },
    # Pretrained model weights — Task 2 (standard TransMorph on OASIS & IXI)
    "ckpt_oasis_transmorph": {
        "gdrive_id": "1FRDmfDreHBsvuYdCeUwauU80CWGsiUb7",
        "url": "https://drive.google.com/uc?export=download&id=1FRDmfDreHBsvuYdCeUwauU80CWGsiUb7",
        "dest": str(CHECKPOINTS_DIR / "oasis_transmorph.pth.tar"),
        "size": "0.8 GB",
        "description": "TransMorph pretrained on OASIS (ncc=1, dsc=1, diffusion=1)",
    },
    "ckpt_ixi_transmorph": {
        "gdrive_id": "1YjrUMjzhbZJ4UpjN5GP1y6kW_fSK6OV_",
        "url": "https://drive.google.com/uc?export=download&id=1YjrUMjzhbZJ4UpjN5GP1y6kW_fSK6OV_",
        "dest": str(CHECKPOINTS_DIR / "ixi_transmorph.pth.tar"),
        "size": "0.8 GB",
        "description": "TransMorph pretrained on IXI (ncc=1, diffusion=1)",
    },
    # Optional / Bonus Task pretrained weights
    "ckpt_oasis_transmorph_large": {
        "gdrive_id": "10CnukM9Li5Bh8X5rP_OvfkDio8Mgxj77",
        "url": "https://drive.google.com/uc?export=download&id=10CnukM9Li5Bh8X5rP_OvfkDio8Mgxj77",
        "dest": str(CHECKPOINTS_DIR / "oasis_transmorph_large.pth.tar"),
        "size": "1.69 GB",
        "description": "TransMorph-Large pretrained on OASIS (optional)",
    },
    "ckpt_ixi_transmorph_bspl": {
        "gdrive_id": "1-EHVCM7ayuQk-2katQDgGoDdRZE0YLD2",
        "url": "https://drive.google.com/uc?export=download&id=1-EHVCM7ayuQk-2katQDgGoDdRZE0YLD2",
        "dest": str(CHECKPOINTS_DIR / "ixi_transmorph_bspl.pth.tar"),
        "size": "0.7 GB",
        "description": "TransMorph-bspl pretrained on IXI (Bonus Task option)",
    },
    "ckpt_ixi_transmorph_diff": {
        "gdrive_id": "1K_6-CS_x7tkgYQWXGMhGIhksk83pCBu4",
        "url": "https://drive.google.com/uc?export=download&id=1K_6-CS_x7tkgYQWXGMhGIhksk83pCBu4",
        "dest": str(CHECKPOINTS_DIR / "ixi_transmorph_diff.pth.tar"),
        "size": "0.5 GB",
        "description": "TransMorph-diff pretrained on IXI (Bonus Task option)",
    },
    "ckpt_ixi_transmorph_bayes": {
        "gdrive_id": "1PIOR7cq9e4-0aWdONkD-MC54eiBIYnRV",
        "url": "https://drive.google.com/uc?export=download&id=1PIOR7cq9e4-0aWdONkD-MC54eiBIYnRV",
        "dest": str(CHECKPOINTS_DIR / "ixi_transmorph_bayes.pth.tar"),
        "size": "0.9 GB",
        "description": "TransMorph-Bayes pretrained on IXI (Bonus Task option)",
    },
}

# ---------------------------------------------------------------------------
# Published reference metrics (Chen et al., Medical Image Analysis 2022 + Repo)
# ---------------------------------------------------------------------------
PUBLISHED_BENCHMARKS = {
    "oasis_val": {
        "TransMorph": {
            "paper_dice_mean": 0.858,
            "paper_dice_std": 0.014,
            "paper_hd95_mean": 1.494,
            "paper_hd95_std": 0.288,
            "paper_sdlogj_mean": 0.118,
            "paper_sdlogj_std": 0.019,
            "repo_dice_mean": 0.8575,
            "repo_dice_std": 0.0145,
            "repo_hd95_mean": 1.4594,
            "repo_sdlogj_mean": 0.1253,
        },
        "TransMorph-Large": {
            "paper_dice_mean": 0.862,
            "paper_dice_std": 0.014,
            "paper_hd95_mean": 1.431,
            "paper_hd95_std": 0.282,
            "paper_sdlogj_mean": 0.128,
            "paper_sdlogj_std": 0.021,
            "repo_dice_mean": 0.8623,
            "repo_dice_std": 0.0144,
            "repo_hd95_mean": 1.4315,
            "repo_sdlogj_mean": 0.1276,
        },
    },
    "ixi_test": {
        "Affine": {
            "paper_dice_mean": 0.386,
            "paper_dice_std": 0.195,
        },
        "TransMorph": {
            "paper_dice_mean": 0.754,
            "paper_dice_std": 0.124,
            "repo_dice_mean": 0.753,
            "repo_dice_std": 0.123,
            "paper_nonpos_jac_pct_mean": 1.579,
            "paper_nonpos_jac_pct_std": 0.328,
        },
        "TransMorph-bspl": {
            "paper_dice_mean": 0.761,
            "paper_dice_std": 0.122,
            "paper_nonpos_jac_pct_mean": 0.0001,
        },
        "TransMorph-Bayes": {
            "paper_dice_mean": 0.753,
            "paper_dice_std": 0.123,
            "repo_dice_mean": 0.754,
            "repo_dice_std": 0.124,
            "paper_nonpos_jac_pct_mean": 1.560,
            "paper_nonpos_jac_pct_std": 0.333,
        },
        "TransMorph-diff": {
            "paper_dice_mean": 0.594,
            "paper_dice_std": 0.163,
            "paper_nonpos_jac_pct_mean": 0.0001,
        },
    },
}

# ---------------------------------------------------------------------------
# OASIS (Learn2Reg 2021 Task 03) — 35 anatomical structures (IDs 1..35)
# ---------------------------------------------------------------------------
OASIS_LABELS: Dict[int, str] = {
    1: "Left-Cerebral-White-Matter",
    2: "Left-Cerebral-Cortex",
    3: "Left-Lateral-Ventricle",
    4: "Left-Inf-Lat-Vent",
    5: "Left-Cerebellum-White-Matter",
    6: "Left-Cerebellum-Cortex",
    7: "Left-Thalamus-Proper",
    8: "Left-Caudate",
    9: "Left-Putamen",
    10: "Left-Pallidum",
    11: "3rd-Ventricle",
    12: "4th-Ventricle",
    13: "Brain-Stem",
    14: "Left-Hippocampus",
    15: "Left-Amygdala",
    16: "Left-Accumbens-area",
    17: "Left-VentralDC",
    18: "Left-vessel",
    19: "Left-choroid-plexus",
    20: "Right-Cerebral-White-Matter",
    21: "Right-Cerebral-Cortex",
    22: "Right-Lateral-Ventricle",
    23: "Right-Inf-Lat-Vent",
    24: "Right-Cerebellum-White-Matter",
    25: "Right-Cerebellum-Cortex",
    26: "Right-Thalamus-Proper",
    27: "Right-Caudate",
    28: "Right-Putamen",
    29: "Right-Pallidum",
    30: "Right-Hippocampus",
    31: "Right-Amygdala",
    32: "Right-Accumbens-area",
    33: "Right-VentralDC",
    34: "Right-vessel",
    35: "Right-choroid-plexus",
}

# ---------------------------------------------------------------------------
# IXI (FreeSurfer) — 46 mapped classes via Seg_norm(), 30 VOI evaluated labels
# ---------------------------------------------------------------------------
IXI_SEG_TABLE: List[int] = [
    0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26,
    28, 30, 31, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 62,
    63, 72, 77, 80, 85, 251, 252, 253, 254, 255,
]

IXI_LABELS: Dict[int, str] = {
    0: "Unknown",
    1: "Left-Cerebral-White-Matter",
    2: "Left-Cerebral-Cortex",
    3: "Left-Lateral-Ventricle",
    4: "Left-Inf-Lat-Vent",
    5: "Left-Cerebellum-White-Matter",
    6: "Left-Cerebellum-Cortex",
    7: "Left-Thalamus-Proper*",
    8: "Left-Caudate",
    9: "Left-Putamen",
    10: "Left-Pallidum",
    11: "3rd-Ventricle",
    12: "4th-Ventricle",
    13: "Brain-Stem",
    14: "Left-Hippocampus",
    15: "Left-Amygdala",
    16: "CSF",
    17: "Left-Accumbens-area",
    18: "Left-VentralDC",
    19: "Left-vessel",
    20: "Left-choroid-plexus",
    21: "Right-Cerebral-White-Matter",
    22: "Right-Cerebral-Cortex",
    23: "Right-Lateral-Ventricle",
    24: "Right-Inf-Lat-Vent",
    25: "Right-Cerebellum-White-Matter",
    26: "Right-Cerebellum-Cortex",
    27: "Right-Thalamus-Proper*",
    28: "Right-Caudate",
    29: "Right-Putamen",
    30: "Right-Pallidum",
    31: "Right-Hippocampus",
    32: "Right-Amygdala",
    33: "Right-Accumbens-area",
    34: "Right-VentralDC",
    35: "Right-vessel",
    36: "Right-choroid-plexus",
    37: "5th-Ventricle",
    38: "WM-hypointensities",
    39: "non-WM-hypointensities",
    40: "Optic-Chiasm",
    41: "CC_Posterior",
    42: "CC_Mid_Posterior",
    43: "CC_Central",
    44: "CC_Mid_Anterior",
    45: "CC_Anterior",
}

# Exact 30 evaluated anatomical label indices (after Seg_norm) from IXI/TransMorph/utils.py
IXI_VOI_LBLS: List[int] = [
    1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    18, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36,
]

# Exact 17 grouped structures used in IXI/analysis.py (bilateral L/R averaged)
IXI_OUTSTRUCT_GROUPS: List[Tuple[str, List[int]]] = [
    ("Brain-Stem", [13]),
    ("Thalamus", [7, 27]),
    ("Cerebellum-Cortex", [6, 26]),
    ("Cerebral-White-Matter", [1, 21]),
    ("Cerebellum-White-Matter", [5, 25]),
    ("Putamen", [9, 29]),
    ("VentralDC", [18, 34]),
    ("Pallidum", [10, 30]),
    ("Caudate", [8, 28]),
    ("Lateral-Ventricle", [3, 23]),
    ("Hippocampus", [14, 31]),
    ("3rd-Ventricle", [11]),
    ("4th-Ventricle", [12]),
    ("Amygdala", [15, 32]),
    ("Cerebral-Cortex", [2, 22]),
    ("CSF", [16]),
    ("choroid-plexus", [20, 36]),
]

# ---------------------------------------------------------------------------
# Anatomically compatible OASIS <-> IXI label mapping (for Task 3)
# ---------------------------------------------------------------------------
# All 35 OASIS structures exist in IXI's 46-class Seg_norm space (shifted by +1
# after index 15 because IXI includes index 16 = CSF).
# Of those 35, 29 are in IXI's official 30-structure VOI evaluation set (all except CSF).
OASIS_TO_IXI_IDX: Dict[int, int] = {
    **{i: i for i in range(1, 16)},      # 1..15 match directly
    **{i: i + 1 for i in range(16, 36)}, # 16..35 in OASIS == 17..36 in IXI Seg_norm
}

# The 29 structures present in BOTH OASIS (1..35) and IXI official 30-VOI set:
SHARED_29_STRUCTURES: List[Tuple[str, int, int]] = [
    (OASIS_LABELS[o_id], o_id, OASIS_TO_IXI_IDX[o_id])
    for o_id in range(1, 36)
    if OASIS_TO_IXI_IDX[o_id] in IXI_VOI_LBLS
]
