# FoundationsAIMB_Mini-Project_Registration

Mini-Project 2 (**Image Registration**) for *Foundations of AI in Biomedicine I* — Group B (Tobias Konieczny, Paula Maria Gal, Erik Stoklasa, Isabel Martínez Torres).

## Overview

This repository contains our reproduction, cross-dataset generalization study, qualitative analysis, and variant comparison of **TransMorph** on two 3D brain MRI registration benchmarks (**OASIS** and **IXI**) using the official pretrained checkpoints (inference only, no retraining).

- **Paper:** Chen et al., [*TransMorph: Transformer for unsupervised medical image registration*](https://doi.org/10.1016/j.media.2022.102615), *Medical Image Analysis*, 82, 102615, 2022.
- **Official repository:** [junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration)
- **Datasets:**
  - **OASIS (Learn2Reg 2021 Task 03):** Inter-patient brain MRI registration (`160 × 192 × 224`, 35 FreeSurfer structures, 19 labeled validation pairs).
  - **IXI:** Atlas-to-patient brain MRI registration (`160 × 192 × 224`, 30 evaluated FreeSurfer structures / 17 bilateral groups, 115 test scans).
- **Assignment sheet:** [`docs/AIM_1_Elite_P2.pdf`](docs/AIM_1_Elite_P2.pdf)

---

## Key Reproduced Results (Task 2 — Pretrained `TransMorph`, Inference Only)

| Dataset (Split) | Protocol | Metric | Official Repo | Paper | **Ours (Reproduced)** |
|---|---|---|---:|---:|---:|
| **OASIS** (Val, $N=19$) | Inter-patient (35 labels, NN warp) | **Dice** | `0.8575 ± 0.0145` | `0.858 ± 0.014` | **`0.8575 ± 0.0142`** |
| **OASIS** (Val, $N=19$) | Inter-patient (35 labels, NN warp) | **HD95 (mm)** | `1.4594` | `1.494 ± 0.288` | **`1.4594 ± 0.3253`** |
| **OASIS** (Val, $N=19$) | Inter-patient (35 labels, NN warp) | **SDlogJ** | `0.1253` | `0.118 ± 0.019` | **`0.1253 ± 0.0152`** |
| **OASIS** (Val, $N=19$) | Shared regularity metric | **% $\|J\| \le 0$** | — | — | **`0.807 ± 0.139%`** |
| **IXI** (Test, $N=115$) | Atlas-to-patient (17 grp / 30 VOI) | **Dice** (`17×115` std) | `0.753 ± 0.123` | `0.754 ± 0.124` | **`0.753 ± 0.126`** *(per-case: `0.753 ± 0.030`)* |
| **IXI** (Test, $N=115$) | Atlas-to-patient (trilinear warp) | **% $\|J\| \le 0$** | `1.579 ± 0.328%` | `1.579 ± 0.328%` | **`1.502 ± 0.342%`** |
| **IXI** (Test, $N=115$) | Shared regularity metric | **SDlogJ** | — | — | **`0.1264 ± 0.0140`** |

---

## Tasks & Repository Layout

| Task | Description | Where in Repo |
|---|---|---|
| **Task 1** | Understand TransMorph (method, Transformer vs. CNN, unsupervised loss, regularization, variants) | Report |
| **Task 2** | Reproduce in-dataset results on **OASIS** and **IXI** using pretrained `TransMorph` + shared metrics table | [`notebooks/02_oasis_inference.ipynb`](notebooks/02_oasis_inference.ipynb), [`notebooks/02_ixi_inference.ipynb`](notebooks/02_ixi_inference.ipynb), [`src/`](src/) |
| **Task 3** | Cross-dataset generalization (**OASIS → IXI** and **IXI → OASIS**, inference only) | Uses `src/models/`, `src/data.py`, `src/inference.py`, `src/config.py` (`OASIS_TO_IXI_IDX`) |
| **Task 4** | Qualitative visual inspection (good/poor cases, deformation fields) & reproducibility analysis | Uses `results/predictions/*/examples/`, `results/metrics/`, [`docs/reproducibility_log.md`](docs/reproducibility_log.md) |
| **Bonus** | Compare additional TransMorph variant (`TransMorph-bspl`, `TransMorph-diff`, or `TransMorph-Bayes`) | Model factory already supports all variants in `src/models/__init__.py` |

```text
docs/
  AIM_1_Elite_P2.pdf               Assignment sheet
  reproducibility_log.md           All code/API fixes & official-repo quirks (for Task 4)
notebooks/
  02_oasis_inference.ipynb         Task 2a: OASIS inter-patient inference & evaluation
  02_ixi_inference.ipynb           Task 2b: IXI atlas-to-patient inference + shared Task 2 table
src/
  config.py                        Paths, GDrive links, published benchmarks, OASIS/IXI label maps
  data.py                          Unified OASISValDataset & IXITestDataset loaders + diagnostics
  download.py                      Automatic downloader (`gdown`) + status checker
  inference.py                     Unified evaluation & saving runner (flows, examples, CSVs)
  metrics.py                       Official OASIS (Dice, HD95, SDlogJ) & IXI (Dice, %|J|<=0) + shared
  models/                          Modernized official TransMorph, OASIS, bspl, diff, Bayes models
  surface_distance/                Modernized official DeepMind surface_distance (HD95)
results/
  metrics/                         Exported per-case, per-structure, and summary CSVs (committed)
  figures/                         Generated figures (committed)
  predictions/                     Saved deformation fields & example volumes (git-ignored)
data/                              Preprocessed OASIS & IXI .pkl datasets (git-ignored)
checkpoints/                       Pretrained .pth.tar weights (git-ignored)
requirements.txt
```

---

## Setup & Reproduction

### 1. Environment (Python 3.11 or 3.12 recommended)

```bash
python3.12 -m venv .venv
# or: uv venv --python 3.12 .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Data & Pretrained Checkpoints

Run the built-in download helper (downloads via `gdown` and extracts `.zip` archives automatically):

```bash
python -m src.download --task2
# Optional: also download Bonus variant checkpoints:
python -m src.download --all-bonus
# Check local status:
python -m src.download --status
```

If Google Drive rate-limits `gdown`, download manually in your browser and place at these exact paths:

| Resource | Size | Target Path | Official Link |
|---|---:|---|---|
| OASIS `.pkl` dataset | 1.3 GB | `data/oasis/OASIS_L2R_2021_task03.zip` (unzip into `data/oasis/`) | [Google Drive](https://drive.google.com/uc?export=download&id=1BdEaylMDpeXtyuX5QH8l_Ut4OgenKss4) |
| IXI `.pkl` dataset | 1.44 GB | `data/ixi/IXI_data.zip` (unzip into `data/ixi/`) | [Google Drive](https://drive.google.com/uc?export=download&id=1-VQewCVNj5eTtc3eQGhTM2yXBQmgm8Ol) |
| OASIS `TransMorph` weights | 0.8 GB | `checkpoints/oasis_transmorph.pth.tar` | [Google Drive](https://drive.google.com/uc?export=download&id=1FRDmfDreHBsvuYdCeUwauU80CWGsiUb7) |
| IXI `TransMorph` weights | 0.8 GB | `checkpoints/ixi_transmorph.pth.tar` | [Google Drive](https://drive.google.com/uc?export=download&id=1YjrUMjzhbZJ4UpjN5GP1y6kW_fSK6OV_) |
| *(Bonus)* IXI `TransMorph-bspl` | 0.7 GB | `checkpoints/ixi_transmorph_bspl.pth.tar` | [Google Drive](https://drive.google.com/uc?export=download&id=1-EHVCM7ayuQk-2katQDgGoDdRZE0YLD2) |
| *(Bonus)* IXI `TransMorph-diff` | 0.5 GB | `checkpoints/ixi_transmorph_diff.pth.tar` | [Google Drive](https://drive.google.com/uc?export=download&id=1K_6-CS_x7tkgYQWXGMhGIhksk83pCBu4) |
| *(Bonus)* IXI `TransMorph-Bayes` | 0.9 GB | `checkpoints/ixi_transmorph_bayes.pth.tar` | [Google Drive](https://drive.google.com/uc?export=download&id=1PIOR7cq9e4-0aWdONkD-MC54eiBIYnRV) |

### 3. Run Task 2 Notebooks

```bash
jupyter notebook notebooks/02_oasis_inference.ipynb
jupyter notebook notebooks/02_ixi_inference.ipynb
```

---

## Handoff Guide for Teammates (Tasks 3, 4 & Bonus)

> **Nobody needs to re-run Task 2!**  
> All Task 2 quantitative results (`results/metrics/task2_*.csv`), preview figures (`results/figures/task2_*_preview.png`), executed notebooks, reusable `src/` pipeline, and technical adaptation notes (`docs/reproducibility_log.md`) are already committed in this repository. Large binary files (`data/`, `checkpoints/`, and full 3D `results/predictions/`) are git-ignored due to GitHub's file-size limits.

---

### Task 3 — Cross-Dataset Generalization (OASIS ↔ IXI)

**What is already provided for you:**
- Baseline in-dataset CSVs to compare against: `results/metrics/task2_oasis_transmorph_*.csv` and `results/metrics/task2_ixi_transmorph_*.csv`.
- A fully decoupled model/dataset/evaluation pipeline (`src/models/`, `src/data.py`, `src/inference.py`, `src/metrics.py`).
- Exact anatomically compatible label mappings in `src/config.py` (`OASIS_TO_IXI_IDX` and `SHARED_29_STRUCTURES`, covering the 29 FreeSurfer structures shared between OASIS's 35 labels and IXI's 30 VOI labels — all except `CSF`, which is absent in OASIS).

**What you need to do:**
1. Set up `.venv` (Step 1 above) and download the datasets + Task 2 checkpoints once:
   ```bash
   python -m src.download --task2
   ```
2. Create `notebooks/03_cross_dataset.ipynb` and run **only** the two cross-dataset evaluations (do **not** re-run Task 2 or modify weights):
   ```python
   from src.config import CHECKPOINTS_DIR, SHARED_29_STRUCTURES
   from src.data import OASISValDataset, IXITestDataset, find_oasis_eval_dir, find_ixi_paths, inspect_dataset
   from src.models import load_transmorph, get_device
   from src.inference import run_oasis_evaluation, run_ixi_evaluation

   device = get_device()

   # 1. OASIS-pretrained model applied to IXI Test set (115 scans):
   model_oasis = load_transmorph("TransMorph-OASIS", CHECKPOINTS_DIR / "oasis_transmorph.pth.tar", device)
   atlas_path, ixi_test_dir = find_ixi_paths(split="Test")
   ixi_ds = IXITestDataset(atlas_path, ixi_test_dir)
   res_oasis_on_ixi = run_ixi_evaluation(model_oasis, "TransMorph-OASIS", ixi_ds, "task3_oasis_on_ixi", device)

   # 2. IXI-pretrained model applied to OASIS Val set (19 pairs):
   model_ixi = load_transmorph("TransMorph-IXI", CHECKPOINTS_DIR / "ixi_transmorph.pth.tar", device)
   oasis_ds = OASISValDataset(find_oasis_eval_dir())
   res_ixi_on_oasis = run_oasis_evaluation(model_ixi, "TransMorph-IXI", oasis_ds, "task3_ixi_on_oasis", device)
   ```
3. Verify compatibility before/during inference (`inspect_dataset()` + visual mid-slice check — both datasets already share `(160, 192, 224)` shape, `[0, 1]` intensity scaling, and axis orientation, as seen in `results/figures/task2_*_preview.png`).
4. Compare `task3_oasis_on_ixi_*.csv` and `task3_ixi_on_oasis_*.csv` against the committed `task2_*` CSVs using `SHARED_29_STRUCTURES`, and account for protocol shift (inter-patient vs. atlas-to-patient), training-supervision shift (OASIS used auxiliary 35-class Dice loss; IXI was purely unsupervised), and the undocumented decoder difference (4-stage half-res OASIS vs. 5-stage full-res IXI; see [`docs/reproducibility_log.md`](docs/reproducibility_log.md)).
5. Commit your notebook + `results/metrics/task3_*.csv` + figures, and **share your generated `results/predictions/task3_*/examples/` bundles (~630 MB) with the Task 4 teammate** so they can plot cross-dataset examples without re-running Task 3.

---

### Task 4 — Qualitative Evaluation & Reproducibility

**What you CAN do immediately from GitHub alone (zero downloads, zero inference):**
- **Complete Reproducibility Analysis:** All reproduced vs. published numbers (`results/metrics/task2_table_oasis.csv`, `task2_table_ixi.csv`, `task2_table_shared.csv`), exact runtimes & software versions, and all **10 code/library adaptations & official-repo discrepancies** (including the undocumented OASIS 4-stage vs. IXI 5-stage decoder difference, Learn2Reg `SDlogJ` `+3` shift, IXI `17×115` std aggregation, `Val/` default bug, and `errata.md`) are already documented in [`docs/reproducibility_log.md`](docs/reproducibility_log.md).
- **Best / Median / Worst Case Selection & Quantitative Inspection:** Per-case and per-structure CSVs (`results/metrics/task2_*_per_case.csv`, `task2_*_per_structure.csv`) are already committed, and quick preview plots are in `results/figures/task2_oasis_preview.png` and `results/figures/task2_ixi_preview.png`.
  - Pre-selected OASIS cases: Best = `p_0445_0446`, Median = `p_0453_0454`, Worst = `p_0440_0441` (plus `best2–3` and `worst2–3`).
  - Pre-selected IXI cases: Best = `subject_366`, Median = `subject_57`, Worst = `subject_206` (plus `best2–3` and `worst2–3`).

**What you CANNOT do from GitHub alone:**
- Custom 3D visual plots (multi-plane slices, zoomed error regions, deformed grid visualizations, RGB displacement field maps, Jacobian determinant / folding overlays `|J| <= 0`, and segmentation contour overlays) require the full 3D `.npz` example bundles saved in `results/predictions/`, which are **not** pushed to GitHub because they total **~630 MB** for Task 2 (14 files × ~45 MB each).

**How to get the Task 2 3D example files without running any inference:**
1. **Contact Tobias directly** — he has the precomputed `results/predictions/task2_oasis_transmorph/examples/` and `results/predictions/task2_ixi_transmorph/examples/` folders (**~630 MB total**) ready to send to you.
2. Place them into `results/predictions/` locally so the paths match:
   - `results/predictions/task2_oasis_transmorph/examples/{best1..3,median,worst1..3}_*.npz`
   - `results/predictions/task2_ixi_transmorph/examples/{best1..3,median,worst1..3}_*.npz`
3. Similarly, ask the **Task 3** teammate for their `results/predictions/task3_*/examples/` bundles once Task 3 finishes (so you can plot both in-dataset and cross-dataset good/poor cases in `notebooks/04_qualitative_eval.ipynb`).
4. Load any `.npz` bundle directly in Python (each contains all 3D volumes needed for every Task 4 plot):
   ```python
   import numpy as np
   from src.metrics import jacobian_determinant_vxm

   d = np.load("results/predictions/task2_ixi_transmorph/examples/worst1_subject_206.npz")
   # Keys: 'moving', 'fixed', 'warped' (160,192,224),
   #       'moving_seg', 'fixed_seg', 'warped_seg' (160,192,224),
   #       'flow' (3,160,192,224)
   jac_det = jacobian_determinant_vxm(d["flow"].astype(np.float32))  # folded voxels: jac_det <= 0
   ```
   *(If you ever need all 19/115 deformation fields locally too, Tobias can send the `flows/` folders or you can regenerate any single pair in ~1 second.)*

---

### Bonus Task — Compare a TransMorph Variant

**What is already provided for you:**
- Standard `TransMorph` baseline CSVs on IXI (`results/metrics/task2_ixi_transmorph_*.csv`) — **no need to re-run Task 2**.
- All three official IXI TransMorph variants (`"TransMorph-bspl"`, `"TransMorph-diff"`, `"TransMorph-Bayes"`) are **already ported, modernized for CPU/MPS/CUDA, and wired into `src/models/__init__.py`**.

**What you need to do:**
1. Set up `.venv` (Step 1) and download only the IXI dataset + your chosen variant checkpoint(s) (e.g. `TransMorph-bspl` or `TransMorph-Bayes`):
   ```bash
   python -m src.download --only ixi_data ckpt_ixi_transmorph_bspl
   # Or download all bonus checkpoints at once:
   python -m src.download --only ixi_data && python -m src.download --all-bonus
   ```
2. Create `notebooks/05_bonus_variant.ipynb` and evaluate your variant with the exact same IXI evaluation protocol:
   ```python
   from src.config import CHECKPOINTS_DIR
   from src.data import IXITestDataset, find_ixi_paths
   from src.models import load_transmorph, get_device
   from src.inference import run_ixi_evaluation

   device = get_device()
   atlas_path, ixi_test_dir = find_ixi_paths(split="Test")
   ixi_ds = IXITestDataset(atlas_path, ixi_test_dir)

   model_bspl = load_transmorph("TransMorph-bspl", CHECKPOINTS_DIR / "ixi_transmorph_bspl.pth.tar", device)
   res_bspl = run_ixi_evaluation(model_bspl, "TransMorph-bspl", ixi_ds, "bonus_ixi_transmorph_bspl", device)
   ```
   - `"TransMorph-diff"` and `"TransMorph-Bayes"` work identically (for `"TransMorph-Bayes"`, `forward_pair` runs `mc_samples=25` MC dropout passes and automatically saves `appearance_uncert` — Eq. (25) — and `transform_uncert` — Eq. (22) — inside each example `.npz` bundle!).
   - *(Optional: you can also run the chosen IXI variant on OASIS via `run_oasis_evaluation(...)` to test cross-dataset generalization of the variant.)*
3. Compare your exported `results/metrics/bonus_*.csv` directly against `results/metrics/task2_ixi_transmorph_*.csv` (Dice, `%|J|<=0`, `SDlogJ`, per-structure Dice, and qualitative deformation smoothness / uncertainty maps).
