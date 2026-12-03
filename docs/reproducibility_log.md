# Reproducibility & Adaptation Log (TransMorph on OASIS & IXI)

This document tracks every technical adaptation, discrepancy, and undocumented detail discovered while reproducing Chen et al. (*Medical Image Analysis*, 2022) from the official repository (`junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration`). It directly supports **Task 2** documentation and **Task 4** reproducibility analysis.

---

## 1. Undocumented Architectural Difference Between OASIS and IXI Checkpoints

Inspecting `OASIS/TransMorph/models/TransMorph.py` vs. `IXI/TransMorph/models/TransMorph.py` revealed a critical difference **not documented in the paper**:

| Aspect | Official OASIS `TransMorph` (`OASIS/TransMorph/models/TransMorph.py`) | Official IXI `TransMorph` (`IXI/TransMorph/models/TransMorph.py`) |
|---|---|---|
| **Decoder stages** | **4 blocks (`up0`–`up3`)**, `up4` commented out; predicts half-res flow `(80, 96, 112)` then applies `nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)` | **5 blocks (`up0`–`up4`)**; predicts full-res flow `(160, 192, 224)` directly |
| **`SpatialTransformer` `align_corners`** | `align_corners=False` | `align_corners=True` |
| **Training loss** | **Semi-supervised:** `LNCC (1.0) + Dice (1.0) + Diffusion (1.0)` on 35 labels | **Unsupervised:** `LNCC (1.0) + Diffusion (1.0)` (no segmentation supervision) |
| **Registration protocol** | Inter-patient (`moving = scan_i`, `fixed = scan_j`) | Atlas-to-patient (`moving = atlas.pkl`, `fixed = patient_i`) |

**Impact:**
- Attempting to load the OASIS pretrained weights into the IXI `TransMorph` class fails with `state_dict` key/shape mismatches (`up3` output channels and missing `up4`). Our factory (`src/models/__init__.py`) preserves both exact architectures (`TransMorph-OASIS` vs. `TransMorph-IXI`) without modifying any pretrained weights.
- For **Task 3 (Cross-Dataset Generalization)**, the OASIS→IXI vs. IXI→OASIS comparison reflects **domain shift + protocol shift (inter-patient vs. atlas-to-patient) + supervision shift (semi-supervised Dice loss vs. unsupervised)**.

---

## 2. Code & Library Adaptations Required for Modern Python / PyTorch

The official 2022 codebase was written for older Python (≤3.9), PyTorch (~1.10), NumPy (<1.24), `timm`, and CUDA-only execution. We made the following minimal compatibility fixes while keeping weights and forward math unchanged:

1. **Removed hardcoded `.cuda()` calls:**
   - Official `TransMorph.py`, `TransMorph_Bayes.py`, `TransMorph_diff.py`, `utils.py`, and all `infer_*.py` / `submit_*.py` scripts hardcode `.cuda()` and `torch.cuda.set_device(...)`, crashing on CPU or Apple Silicon (MPS).
   - Fixed by moving tensors with `.to(device)` and registering internal grids/matrices as non-persistent buffers (`persistent=False`) in `TransMorphDiff` so `state_dict` keys remain unchanged.
2. **PyTorch ≥ 2.6 checkpoint loading (`weights_only`):**
   - Official scripts call `torch.load(path)` without `map_location` or `weights_only=False`. Updated to `torch.load(path, map_location="cpu", weights_only=False)`.
3. **Removed `timm.models.layers` deprecation:**
   - Updated imports to try `timm.layers` first with fallback to `timm.models.layers`.
4. **Removed `collections.Sequence` (Python 3.10+):**
   - Official `data/trans.py` used `collections.Sequence`, which raises `AttributeError` on Python ≥ 3.10. Replaced with direct NumPy transforms in `src/data.py`.
5. **Removed `future.utils.with_metaclass` in `finite_differences.py`:**
   - Replaced legacy Python 2/3 `future` import with native Python 3 `class FD(object, metaclass=ABCMeta)`.
6. **Removed `np.bool` in `OASIS/surface_distance/metrics.py` (NumPy ≥ 1.24):**
   - Line 49 checked `array.dtype != np.bool`, which raises `AttributeError` in NumPy ≥ 1.24. Updated to `bool`.
7. **Removed `pystrum` dependency for `jacobian_determinant_vxm`:**
   - The official `utils.py` only used `pystrum.pynd.ndutils.volsize2ndgrid(volshape)`, which is mathematically identical to `np.meshgrid(*[np.arange(s) for s in volshape], indexing="ij")`. Replacing it avoids broken legacy installs on modern Python.
8. **Explicit `indexing="ij"` in `torch.meshgrid`:**
   - Added `indexing="ij"` in `SpatialTransformer`, `WindowAttention`, and `transformation.py` to silence PyTorch deprecation warnings while preserving exact 2022 behavior.
9. **Replaced deprecated `DataFrame.append` and `scipy.ndimage.interpolation`:**
   - Official `OASIS/evaluation.py` used `DataFrame.append` (removed in pandas ≥ 2.0) and `scipy.ndimage.interpolation`. Modernized in `src/metrics.py`.
10. **Exact CPU memory optimization for full-resolution 3D decoding & 46-class label warping:**
   - On macOS ARM64 CPU (no MKLDNN), `TransMorph-IXI`'s full-resolution `up4` layer (`Conv3d(64, 16, 3)` on `160×192×224`) triggers a ~47 GB `im2col` allocation, and official 46-channel `one_hot` label warping allocates ~4 GB.
   - Implemented exact 8-slice slab-chunked CPU `Conv3d` (`max abs diff = 0.0`) in `Conv3dReLU` and streaming chunked one-hot warping in `src/metrics.py`, reducing inference + metrics to **~13.5 s/pair** on Apple Silicon CPU with zero change to weights or output values.

---

## 3. Evaluation & Documentation Quirks Found in the Official Repository

1. **Default split bug in `IXI/TransMorph/infer_TransMorph.py` (line 16):**
   - The official inference script defaults to `test_dir = 'Path_to_IXI_data/Val/'` (58 scans) instead of `Test/` (115 scans), even though the paper Table 3 reports Test-set results on all **115** test scans.
2. **Post-publication change in IXI label warping (`TransMorph_on_IXI.md`, 09/07/2022):**
   - The authors updated `infer_TransMorph.py` after paper submission to warp segmentation labels via **one-hot trilinear interpolation + argmax** instead of nearest-neighbor interpolation, changing the official README Table slightly (`TransMorph` `0.753 ± 0.123` in README vs. `0.754 ± 0.124` in Paper Table 3). Our `src/metrics.py` supports both `warp_mode="trilinear"` (official default) and `"nearest"`.
3. **How IXI mean ± std (`0.753 ± 0.123`) is aggregated in `IXI/analysis.py`:**
   - `IXI/analysis.py` averages Left/Right hemispheres into **17 structure groups** (`outstruct`), forming a `17 × 115` matrix, and computes `exp_data.mean()` and `exp_data.std()` over **all `17 × 115` entries** (which mixes inter-structure variance and inter-subject variance, explaining the large `± 0.123` std). We report both this exact official `17 × 115` statistic and standard across-case mean ± std across the 115 patients.
4. **Paper errata (`errata.md`):**
   - Paper Sec. 4.1.2 states **29** structures for IXI, whereas the official code evaluates **30** FreeSurfer substructures (confirmed in `errata.md` and `IXI/Anatomical_Structures.md`).
   - Paper Sec. 4.1.3 states OASIS scans are **T2** MRI; `errata.md` corrects this to **T1** MRI.
5. **OASIS Learn2Reg `SDlogJ` formula & half-resolution roundtrip (`OASIS/evaluation.py`):**
   - Official `submit_TransMorph.py` saves `flow` downsampled by `0.5×` (`order=2`, `float16`) as `(3, 80, 96, 112)` and `OASIS/evaluation.py` zooms it back `2×` (`order=2`) before warping labels with `scipy.ndimage.map_coordinates(..., order=0)`.
   - Official `SDlogJ` uses central differences `[-0.5, 0, 0.5]` on the interior `[2:-2, 2:-2, 2:-2]` and computes `np.log((jac_det + 3).clip(1e-9, 1e9)).std()` (note the `+ 3` shift used by Learn2Reg 2021!).
6. **OASIS evaluation split availability:**
   - The 38 Learn2Reg Test scans have hidden ground-truth labels (organizer-only evaluation). Local quantitative reproduction therefore evaluates on the labeled **19-pair Validation split** (stored under `Test/` inside `OASIS_L2R_2021_task03.zip`) and compares against Paper Table 5 **Validation** numbers.

---

## 4. Local Runtime & Hardware Environment (Task 2 Execution)

- **Machine / Device:** `macOS-26.7.3-arm64-arm-64bit`, Apple Silicon GPU (`mps`)
- **Software versions:** Python `3.12.15`, PyTorch `2.15.0`, NumPy `2.5.5`, SciPy `1.18.1`, `timm 1.0.31`
- **OASIS runtime (`N = 19` pairs):** `109.84 s` total (`0.641 s/pair` forward pass on MPS; rest is HD95 + `SDlogJ` + saving)
- **IXI runtime (`N = 115` test scans):** `443.38 s` total (`1.464 s/scan` forward pass on MPS)
- **Reproduced vs. Official:**
  - **OASIS (Val, 19 pairs):** Dice **`0.8575 ± 0.0142`** (official repo: `0.8575 ± 0.0145`, paper: `0.858 ± 0.014`), HD95 **`1.4594 ± 0.3253`** (official repo: `1.4594`, paper: `1.494 ± 0.288`), SDlogJ **`0.1253 ± 0.0152`** (official repo: `0.1253`, paper: `0.118 ± 0.019`), `%|J|<=0` **`0.807 ± 0.139%`**.
  - **IXI (Test, 115 scans):** Affine raw Dice **`0.386`** (paper: `0.386`), TransMorph official `17×115` Dice **`0.753 ± 0.126`** (official repo: `0.753 ± 0.123`, paper: `0.754 ± 0.124`), across-case Dice **`0.753 ± 0.030`** (17 groups) / **`0.751 ± 0.030`** (30 VOI), `%|J|<=0` **`1.502 ± 0.342%`** (paper/repo: `1.579 ± 0.328%`), SDlogJ **`0.1264 ± 0.0140`**.
