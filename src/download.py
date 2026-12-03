"""Download helper for official TransMorph datasets and pretrained checkpoints.

Usage (from repository root):
    python -m src.download --task2           # Download OASIS + IXI datasets & Task 2 weights
    python -m src.download --all-bonus       # Also download Bonus variant weights
    python -m src.download --status          # Check what is present locally
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Iterable

from .config import CHECKPOINTS_DIR, DOWNLOAD_LINKS, IXI_DIR, OASIS_DIR


TASK2_KEYS = (
    "oasis_data",
    "ixi_data",
    "ckpt_oasis_transmorph",
    "ckpt_ixi_transmorph",
)

BONUS_KEYS = (
    "ckpt_oasis_transmorph_large",
    "ckpt_ixi_transmorph_bspl",
    "ckpt_ixi_transmorph_diff",
    "ckpt_ixi_transmorph_bayes",
)


def download_item(key: str, extract_zip: bool = True) -> Path:
    """Download a single official resource from Google Drive via `gdown`."""
    import gdown

    meta = DOWNLOAD_LINKS[key]
    dest = Path(meta["dest"])
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] {key} already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"[download] {key} ({meta['size']}) -> {dest}")
        try:
            out = gdown.download(id=meta["gdrive_id"], output=str(dest), quiet=False)
            if out is None or not dest.exists():
                raise RuntimeError("gdown returned None")
        except Exception as exc:
            print(
                f"\n[!] Automatic Google Drive download failed for `{key}` ({exc}).\n"
                f"    Please download it manually in your browser and place it at:\n"
                f"      URL:  {meta['url']}\n"
                f"      Path: {dest}\n"
            )
            return dest

    if extract_zip and dest.suffix == ".zip" and dest.exists():
        # Check if already extracted by looking for .pkl files in dest.parent
        if not list(dest.parent.rglob("*.pkl")):
            print(f"[extract] {dest} -> {dest.parent}")
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(dest.parent)
        else:
            print(f"[skip] Already extracted .pkl files found under {dest.parent}")
    return dest


def print_status() -> None:
    """Print local presence of datasets and checkpoints."""
    print("=== Local Data & Checkpoints Status ===")
    for key, meta in DOWNLOAD_LINKS.items():
        p = Path(meta["dest"])
        if p.exists():
            print(f"  [OK]      {key:30s} -> {p.relative_to(p.parents[2]) if len(p.parents) > 2 else p} ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"  [MISSING] {key:30s} ({meta['size']}) | {meta['url']}")
    print(f"\n  OASIS .pkl files found: {len(list(OASIS_DIR.rglob('*.pkl')))}")
    print(f"  IXI   .pkl files found: {len(list(IXI_DIR.rglob('*.pkl')))}")
    print(f"  Checkpoints found:      {[p.name for p in sorted(CHECKPOINTS_DIR.glob('*')) if not p.name.startswith('.')]}")


def download_keys(keys: Iterable[str]) -> None:
    for key in keys:
        download_item(key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official TransMorph data & weights.")
    parser.add_argument("--task2", action="store_true", help="Download OASIS/IXI data + Task 2 checkpoints")
    parser.add_argument("--all-bonus", action="store_true", help="Also download Bonus variant checkpoints")
    parser.add_argument("--only", nargs="+", choices=list(DOWNLOAD_LINKS.keys()), help="Download specific keys")
    parser.add_argument("--status", action="store_true", help="Show local status of files")
    args = parser.parse_args()

    if args.status or not (args.task2 or args.all_bonus or args.only):
        print_status()
        return

    keys = []
    if args.task2:
        keys.extend(TASK2_KEYS)
    if args.all_bonus:
        keys.extend(BONUS_KEYS)
    if args.only:
        keys.extend(args.only)

    download_keys(dict.fromkeys(keys))
    print_status()


if __name__ == "__main__":
    main()
