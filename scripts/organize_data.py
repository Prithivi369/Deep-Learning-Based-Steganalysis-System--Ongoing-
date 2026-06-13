#!/usr/bin/env python3
"""
scripts/organize_data.py

Maps the 4 downloaded datasets into the folder structure expected by model/dataset.py:

    data/
        train/ {cleanTrain, DCTTrain, FFTTrain, LSBTrain, PVDTrain, SSB4Train, SSBNTrain}
        test/  {cleanTest,  DCTTest,  FFTTest,  LSBTest,  PVDTest,  SSB4Test,  SSBNTest}
        val/   {cleanVal,   DCTVal,   FFTVal,   LSBVal,   PVDVal,   SSB4Val,   SSBNVal}

Source datasets
---------------
  Digital Steganography  — flat (no split), 6 methods; split 80/10/10 by sorted filename
  Stego-Images-Dataset   — pre-split; clean → clean class, stego → LSB class
  Stego-pvd-dataset      — pre-split; stegoTrain/Test/Val → PVD class
  Landscape Images 12K   — reserved for Phase 1.3 (custom stego generation), not used here

Modes
-----
  (default)  dry-run  — print what WOULD be created; no filesystem changes
  --apply             — create symlinks on disk
  --verify            — count files in an already-organised structure

Usage
-----
  python3 scripts/organize_data.py
  python3 scripts/organize_data.py --apply
  python3 scripts/organize_data.py --verify
"""

import argparse
import sys
from pathlib import Path

# PIL import deferred to apply mode (avoid import cost in dry-run)

# ── Paths ─────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA      = REPO_ROOT / "data"

DIGITAL   = DATA / "Digital Steganography"
SI_ROOT   = DATA / "Stego-Images-Dataset"
PVD_ROOT  = DATA / "Stego-pvd-dataset"

# ── Constants ─────────────────────────────────────────────────────────────────

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def list_images(folder: Path) -> list[Path]:
    """Return sorted list of image files in folder. Raises if folder missing."""
    if not folder.exists():
        raise FileNotFoundError(f"Source folder not found: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def split_80_10_10(files: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    """
    Deterministic 80/10/10 split.
    Input must already be sorted (list_images guarantees this).
    Val receives the remainder after rounding so no images are dropped.
    """
    n       = len(files)
    n_train = int(n * 0.80)
    n_test  = int(n * 0.10)
    train   = files[:n_train]
    test    = files[n_train : n_train + n_test]
    val     = files[n_train + n_test :]
    return train, test, val


def is_convertible_to_rgb(path: Path) -> bool:
    """
    Accept images that can be losslessly converted to RGB:
      RGB  — already correct
      RGBA — strip alpha (SI clean images are RGBA)
      L    — replicate to 3 channels (SSB4/SSBN are grayscale)
    Reject P (palette), CMYK, and unreadable files.
    """
    from PIL import Image
    try:
        with Image.open(path) as img:
            return img.mode in ("RGB", "RGBA", "L")
    except Exception:
        return False


def link_batch(
    src_files:   list[Path],
    dst_dir:     Path,
    prefix:      str  = "",
    apply:       bool = False,
    check_rgb:   bool = False,
) -> tuple[int, int]:
    """
    Symlink (or dry-run) each file from src_files into dst_dir.

    Destination filename = prefix + src.name, ensuring uniqueness when
    merging multiple sources into one directory.

    Returns (n_would_link, n_skipped_non_rgb).
    RGB check is only performed when check_rgb=True (i.e. --apply mode).
    """
    if apply:
        dst_dir.mkdir(parents=True, exist_ok=True)
    linked  = 0
    skipped = 0

    for src in src_files:
        if check_rgb and not is_convertible_to_rgb(src):
            skipped += 1
            continue

        dst_name = f"{prefix}{src.name}" if prefix else src.name
        dst      = dst_dir / dst_name

        if dst.exists() or dst.is_symlink():
            linked += 1          # already present — count it
            continue

        if apply:
            dst.symlink_to(src.resolve())

        linked += 1              # newly linked (or would be, in dry-run)

    return linked, skipped


# ── Main orchestration ────────────────────────────────────────────────────────

def run(apply: bool) -> None:
    mode_label = "APPLY" if apply else "DRY-RUN"
    check_rgb  = apply   # RGB check only in --apply mode (opening 23K files is slow)

    print(f"\n{'='*64}")
    print(f"  organize_data.py  [{mode_label}]")
    print(f"{'='*64}")
    if not apply:
        print("\n  No filesystem changes. Pass --apply to create symlinks.\n")
    else:
        print("\n  Creating symlinks. Non-RGB files will be skipped.\n")

    totals = {}   # dst_folder_name -> int

    # ── Pre-compute Digital Stego splits ──────────────────────────────────────
    # Each method folder is flat (no train/test split). We split deterministically
    # by sorted filename: first 80% → train, next 10% → test, remainder → val.
    # lsb_grayscale/ is intentionally excluded (not RGB).

    print("Digital Steganography splits (80 / 10 / 10 by sorted filename):")
    ds = {}   # method -> (train_files, test_files, val_files)
    for method in ("dct", "fft", "lsb", "ssb4", "ssbn"):
        files = list_images(DIGITAL / method)
        tr, te, va = split_80_10_10(files)
        ds[method] = (tr, te, va)
        print(f"    {method:<6}  total={len(files):>5}  "
              f"train={len(tr):>4}  test={len(te):>4}  val={len(va):>4}")

    print()

    # ─────────────────────────────────────────────────────────────────────────
    # CLEAN
    # Source: Stego-Images-Dataset train/train/clean  (4 000 PNG)
    #         Stego-Images-Dataset test/test/clean    (2 000 PNG)
    #         Stego-Images-Dataset val/val/clean      (2 000 PNG)
    # No prefix needed — single source per destination.
    # ─────────────────────────────────────────────────────────────────────────
    print("clean:")
    for split, src_sub, dst_name in [
        ("train", SI_ROOT / "train" / "train" / "clean", "cleanTrain"),
        ("test",  SI_ROOT / "test"  / "test"  / "clean", "cleanTest"),
        ("val",   SI_ROOT / "val"   / "val"   / "clean", "cleanVal"),
    ]:
        files    = list_images(src_sub)
        dst      = DATA / split / dst_name
        n, skip  = link_batch(files, dst, apply=apply, check_rgb=check_rgb)
        totals[dst_name] = n
        print(f"    {dst_name:<16}  n={n:>6}  skipped={skip}  "
              f"← SI/{split}/clean")

    # ─────────────────────────────────────────────────────────────────────────
    # DCT
    # Source: Digital Steganography/dct/ — 80/10/10 split
    # No prefix needed — single source.
    # ─────────────────────────────────────────────────────────────────────────
    print("\nDCT:")
    for idx, (split, dst_name) in enumerate([
        ("train", "DCTTrain"), ("test", "DCTTest"), ("val", "DCTVal")
    ]):
        files   = ds["dct"][idx]
        dst     = DATA / split / dst_name
        n, skip = link_batch(files, dst, apply=apply, check_rgb=check_rgb)
        totals[dst_name] = n
        print(f"    {dst_name:<16}  n={n:>6}  skipped={skip}  "
              f"← DS/dct/{split}")

    # ─────────────────────────────────────────────────────────────────────────
    # FFT
    # Source: Digital Steganography/fft/ — 80/10/10 split
    # ─────────────────────────────────────────────────────────────────────────
    print("\nFFT:")
    for idx, (split, dst_name) in enumerate([
        ("train", "FFTTrain"), ("test", "FFTTest"), ("val", "FFTVal")
    ]):
        files   = ds["fft"][idx]
        dst     = DATA / split / dst_name
        n, skip = link_batch(files, dst, apply=apply, check_rgb=check_rgb)
        totals[dst_name] = n
        print(f"    {dst_name:<16}  n={n:>6}  skipped={skip}  "
              f"← DS/fft/{split}")

    # ─────────────────────────────────────────────────────────────────────────
    # LSB  — merged from two sources; prefixes REQUIRED to avoid collisions
    #
    # LSBTrain:
    #   si_  ← SI/train/stego/             (12 000 PNG, names: image_xxxxx_*.png)
    #   ds_  ← DS/lsb/ train split         (numeric .png names: 0.png, 1.png …)
    #
    # LSBTest:
    #   si_s_ ← SI/test/stego/             (6 000 PNG)
    #   si_b_ ← SI/test/stego_b64/         (6 000 PNG — SAME filenames as stego/)
    #   si_z_ ← SI/test/stego_zip/         (6 000 PNG — SAME filenames as stego/)
    #   ds_   ← DS/lsb/ test split
    #
    #   stego_b64 and stego_zip are collapsed into LSBTest per PLAN.md decision.
    #   The three SI test folders share identical filenames — prefixes are mandatory.
    #
    # LSBVal:
    #   si_  ← SI/val/stego/               (6 000 PNG)
    #   ds_  ← DS/lsb/ val split
    # ─────────────────────────────────────────────────────────────────────────
    print("\nLSB (merged from SI stego + DS lsb; prefixes prevent filename collisions):")

    # LSBTrain
    dst     = DATA / "train" / "LSBTrain"
    n1, s1  = link_batch(list_images(SI_ROOT / "train" / "train" / "stego"),
                          dst, prefix="si_",  apply=apply, check_rgb=check_rgb)
    n2, s2  = link_batch(ds["lsb"][0],
                          dst, prefix="ds_",  apply=apply, check_rgb=check_rgb)
    totals["LSBTrain"] = n1 + n2
    print(f"    {'LSBTrain':<16}  n={n1+n2:>6}  skipped={s1+s2}  "
          f"← si_({n1}) + ds_({n2})")

    # LSBTest — three SI folders (identical filenames) + DS split
    dst     = DATA / "test" / "LSBTest"
    n1, s1  = link_batch(list_images(SI_ROOT / "test" / "test" / "stego"),
                          dst, prefix="si_s_", apply=apply, check_rgb=check_rgb)
    n2, s2  = link_batch(list_images(SI_ROOT / "test" / "test" / "stego_b64"),
                          dst, prefix="si_b_", apply=apply, check_rgb=check_rgb)
    n3, s3  = link_batch(list_images(SI_ROOT / "test" / "test" / "stego_zip"),
                          dst, prefix="si_z_", apply=apply, check_rgb=check_rgb)
    n4, s4  = link_batch(ds["lsb"][1],
                          dst, prefix="ds_",   apply=apply, check_rgb=check_rgb)
    totals["LSBTest"] = n1 + n2 + n3 + n4
    print(f"    {'LSBTest':<16}  n={n1+n2+n3+n4:>6}  skipped={s1+s2+s3+s4}  "
          f"← si_s_({n1}) + si_b_({n2}) + si_z_({n3}) + ds_({n4})")

    # LSBVal
    dst     = DATA / "val" / "LSBVal"
    n1, s1  = link_batch(list_images(SI_ROOT / "val" / "val" / "stego"),
                          dst, prefix="si_",  apply=apply, check_rgb=check_rgb)
    n2, s2  = link_batch(ds["lsb"][2],
                          dst, prefix="ds_",  apply=apply, check_rgb=check_rgb)
    totals["LSBVal"] = n1 + n2
    print(f"    {'LSBVal':<16}  n={n1+n2:>6}  skipped={s1+s2}  "
          f"← si_({n1}) + ds_({n2})")

    # ─────────────────────────────────────────────────────────────────────────
    # PVD
    # Source: Stego-pvd-dataset stegoTrain / stegoTest / stegoVal
    # Pre-split — use directly. No prefix needed.
    # ─────────────────────────────────────────────────────────────────────────
    print("\nPVD:")
    for split, src_folder, dst_name in [
        ("train", PVD_ROOT / "train" / "stegoTrain", "PVDTrain"),
        ("test",  PVD_ROOT / "test"  / "stegoTest",  "PVDTest"),
        ("val",   PVD_ROOT / "val"   / "stegoVal",   "PVDVal"),
    ]:
        files   = list_images(src_folder)
        dst     = DATA / split / dst_name
        n, skip = link_batch(files, dst, apply=apply, check_rgb=check_rgb)
        totals[dst_name] = n
        print(f"    {dst_name:<16}  n={n:>6}  skipped={skip}  "
              f"← PVD/stego{split.capitalize()}")

    # ─────────────────────────────────────────────────────────────────────────
    # SSB4
    # Source: Digital Steganography/ssb4/ — 80/10/10 split
    # ─────────────────────────────────────────────────────────────────────────
    print("\nSSB4:")
    for idx, (split, dst_name) in enumerate([
        ("train", "SSB4Train"), ("test", "SSB4Test"), ("val", "SSB4Val")
    ]):
        files   = ds["ssb4"][idx]
        dst     = DATA / split / dst_name
        n, skip = link_batch(files, dst, apply=apply, check_rgb=check_rgb)
        totals[dst_name] = n
        print(f"    {dst_name:<16}  n={n:>6}  skipped={skip}  "
              f"← DS/ssb4/{split}")

    # ─────────────────────────────────────────────────────────────────────────
    # SSBN
    # Source: Digital Steganography/ssbn/ — 80/10/10 split
    # ─────────────────────────────────────────────────────────────────────────
    print("\nSSBN:")
    for idx, (split, dst_name) in enumerate([
        ("train", "SSBNTrain"), ("test", "SSBNTest"), ("val", "SSBNVal")
    ]):
        files   = ds["ssbn"][idx]
        dst     = DATA / split / dst_name
        n, skip = link_batch(files, dst, apply=apply, check_rgb=check_rgb)
        totals[dst_name] = n
        print(f"    {dst_name:<16}  n={n:>6}  skipped={skip}  "
              f"← DS/ssbn/{split}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'─'*64}")
    print(f"  {'Directory':<20} {'Count':>8}   {'Split':>5}")
    print(f"{'─'*64}")
    order = [
        ("train", ["cleanTrain", "DCTTrain", "FFTTrain", "LSBTrain",
                   "PVDTrain", "SSB4Train", "SSBNTrain"]),
        ("test",  ["cleanTest",  "DCTTest",  "FFTTest",  "LSBTest",
                   "PVDTest",  "SSB4Test",  "SSBNTest"]),
        ("val",   ["cleanVal",   "DCTVal",   "FFTVal",   "LSBVal",
                   "PVDVal",  "SSB4Val",  "SSBNVal"]),
    ]
    grand_total = 0
    for split, names in order:
        for name in names:
            c = totals.get(name, 0)
            grand_total += c
            print(f"  data/{split}/{name:<16} {c:>8}")
        print()
    print(f"{'─'*64}")
    print(f"  {'GRAND TOTAL':<28} {grand_total:>8}")
    print(f"{'─'*64}\n")

    if not apply:
        print("  Dry-run complete. Run with --apply to create symlinks.\n")
    else:
        print("  Done. Symlinks created. Run --verify to confirm counts.\n")


def verify() -> None:
    """Count files in the organised structure and report missing directories."""

    print(f"\n{'='*64}")
    print(f"  organize_data.py  [VERIFY]")
    print(f"{'='*64}\n")

    structure = {
        "clean": [
            ("train", "cleanTrain"),
            ("test",  "cleanTest"),
            ("val",   "cleanVal"),
        ],
        "DCT": [
            ("train", "DCTTrain"),
            ("test",  "DCTTest"),
            ("val",   "DCTVal"),
        ],
        "FFT": [
            ("train", "FFTTrain"),
            ("test",  "FFTTest"),
            ("val",   "FFTVal"),
        ],
        "LSB": [
            ("train", "LSBTrain"),
            ("test",  "LSBTest"),
            ("val",   "LSBVal"),
        ],
        "PVD": [
            ("train", "PVDTrain"),
            ("test",  "PVDTest"),
            ("val",   "PVDVal"),
        ],
        "SSB4": [
            ("train", "SSB4Train"),
            ("test",  "SSB4Test"),
            ("val",   "SSB4Val"),
        ],
        "SSBN": [
            ("train", "SSBNTrain"),
            ("test",  "SSBNTest"),
            ("val",   "SSBNVal"),
        ],
    }

    print(f"  {'Class':<8} {'Train':>8} {'Test':>8} {'Val':>8}  Status")
    print(f"  {'─'*52}")

    grand_total = 0
    all_ok = True

    for cls, splits in structure.items():
        counts  = []
        missing = []
        for split, dir_name in splits:
            path = DATA / split / dir_name
            if path.exists():
                n = len(list_images(path))
                counts.append(n)
                grand_total += n
            else:
                counts.append(0)
                missing.append(dir_name)
                all_ok = False

        status = "MISSING: " + ", ".join(missing) if missing else "OK"
        print(f"  {cls:<8} {counts[0]:>8} {counts[1]:>8} {counts[2]:>8}  {status}")

    print(f"  {'─'*52}")
    print(f"  {'TOTAL':<8} {'':>8} {'':>8} {'':>8}  {grand_total} files\n")

    if all_ok:
        print("  All directories present.\n")
    else:
        print("  Some directories are missing. Run --apply first.\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--apply",
        action="store_true",
        help="Create symlinks on disk (skips non-RGB files)",
    )
    group.add_argument(
        "--verify",
        action="store_true",
        help="Count files in an already-organised structure",
    )
    args = parser.parse_args()

    if args.verify:
        verify()
    else:
        run(apply=args.apply)


if __name__ == "__main__":
    main()
