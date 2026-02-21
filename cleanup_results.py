#!/usr/bin/env python3
"""
cleanup_results.py
~~~~~~~~~~~~~~~~~~
Safely delete old, unnecessary files from the `results` directory.

Features
--------
* Keep specified patterns (e.g. the latest video, the original latent, and the older test video)
* Delete MP4s, PTs, and PNGs that match the rules below
* `--dry`          – show what would be deleted, no actual removal
* `--confirm`      – ask before each deletion
* `--max-age N`    – only delete files older than N days (default 7)
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime, timedelta

import send2trash
from loguru import logger

# ----------------------------------------------------------------------
# 1️⃣  GLOBAL CONFIGURATION
# ----------------------------------------------------------------------
BASE_DIR = Path.cwd()
RESULTS_DIR = BASE_DIR / "results"

# Patterns of filenames we **never** delete (regexes)
KEEP_PATTERNS = [
    r"^final_lion_.*\.mp4$",   # the final, latest video
    r"^output_video\.pt$",     # the original latent used for the latest video
    r"^lion_output\.mp4$",     # the older test video you wanted to preserve
]

# ----------------------------------------------------------------------
# 2️⃣  HELPER UTILITIES
# ----------------------------------------------------------------------
def matches_any(patterns: list[str], name: str) -> bool:
    """Return True if *any* regex in `patterns` matches `name`."""
    import re

    return any(re.search(pat, name, flags=re.IGNORECASE) for pat in patterns)


def should_delete_mp4(p: Path) -> bool:
    """
    Return True if the MP4 should be deleted.
    We simply keep the age check in `list_files_to_remove`; this function is
    a placeholder in case you later want extra logic.
    """
    return True


def should_delete_pt(p: Path) -> bool:
    """
    Delete any .pt that is *not* the original latent or a test latent.
    """
    if "output_video" in p.name:
        return False        # keep the original latent
    if "lion_test" in p.name:
        return False        # keep test latents
    return True


def should_delete_png(p: Path) -> bool:
    """Delete PNGs that contain the string 'FIXED'."""
    return "FIXED" in p.name


# ----------------------------------------------------------------------
# 3️⃣  FILE‑DELETION LOGIC
# ----------------------------------------------------------------------
def list_files_to_remove(
    root: Path,
    keep_patterns: list[str],
    dry: bool = False,
    max_age_days: int = 7,
) -> list[Path]:
    """
    Return a list of file paths that match the delete‑criteria.

    * Skip anything that matches `keep_patterns`.
    * Skip anything newer than `max_age_days`.
    * Apply the per‑file‑type rules defined in the helper functions.
    """
    now = datetime.now()
    files_to_remove: list[Path] = []

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        # Skip protected files
        if matches_any(keep_patterns, p.name):
            continue

        # Age filter
        mtime = datetime.fromtimestamp(p.stat().st_mtime)
        if now - mtime < timedelta(days=max_age_days):
            continue

        # File‑type specific rules
        if p.suffix.lower() == ".mp4" and should_delete_mp4(p):
            files_to_remove.append(p)
        elif p.suffix.lower() == ".pt" and should_delete_pt(p):
            files_to_remove.append(p)
        elif p.suffix.lower() == ".png" and should_delete_png(p):
            files_to_remove.append(p)

    if dry:
        for f in files_to_remove:
            logger.info(f"[DRY] Would delete: {f}")

    return files_to_remove


def delete_files(files: list[Path]) -> None:
    """
    Move the given files to the Recycle Bin.
    """
    for f in files:
        try:
            send2trash.send2trash(str(f))
            logger.info(f"🗑️  Deleted → {f}")
        except Exception as exc:
            logger.error(f"❌ Could not delete {f}: {exc}")


# ----------------------------------------------------------------------
# 4️⃣  CLI / MAIN
# ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the results directory.")
    parser.add_argument(
        "--dry",
        action="store_true",
        help="Show what would be deleted, but do not actually delete anything.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Ask for confirmation before deleting each file.",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=7,
        help="Maximum age in days before a file is eligible for deletion.",
    )
    args = parser.parse_args()

    if not RESULTS_DIR.is_dir():
        logger.error(f"❌ Results directory not found: {RESULTS_DIR}")
        sys.exit(1)

    logger.info(f"🚀 Starting cleanup in {RESULTS_DIR}")

    files = list_files_to_remove(
        RESULTS_DIR,
        keep_patterns=KEEP_PATTERNS,
        dry=args.dry,
        max_age_days=args.max_age,
    )

    if not files:
        logger.success("✅ No files to delete – results directory is clean!")
        return

    logger.warning(f"⚠️  {len(files)} file(s) match deletion criteria.")

    if args.confirm:
        for f in files[:]:
            resp = input(f"Delete {f.name} (y/N)? ").lower()
            if resp != "y":
                files.remove(f)

    delete_files(files)
    logger.success("✅ Cleanup complete!")


if __name__ == "__main__":
    main()
