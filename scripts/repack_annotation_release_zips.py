#!/usr/bin/env python3
"""Recreate annotation release zip archives without duplicate entries."""

from __future__ import annotations

import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    (
        ROOT / "outputs" / "cross_modal_annotation_package_20260525",
        ROOT / "outputs" / "cross_modal_annotation_package_20260525.zip",
    ),
    (
        ROOT / "outputs" / "annotation_release_complete_20260525",
        ROOT / "outputs" / "annotation_release_complete_20260525.zip",
    ),
]


def zip_dir(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(ROOT))


def main() -> None:
    for src, dst in TARGETS:
        zip_dir(src, dst)
        print(f"{dst}: {dst.stat().st_size / (1024 * 1024):.1f} MB")


if __name__ == "__main__":
    main()
