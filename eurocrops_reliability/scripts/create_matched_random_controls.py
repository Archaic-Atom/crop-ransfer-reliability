"""Create parcel-random controls exactly matched to locked spatial cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eurocrops_reliability.splits import (
    Split,
    create_matched_random_controls,
    load_split,
    write_spatial_folds,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260826)
    return parser.parse_args()


def load_spatial_matrix(root: Path) -> dict[str, dict[str, Split]]:
    """Load every fold/ratio JSON file from a locked spatial artifact."""
    folds: dict[str, dict[str, Split]] = {}
    for fold_dir in sorted(root.glob("fold-*")):
        if not fold_dir.is_dir():
            continue
        ratio_splits = {
            ratio_file.stem: load_split(ratio_file)
            for ratio_file in sorted(fold_dir.glob("ratio-*.json"))
        }
        if ratio_splits:
            folds[fold_dir.name] = ratio_splits
    if not folds:
        raise SystemExit(f"No fold/ratio split files found under {root}")
    return folds


def main() -> None:
    args = parse_args()
    spatial = load_spatial_matrix(args.spatial_root)
    controls, manifest = create_matched_random_controls(spatial, seed=args.seed)
    write_spatial_folds(controls, manifest, args.output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
