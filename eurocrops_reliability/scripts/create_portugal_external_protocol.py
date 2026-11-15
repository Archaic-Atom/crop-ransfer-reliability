"""Create a pre-registered Latvia-to-Portugal external target protocol."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from eurocrops_reliability.external_protocol import select_region_class_protocol
from eurocrops_reliability.splits import (
    class_id,
    create_spatial_folds,
    flatten_unique,
    load_split,
    write_spatial_folds,
)


ARCHIVE_PATTERN = re.compile(
    r"(?:^|/)preprocess/(?P<region>PT[^_]+)_[^_]+_(?P<class_id>\d+)\.npz$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-regions", type=int, default=5)
    parser.add_argument("--min-region-samples", type=int, default=1_000)
    parser.add_argument("--min-class-samples-per-region", type=int, default=10)
    parser.add_argument("--min-parent-regions", type=int, default=3)
    parser.add_argument("--ratios", type=float, nargs="+", default=(0.01, 0.05, 0.10))
    parser.add_argument("--seed", type=int, default=20260826)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(
        item.name != ".gitkeep" for item in args.output_dir.iterdir()
    ):
        raise SystemExit(f"refusing to overwrite existing output: {args.output_dir}")
    source = load_split(args.source_split)
    source_classes = {class_id(item) for item in flatten_unique(source)}

    counts_by_region: dict[str, Counter[int]] = defaultdict(Counter)
    files_by_region_class: dict[tuple[str, int], list[str]] = defaultdict(list)
    with zipfile.ZipFile(args.archive) as archive:
        for name in archive.namelist():
            match = ARCHIVE_PATTERN.match(name)
            if match is None:
                continue
            region = match.group("region")
            label = int(match.group("class_id"))
            counts_by_region[region][label] += 1
            files_by_region_class[(region, label)].append(Path(name).name)

    candidate_counts = {
        region: counts
        for region, counts in counts_by_region.items()
        if sum(counts.values()) >= args.min_region_samples
    }
    selection = select_region_class_protocol(
        candidate_counts,
        source_classes,
        num_regions=args.num_regions,
        min_class_samples_per_region=args.min_class_samples_per_region,
        min_parent_regions=args.min_parent_regions,
    )
    selected = selection["selected"]
    selected_regions = set(selected["regions"])
    selected_classes = set(selected["eligible_classes"])
    target_files = sorted(
        filename
        for (region, label), filenames in files_by_region_class.items()
        if region in selected_regions and label in selected_classes
        for filename in filenames
    )
    folds, manifest = create_spatial_folds(
        {"all": target_files},
        ratios=args.ratios,
        seed=args.seed,
        closed_set=True,
    )
    manifest.update(
        {
            "external_target": "Portugal",
            "source_domain": "Latvia 2021",
            "archive": str(args.archive),
            "source_split": str(args.source_split),
            "selection": selection,
            "min_region_samples": args.min_region_samples,
            "min_class_samples_per_region": args.min_class_samples_per_region,
            "min_parent_regions": args.min_parent_regions,
            "protocol_locked_before_model_evaluation": True,
        }
    )
    write_spatial_folds(folds, manifest, args.output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
