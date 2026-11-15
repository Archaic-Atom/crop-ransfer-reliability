"""Stream selected NPZ members from preprocess.zip into a contiguous cache."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np

from eurocrops_reliability.schema import KEEP_BAND_INDICES, day_of_year_zero_based
from eurocrops_reliability.splits import load_split


def collect_files(split_paths: Iterable[str | Path]) -> set[str]:
    files: set[str] = set()
    for split_path in split_paths:
        split = load_split(split_path)
        files.update(item for values in split.values() for item in values)
    if not files:
        raise ValueError("No files were selected for packing")
    return files


def pack_archive(
    archive_path: str | Path,
    selected_files: set[str],
    output_dir: str | Path,
) -> dict[str, object]:
    """Pack selected S2 NPZ files without extracting the source archive."""
    archive_path = Path(archive_path)
    output_dir = Path(output_dir)
    building_dir = output_dir.with_name(output_dir.name + ".building")
    if output_dir.exists() or building_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing cache: {output_dir} or {building_dir}"
        )
    building_dir.mkdir(parents=True)

    index: dict[str, list[int]] = {}
    offset = 0
    found: set[str] = set()
    data_path = building_dir / "data.float32.bin"
    dates_path = building_dir / "dates.uint16.bin"

    try:
        with (
            zipfile.ZipFile(archive_path, "r") as archive,
            data_path.open("wb") as data_file,
            dates_path.open("wb") as dates_file,
        ):
            members = [
                info
                for info in archive.infolist()
                if not info.is_dir() and Path(info.filename).name in selected_files
            ]
            for number, info in enumerate(members, start=1):
                filename = Path(info.filename).name
                if filename in found:
                    raise ValueError(f"Duplicate archive member basename: {filename}")
                with archive.open(info, "r") as compressed:
                    with np.load(io.BytesIO(compressed.read()), allow_pickle=False) as npz:
                        data = np.asarray(npz["data"], dtype=np.float32)
                        dates = day_of_year_zero_based(np.asarray(npz["dates"]))
                if data.ndim != 2 or data.shape[1] != 13:
                    raise ValueError(f"Unexpected data shape {data.shape} for {filename}")
                if len(data) != len(dates):
                    raise ValueError(f"Data/date length mismatch for {filename}")

                normalized = np.ascontiguousarray(
                    data[:, KEEP_BAND_INDICES] * np.float32(1e-4),
                    dtype=np.float32,
                )
                compact_dates = np.ascontiguousarray(dates, dtype=np.uint16)
                data_file.write(normalized.tobytes(order="C"))
                dates_file.write(compact_dates.tobytes(order="C"))
                index[filename] = [offset, len(normalized)]
                offset += len(normalized)
                found.add(filename)
                if number % 10_000 == 0:
                    print(f"Packed {number}/{len(members)} files; {offset} timesteps.", flush=True)

        missing = sorted(selected_files - found)
        if missing:
            raise FileNotFoundError(
                f"Archive is missing {len(missing)} selected files; first entries: {missing[:5]}"
            )
        metadata: dict[str, object] = {
            "version": 1,
            "source_archive": archive_path.name,
            "num_files": len(index),
            "num_bands": 12,
            "total_timesteps": offset,
            "files": index,
        }
        (building_dir / "index.json").write_text(
            json.dumps(metadata, separators=(",", ":"), sort_keys=True),
            encoding="utf-8",
        )
        building_dir.rename(output_dir)
        return metadata
    except Exception:
        # An incomplete cache must never be mistaken for a valid one. Keep it
        # under the explicit .building suffix for diagnosis or manual cleanup.
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--split", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    selected = collect_files(args.split)
    metadata = pack_archive(args.archive, selected, args.output_dir)
    summary = {key: value for key, value in metadata.items() if key != "files"}
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
