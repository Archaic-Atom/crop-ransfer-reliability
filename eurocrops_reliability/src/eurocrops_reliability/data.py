"""Minimal EuroCropsML NPZ loader with no eurocropsml package dependency."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from eurocrops_reliability.schema import (
    KEEP_BAND_INDICES,
    KEPT_S2_BANDS,
    S2_BANDS,
    day_of_year_zero_based,
)
from eurocrops_reliability.splits import class_id


@dataclass(frozen=True)
class EuroCropsSample:
    data: torch.Tensor
    dates: torch.Tensor
    target: torch.Tensor
    filename: str
    ndvi: torch.Tensor


def make_class_mapping(files: Sequence[str]) -> dict[int, int]:
    """Create a deterministic contiguous class mapping."""
    return {label: index for index, label in enumerate(sorted({class_id(item) for item in files}))}


class EuroCropsNPZDataset(Dataset[EuroCropsSample]):
    """Read preprocessed Sentinel-2 parcel time series directly from NPZ files."""

    def __init__(
        self,
        data_root: str | Path,
        files: Sequence[str],
        class_to_index: Mapping[int, int],
    ) -> None:
        self.data_root = Path(data_root)
        self.files = list(files)
        self.class_to_index = dict(class_to_index)
        unknown = sorted({class_id(item) for item in self.files} - set(self.class_to_index))
        if unknown:
            raise ValueError(f"Split contains classes absent from mapping: {unknown}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> EuroCropsSample:
        filename = self.files[index]
        path = self.data_root / filename
        if not path.is_file():
            raise FileNotFoundError(path)

        with np.load(path, allow_pickle=False) as archive:
            data = np.asarray(archive["data"], dtype=np.float32)
            dates = np.asarray(archive["dates"])

        if data.ndim != 2 or data.shape[1] != len(S2_BANDS):
            raise ValueError(f"Unexpected data shape {data.shape} in {path}")
        if len(data) != len(dates):
            raise ValueError(f"Data/date length mismatch in {path}")

        # Match the official loader: remove Sentinel-2 band 10 and scale L1C
        # reflectances from approximately [0, 10000] to [0, 1].
        data = data[:, KEEP_BAND_INDICES] * np.float32(1e-4)
        doy = day_of_year_zero_based(dates)

        red = data[:, KEPT_S2_BANDS.index("04")]
        nir = data[:, KEPT_S2_BANDS.index("08")]
        ndvi = (nir - red) / np.clip(nir + red, 1e-6, None)

        target = self.class_to_index[class_id(filename)]
        return EuroCropsSample(
            data=torch.from_numpy(data),
            dates=torch.from_numpy(doy),
            target=torch.tensor(target, dtype=torch.long),
            filename=filename,
            ndvi=torch.from_numpy(ndvi.astype(np.float32)),
        )


class PackedEuroCropsDataset(Dataset[EuroCropsSample]):
    """Read time series from the contiguous cache produced by ``packing.py``."""

    def __init__(
        self,
        packed_root: str | Path,
        files: Sequence[str],
        class_to_index: Mapping[int, int],
    ) -> None:
        self.packed_root = Path(packed_root)
        metadata = json.loads((self.packed_root / "index.json").read_text(encoding="utf-8"))
        if metadata.get("version") != 1:
            raise ValueError(f"Unsupported packed-cache version: {metadata.get('version')}")
        self.total_timesteps = int(metadata["total_timesteps"])
        self.num_bands = int(metadata["num_bands"])
        self.index = {
            name: (int(location[0]), int(location[1]))
            for name, location in metadata["files"].items()
        }
        self.files = list(files)
        missing = sorted(set(self.files) - set(self.index))
        if missing:
            preview = missing[:5]
            raise FileNotFoundError(f"{len(missing)} split files absent from packed cache: {preview}")
        self.class_to_index = dict(class_to_index)
        unknown = sorted({class_id(item) for item in self.files} - set(self.class_to_index))
        if unknown:
            raise ValueError(f"Split contains classes absent from mapping: {unknown}")
        self._data: np.memmap | None = None
        self._dates: np.memmap | None = None

    def _open_memmaps(self) -> None:
        if self._data is None:
            self._data = np.memmap(
                self.packed_root / "data.float32.bin",
                mode="r",
                dtype=np.float32,
                shape=(self.total_timesteps, self.num_bands),
            )
            self._dates = np.memmap(
                self.packed_root / "dates.uint16.bin",
                mode="r",
                dtype=np.uint16,
                shape=(self.total_timesteps,),
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> EuroCropsSample:
        self._open_memmaps()
        filename = self.files[index]
        offset, length = self.index[filename]
        data_mmap = self._data
        dates_mmap = self._dates
        if data_mmap is None or dates_mmap is None:
            raise RuntimeError("Packed cache failed to open")
        data = np.array(data_mmap[offset : offset + length], copy=True)
        dates = np.array(dates_mmap[offset : offset + length], dtype=np.int64, copy=True)
        red = data[:, KEPT_S2_BANDS.index("04")]
        nir = data[:, KEPT_S2_BANDS.index("08")]
        ndvi = (nir - red) / np.clip(nir + red, 1e-6, None)
        target = self.class_to_index[class_id(filename)]
        return EuroCropsSample(
            data=torch.from_numpy(data),
            dates=torch.from_numpy(dates),
            target=torch.tensor(target, dtype=torch.long),
            filename=filename,
            ndvi=torch.from_numpy(ndvi.astype(np.float32)),
        )


def collate_variable_length(samples: Sequence[EuroCropsSample]) -> dict[str, object]:
    """Pad variable-length time series and produce a Transformer padding mask."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    max_length = max(len(sample.dates) for sample in samples)
    batch_size = len(samples)
    bands = samples[0].data.shape[1]

    data = torch.zeros((batch_size, max_length, bands), dtype=torch.float32)
    dates = torch.zeros((batch_size, max_length), dtype=torch.long)
    ndvi = torch.zeros((batch_size, max_length), dtype=torch.float32)
    padding_mask = torch.ones((batch_size, max_length), dtype=torch.bool)
    targets = torch.empty(batch_size, dtype=torch.long)
    filenames: list[str] = []

    for index, sample in enumerate(samples):
        length = len(sample.dates)
        data[index, :length] = sample.data
        dates[index, :length] = sample.dates
        ndvi[index, :length] = sample.ndvi
        padding_mask[index, :length] = False
        targets[index] = sample.target
        filenames.append(sample.filename)

    return {
        "data": data,
        "dates": dates,
        "ndvi": ndvi,
        "padding_mask": padding_mask,
        "targets": targets,
        "filenames": filenames,
    }
