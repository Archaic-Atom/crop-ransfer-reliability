"""Torch-free EuroCropsML feature schema and date conversion helpers."""

from __future__ import annotations

import numpy as np


S2_BANDS = (
    "01",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "8A",
    "09",
    "10",
    "11",
    "12",
)
KEEP_BAND_INDICES = tuple(index for index, band in enumerate(S2_BANDS) if band != "10")
KEPT_S2_BANDS = tuple(S2_BANDS[index] for index in KEEP_BAND_INDICES)


def day_of_year_zero_based(dates: np.ndarray) -> np.ndarray:
    """Convert NumPy datetime64 values to zero-based day of year."""
    days = dates.astype("datetime64[D]")
    years = days.astype("datetime64[Y]")
    return (days - years).astype(np.int64)
