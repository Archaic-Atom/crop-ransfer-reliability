import io
import json
import zipfile

import numpy as np

from eurocrops_reliability.packing import pack_archive


def npz_bytes(data: np.ndarray, dates: np.ndarray) -> bytes:
    payload = io.BytesIO()
    np.savez(payload, data=data, dates=dates)
    return payload.getvalue()


def test_pack_archive_streams_selected_members(tmp_path) -> None:
    archive_path = tmp_path / "preprocess.zip"
    first_name = "EE001_1_10.npz"
    second_name = "EE004_2_20.npz"
    ignored_name = "EE008_3_30.npz"
    first = np.arange(3 * 13, dtype=np.float32).reshape(3, 13)
    second = np.full((2, 13), 2_000, dtype=np.float32)
    dates = np.array(["2020-01-01", "2020-02-01", "2020-12-31"], dtype="datetime64[D]")

    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"preprocess/{first_name}", npz_bytes(first, dates))
        archive.writestr(
            f"preprocess/{second_name}", npz_bytes(second, dates[:2])
        )
        archive.writestr(
            f"preprocess/{ignored_name}", npz_bytes(second, dates[:2])
        )

    output_dir = tmp_path / "packed"
    metadata = pack_archive(
        archive_path,
        {first_name, second_name},
        output_dir,
    )

    assert metadata["num_files"] == 2
    assert metadata["num_bands"] == 12
    assert metadata["total_timesteps"] == 5
    on_disk = json.loads((output_dir / "index.json").read_text(encoding="utf-8"))
    assert set(on_disk["files"]) == {first_name, second_name}

    packed_data = np.fromfile(output_dir / "data.float32.bin", dtype=np.float32)
    packed_data = packed_data.reshape(5, 12)
    expected_first = np.delete(first, 10, axis=1) * np.float32(1e-4)
    np.testing.assert_allclose(packed_data[:3], expected_first)
    np.testing.assert_allclose(packed_data[3:], np.full((2, 12), 0.2, dtype=np.float32))

    packed_dates = np.fromfile(output_dir / "dates.uint16.bin", dtype=np.uint16)
    np.testing.assert_array_equal(packed_dates, np.array([0, 31, 365, 0, 31]))
