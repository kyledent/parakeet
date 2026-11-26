#
# tests/test_export_angles.py
#
"""
`parakeet.export --sort angle` and `--rotation_range` select and order the
images by the tilt angle in the file's header.

Each image is filled with its own index, so the exported data show which
input image went where.
"""
import numpy as np
import pytest

import parakeet.command_line
import parakeet.io

# A dose-symmetric acquisition order, so file order differs from angle order
ANGLES = [0.0, 3.0, -3.0, 6.0, -6.0, 9.0]


@pytest.fixture
def tilt_series(tmp_path):
    filename = str(tmp_path / "input.h5")
    writer = parakeet.io.new(filename, shape=(len(ANGLES), 4, 4), dtype="float32")
    for i, angle in enumerate(ANGLES):
        writer.data[i, :, :] = i
        writer.header[i]["tilt_alpha"] = angle
    writer.update()
    del writer
    return filename


def exported(filename):
    reader = parakeet.io.open(filename)
    order = [int(np.real(reader.data[j, 0, 0])) for j in range(reader.shape[0])]
    return order, list(np.asarray(reader.header.angle))


def test_export_sort_angle(tilt_series, tmp_path):
    output = str(tmp_path / "sorted.h5")
    parakeet.command_line.export([tilt_series, "-o", output, "--sort", "angle"])
    order, angles = exported(output)
    assert angles == sorted(ANGLES)
    assert order == [4, 2, 0, 1, 3, 5]


def test_export_rotation_range(tilt_series, tmp_path):
    output = str(tmp_path / "range.h5")
    parakeet.command_line.export(
        [tilt_series, "-o", output, "--rotation_range=-4,4;8,10"]
    )
    order, angles = exported(output)
    assert order == [0, 1, 2, 5]
    assert angles == [0.0, 3.0, -3.0, 9.0]


def test_export_rotation_range_then_sort(tilt_series, tmp_path):
    # The sort key must index by image number, not by position in the
    # selection: with a subset selected the two differ
    output = str(tmp_path / "range_sorted.h5")
    parakeet.command_line.export(
        [
            tilt_series,
            "-o",
            output,
            "--rotation_range=-7,1",
            "--sort",
            "angle",
        ]
    )
    order, angles = exported(output)
    assert order == [4, 2, 0]
    assert angles == [-6.0, -3.0, 0.0]
