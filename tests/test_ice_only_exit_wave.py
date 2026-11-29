#
# test_ice_only_exit_wave.py
#
# A sample with no atoms and simulation.ice on must still get its GRF ice in
# the exit wave. It once did not: with nothing to slice, no exit-wave slices
# were computed and the result was a plane wave, with no warning.
#
import numpy as np
import pytest
import yaml

import parakeet.io
import parakeet.sample
import parakeet.simulate

multem = pytest.importorskip("multem")


def test_ice_only_exit_wave_has_ice(tmp_path):
    n, px, depth = 64, 1.0, 100.0
    field = n * px
    config = {
        "microscope": {
            "beam": {"energy": 300, "electrons_per_angstrom": 30.0},
            "detector": {"nx": n, "ny": n, "pixel_size": px},
        },
        "sample": {
            "box": [field, field, depth],
            "centre": [field / 2, field / 2, depth / 2],
            "shape": {
                "type": "cuboid",
                "cuboid": {"length_x": field, "length_y": field, "length_z": depth},
            },
        },
        "scan": {"mode": "still", "num_images": 1},
        "simulation": {"ice": True, "margin": 0, "padding": 8, "seed": 1},
        "multiprocessing": {"device": "cpu", "nproc": 1},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    sample = str(tmp_path / "sample.h5")
    exit_wave = str(tmp_path / "exit_wave.h5")
    parakeet.sample.new(str(path), sample)
    assert parakeet.sample.Sample(sample).number_of_atoms == 0
    parakeet.simulate.exit_wave(str(path), sample, exit_wave)
    psi = np.asarray(parakeet.io.open(exit_wave).data[0]).astype(np.complex128)
    # a plane wave has a constant phase; GRF ice gives ~0.1 rad
    assert np.angle(psi).std() > 1e-3
