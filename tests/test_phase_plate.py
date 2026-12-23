#
# test_phase_plate.py
#
# The phase plate's mask and the config path to it. The config states the phase in degrees; the microscope holds it
# in radians; the mask leaves the unscattered beam alone and shifts the scattered wave by the stated phase. A
# positive potential, invisible at focus without a plate, is dark at focus with a +90 degree plate.
#
import numpy as np
import pytest
import yaml

import parakeet.config
import parakeet.microscope
from parakeet.simulate.phase_plate import (
    compute_phase_shift,
    compute_phase_shift_for_freq,
)


def test_mask_phase_and_modulus():
    phi = np.radians(72.0)
    k = np.array([0.0, 0.05, 0.5])
    m = compute_phase_shift_for_freq(k, phi, 0.005)
    assert np.allclose(np.abs(m), 1.0)
    assert np.angle(m[0]) == pytest.approx(0.0, abs=1e-12)  # the unscattered beam
    assert np.angle(m[2]) == pytest.approx(phi, rel=1e-9)  # far beyond the spot
    # on the grid: zero frequency at index (0, 0) after the ifftshift
    g = compute_phase_shift((64, 64), 1.0, phi, 0.005)
    assert np.angle(g[0, 0]) == pytest.approx(0.0, abs=1e-12)
    assert np.angle(g[0, 32]) == pytest.approx(phi, rel=1e-6)


def test_config_degrees_reach_the_microscope_as_radians():
    cfg = parakeet.config.Microscope(
        phase_plate={"use": True, "phase_shift": 90.0, "radius": 0.005}
    )
    m = parakeet.microscope.new(cfg)
    assert m.phase_plate.use is True
    assert m.phase_plate.phase_shift == pytest.approx(np.pi / 2)
    assert m.phase_plate.radius == 0.005


multem = pytest.importorskip("multem")

import parakeet.io  # noqa: E402
import parakeet.simulate  # noqa: E402

from test_full_ctf import _exit_wave  # noqa: E402


def _optics_with(tmp_path, config, name, plate):
    config = yaml.safe_load(yaml.safe_dump(config))
    config["microscope"]["lens"]["c_10"] = 0.0
    config["microscope"]["phase_plate"] = {
        "use": plate,
        "phase_shift": 90.0,
        "radius": 0.005,
    }
    path = tmp_path / ("config_%s.yaml" % name)
    path.write_text(yaml.safe_dump(config))
    out = str(tmp_path / ("optics_%s.h5" % name))
    parakeet.simulate.optics(str(path), str(tmp_path / "exit_wave.h5"), out)
    return np.asarray(parakeet.io.open(out).data[0]).astype(np.float64)


def test_a_positive_potential_is_dark_at_focus_with_the_plate(tmp_path):
    config = _exit_wave(tmp_path)
    plain = _optics_with(tmp_path, config, "plain", False)
    plate = _optics_with(tmp_path, config, "plate", True)
    # the atoms of the fixture lie at 8..56 A in x and y, 1 A pixels: their projected positions
    pdb = (tmp_path / "atoms.pdb").read_text().splitlines()
    xy = np.array(
        [[float(l[30:38]), float(l[38:46])] for l in pdb if l.startswith("HETATM")]
    )
    i, j = xy[:, 1].astype(int), xy[:, 0].astype(int)
    at_atoms = lambda img: img[i, j].mean() / img.mean() - 1.0
    assert at_atoms(plate) < -0.01  # dark where the potential is
    # without the plate the atoms are not dark at focus (Cs and second-order terms make them faintly bright): the
    # plate turns them dark, by more than a per cent of the mean
    assert at_atoms(plain) > 0
    assert at_atoms(plate) - at_atoms(plain) < -0.01
