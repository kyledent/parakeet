#
# test_full_ctf.py
#
# The optics stage's fast CTF evaluates defocus and Cs only. Any other lens
# aberration (astigmatism, axial coma, ...) must take the CTF from MULTEM
# instead, which applies them all; before that fallback they were silently
# dropped.
#
import numpy as np
import pytest
import yaml

import parakeet.config
import parakeet.io
import parakeet.sample
import parakeet.simulate
import parakeet.simulate._optics as optics_module
from parakeet.simulate._optics import needs_full_ctf

multem = pytest.importorskip("multem")


def test_needs_full_ctf():
    lens = parakeet.config.Lens()
    assert needs_full_ctf(lens) == []
    lens = parakeet.config.Lens(c_12=50.0, c_21=1000.0)
    assert needs_full_ctf(lens) == ["c_12", "c_21"]
    # defocus and Cs alone stay on the fast path
    assert needs_full_ctf(parakeet.config.Lens(c_10=-5000.0, c_30=0.0)) == []


def _exit_wave(tmp_path):
    n, px = 64, 1.0
    field = n * px
    rng = np.random.default_rng(3)
    xyz = rng.uniform([8, 8, 40], [field - 8, field - 8, 60], size=(60, 3))
    lines = [
        "HETATM%5d  C   UNK A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n"
        % (i + 1, i + 1, x, y, z)
        for i, (x, y, z) in enumerate(xyz)
    ]
    (tmp_path / "atoms.pdb").write_text("".join(lines) + "END\n")
    config = {
        "microscope": {
            "beam": {"energy": 300, "electrons_per_angstrom": 30.0},
            "lens": {"c_10": -10000.0},
            "detector": {"nx": n, "ny": n, "pixel_size": px},
        },
        "sample": {
            "coords": {"filename": str(tmp_path / "atoms.pdb"), "recentre": False},
            "box": [field, field, 100.0],
            "centre": [field / 2, field / 2, 50.0],
            "shape": {
                "type": "cuboid",
                "cuboid": {"length_x": field, "length_y": field, "length_z": 100.0},
            },
        },
        "scan": {"mode": "still", "num_images": 1},
        "simulation": {"ice": False, "margin": 0, "padding": 8},
        "multiprocessing": {"device": "cpu", "nproc": 1},
        # float32 images: the default float16 has a step of ~1e-3 at intensity 1,
        # coarser than the agreement being tested
        "output": {"dtype": "float32"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    sample = str(tmp_path / "sample.h5")
    parakeet.sample.new(str(path), sample)
    parakeet.simulate.exit_wave(str(path), sample, str(tmp_path / "exit_wave.h5"))
    return config


def _optics(tmp_path, config, name, **lens):
    config = yaml.safe_load(yaml.safe_dump(config))
    config["microscope"]["lens"].update(lens)
    path = tmp_path / ("config_%s.yaml" % name)
    path.write_text(yaml.safe_dump(config))
    out = str(tmp_path / ("optics_%s.h5" % name))
    parakeet.simulate.optics(str(path), str(tmp_path / "exit_wave.h5"), out)
    return np.asarray(parakeet.io.open(out).data[0]).astype(np.float64)


def test_multem_fallback_matches_the_fast_ctf(tmp_path, monkeypatch):
    # with defocus and Cs only both paths are valid; forcing the MULTEM one
    # must give the same image, to the fast CTF's documented agreement with
    # MULTEM (~1e-4 of the CTF: its envelopes are applied uncoupled)
    config = _exit_wave(tmp_path)
    fast = _optics(tmp_path, config, "fast")
    monkeypatch.setattr(optics_module, "needs_full_ctf", lambda lens: ["forced"])
    full = _optics(tmp_path, config, "full")
    assert np.max(np.abs(fast - fast.mean())) > 1e-3  # there is contrast to compare
    assert np.max(np.abs(full - fast)) < 5e-4


@pytest.mark.parametrize(
    "aberration", [{"c_12": 300.0, "phi_12": 0.3}, {"c_21": 50000.0, "phi_21": 0.7}]
)
def test_astigmatism_and_coma_change_the_image(tmp_path, aberration):
    config = _exit_wave(tmp_path)
    plain = _optics(tmp_path, config, "plain")
    aberrated = _optics(tmp_path, config, "aberrated", **aberration)
    change = np.sqrt(np.mean((aberrated - plain) ** 2))
    assert change > 0.05 * plain.std()
