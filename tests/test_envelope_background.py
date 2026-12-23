#
# test_envelope_background.py
#
# The coherence envelopes multiply the wave's spectrum, which removes intensity;
# the partial-coherence average they stand for (over defocus and illumination
# angle) conserves it. simulation.envelope_background returns what they remove
# as a uniform background, so an image keeps the electrons the aperture passes.
#
import numpy as np
import pytest
import yaml

import parakeet.io
import parakeet.sample
import parakeet.simulate

multem = pytest.importorskip("multem")

N, PX = 64, 1.0


def _exit_wave(tmp_path, lo=8.0, hi=N * PX - 8.0, c_10=-10000.0, n_atoms=1500):
    field = N * PX
    rng = np.random.default_rng(5)
    xyz = rng.uniform([lo, lo, 40], [hi, hi, 60], size=(n_atoms, 3))
    lines = [
        "HETATM%5d  C   UNK A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n"
        % (i + 1, i + 1, x, y, z)
        for i, (x, y, z) in enumerate(xyz)
    ]
    (tmp_path / "atoms.pdb").write_text("".join(lines) + "END\n")
    config = {
        "microscope": {
            "beam": {
                "energy": 100,
                "electrons_per_angstrom": 30.0,
                "illumination_semiangle": 0.1,
            },
            # a wide defocus spread, so the envelopes take a clear share
            "lens": {"c_10": c_10, "defocus_spread_sigma": 150.0},
            "detector": {"nx": N, "ny": N, "pixel_size": PX},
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
        "output": {"dtype": "float32"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    sample = str(tmp_path / "sample.h5")
    parakeet.sample.new(str(path), sample)
    parakeet.simulate.exit_wave(str(path), sample, str(tmp_path / "exit_wave.h5"))
    psi = np.asarray(parakeet.io.open(str(tmp_path / "exit_wave.h5")).data[0])
    assert psi.shape == (N, N)
    return config, psi.astype(np.complex128)


def _image(tmp_path, config, name, background, aperture=None):
    config = yaml.safe_load(yaml.safe_dump(config))
    config["simulation"]["envelope_background"] = background
    if aperture is not None:
        config["microscope"]["objective_aperture_cutoff_freq"] = aperture
    path = tmp_path / ("config_%s.yaml" % name)
    path.write_text(yaml.safe_dump(config))
    out = str(tmp_path / ("optics_%s.h5" % name))
    parakeet.simulate.optics(str(path), str(tmp_path / "exit_wave.h5"), out)
    return np.asarray(parakeet.io.open(out).data[0]).astype(np.float64)


def _passed_mean(psi, cutoff):
    """The mean intensity a coherent image keeps with no envelopes: |psi|^2's
    mean, less what the aperture stops"""
    f = np.fft.fft2(psi)
    q = np.hypot(*np.meshgrid(np.fft.fftfreq(N, PX), np.fft.fftfreq(N, PX)))
    f = f * (q < 0.5 / PX)  # the CTF's band limit at the Nyquist
    if cutoff is not None:
        f = f * (q < cutoff)
    return float(np.sum(np.abs(f) ** 2)) / f.size**2


@pytest.mark.parametrize("aperture", [None, 0.25])
def test_envelope_background_keeps_the_passed_intensity(tmp_path, aperture):
    config, psi = _exit_wave(tmp_path)
    tag = "ap" if aperture else "open"
    without = _image(tmp_path, config, tag + "_off", None, aperture)
    uniform = _image(tmp_path, config, tag + "_uni", "uniform", aperture)
    local = _image(tmp_path, config, tag + "_loc", "local", aperture)
    target = _passed_mean(psi, aperture)
    lost = target - without.mean()
    # the envelopes do take intensity in this set-up, or the test proves nothing
    assert lost > 3e-4 * target
    # either form gives back the passed intensity in the mean
    assert uniform.mean() == pytest.approx(target, rel=2e-5)
    assert local.mean() == pytest.approx(target, rel=2e-5)
    # uniform adds a constant: the image's structure is unchanged
    np.testing.assert_allclose(uniform - without, lost, rtol=1e-3, atol=1e-6)
    # local returns it with structure, not as a constant
    assert (local - without).std() > 0.05 * lost


def test_local_background_stays_near_the_scatterers(tmp_path):
    """A compact cluster of atoms in an empty field: the local form puts most of
    what the envelopes took within the defocus spread's reach of the cluster,
    where the uniform form spreads it over the whole field"""
    # atoms within 26..38 px; at 1000 A of defocus a component at 0.3 1/A is
    # displaced about 11 A, so its share returns well inside 16 px of the centre
    config, psi = _exit_wave(tmp_path, lo=26.0, hi=38.0, c_10=-1000.0, n_atoms=120)
    without = _image(tmp_path, config, "c_off", None)
    local = _image(tmp_path, config, "c_loc", "local")
    extra = local - without
    yy, xx = np.mgrid[0:N, 0:N]
    near = np.hypot(yy - N / 2, xx - N / 2) < N / 4
    share_near = extra[near].sum() / extra.sum()
    # uniform would put near.mean() (about 0.2) there
    assert share_near > 2 * near.mean()


def test_no_envelopes_no_background(tmp_path):
    config, psi = _exit_wave(tmp_path)
    config["microscope"]["lens"]["defocus_spread_sigma"] = 0.0
    config["microscope"]["beam"]["illumination_semiangle"] = 0.0
    config["microscope"]["beam"]["energy_spread"] = 0.0
    config["microscope"]["beam"]["acceleration_voltage_spread"] = 0.0
    config["microscope"]["lens"]["current_spread"] = 0.0
    without = _image(tmp_path, config, "coh_off", None)
    for form in ("uniform", "local"):
        with_bg = _image(tmp_path, config, "coh_" + form, form)
        np.testing.assert_allclose(with_bg, without, rtol=0, atol=1e-6)
        assert with_bg.mean() == pytest.approx(_passed_mean(psi, None), rel=2e-5)
