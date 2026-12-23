#
# test_unfiltered_plasmon.py
#
# The unfiltered model with the plasmon spectrum: Poisson weights per pixel in
# bins n = 0..3 and a remainder, each bin imaged at its own energy, defocus and
# defocus spread. The bins' weights sum to one, so the frame keeps every
# electron; with no optical depth it is the elastic image; with a large one the
# loss electrons, imaged out of focus, damp the fine detail.
#
import math

import numpy as np
import pytest
import yaml

import parakeet.inelastic as inel


def test_bins_are_poisson_and_sum_to_one():
    tau = 0.3
    bins = inel.plasmon_bins(tau)
    w = [float(b["weight"]) for b in bins]
    for n in range(4):
        assert w[n] == pytest.approx(math.exp(-tau) * tau**n / math.factorial(n))
        assert bins[n]["loss_eV"] == n * inel.ICE_PLASMON_ENERGY
        assert bins[n]["loss_fwhm_eV"] == pytest.approx(
            inel.ICE_PLASMON_FWHM * math.sqrt(n)
        )
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    # the remainder sits at the mean order of n > 3, so the mean loss is kept
    mean_n = sum(b["n"] * float(b["weight"]) for b in bins)
    assert mean_n == pytest.approx(tau, rel=1e-9)
    assert bins[-1]["n"] > 3


def test_bins_per_pixel():
    tau = np.array([[0.0, 0.2], [0.4, 1.5]])
    bins = inel.plasmon_bins(tau)
    total = sum(b["weight"] for b in bins)
    assert np.allclose(total, 1.0, atol=1e-12)
    assert bins[0]["weight"][0, 0] == 1.0
    assert np.allclose(bins[0]["weight"], np.exp(-tau))


def test_no_depth_is_one_bin():
    bins = inel.plasmon_bins(0.0)
    assert float(bins[0]["weight"]) == 1.0
    assert all(float(b["weight"]) == 0.0 for b in bins[1:])
    assert len(bins) == 4  # the empty remainder is dropped


def test_bad_depth_refused():
    with pytest.raises(ValueError):
        inel.plasmon_bins(-0.1)
    with pytest.raises(ValueError):
        inel.plasmon_bins(np.array([np.nan]))


# Rendering: needs MULTEM for the exit wave
multem = pytest.importorskip("multem")

from test_full_ctf import _exit_wave, _optics  # noqa: E402


def _with(config, **sim):
    config = yaml.safe_load(yaml.safe_dump(config))
    config["simulation"].update(sim)
    return config


def _high_power(img):
    f = np.abs(np.fft.fft2(img - img.mean())) ** 2
    qy, qx = np.meshgrid(
        np.fft.fftfreq(img.shape[0]), np.fft.fftfreq(img.shape[1]), indexing="ij"
    )
    return f[np.hypot(qy, qx) > 0.2].sum()


def test_no_depth_is_the_elastic_image(tmp_path):
    config = _exit_wave(tmp_path)
    base = _optics(tmp_path, config, "base")
    thin = _with(
        config,
        inelastic_model="unfiltered",
        unfiltered_spectrum="plasmon",
        ice_parameters={"inelastic_mfp_A": 1e12},
    )
    img = _optics(tmp_path, thin, "thin")
    assert np.allclose(img, base, rtol=1e-6, atol=1e-6)


def test_loss_keeps_electrons_and_damps_detail(tmp_path):
    config = _exit_wave(tmp_path)
    base = _optics(tmp_path, config, "base", c_c=2.7)
    # 100 A of sample over a 50 A mean free path: tau 2, most electrons lose energy
    thick = _with(
        config,
        inelastic_model="unfiltered",
        unfiltered_spectrum="plasmon",
        ice_parameters={"inelastic_mfp_A": 50.0},
    )
    img = _optics(tmp_path, thick, "thick", c_c=2.7)
    assert img.mean() == pytest.approx(base.mean(), rel=1e-3)
    assert _high_power(img) < _high_power(base)


def test_stated_spread_allowed_with_plasmon_only(tmp_path):
    config = _exit_wave(tmp_path)
    plasmon = _with(
        config,
        inelastic_model="unfiltered",
        unfiltered_spectrum="plasmon",
        ice_parameters={"inelastic_mfp_A": 2050.0},
    )
    img = _optics(tmp_path, plasmon, "given", defocus_spread_sigma=62.7)
    assert np.isfinite(img).all()
    landau = _with(config, inelastic_model="unfiltered")
    with pytest.raises(ValueError, match="defocus_spread_sigma"):
        _optics(tmp_path, landau, "landau", defocus_spread_sigma=62.7)


def test_field_part():
    from parakeet.simulate._optics import _field_part

    a = np.arange(36).reshape(6, 6)
    assert _field_part(a, 1).shape == (4, 4) and _field_part(a, 1)[0, 0] == 7
    assert _field_part(a, 0) is not None and _field_part(a, 0).shape == (6, 6)
    assert np.ndim(_field_part(0.5, 2)) == 0
