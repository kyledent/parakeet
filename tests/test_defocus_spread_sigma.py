#
# test_defocus_spread_sigma.py
#
# lens.defocus_spread_sigma states the total defocus spread (A, standard
# deviation) in place of the one derived from Cc, the energy spread and the
# stabilities. Unset, nothing changes; set to the derived value, the image is
# the same; set larger, high frequencies are damped more; the energy-binned
# inelastic models refuse it.
#
import numpy as np
import pytest
import yaml

import parakeet.config
import parakeet.lens
import parakeet.microscope
import parakeet.simulate

multem = pytest.importorskip("multem")

from parakeet.simulate.engine import defocus_spread, defocus_spread_sigma  # noqa: E402

from test_full_ctf import _exit_wave, _optics  # noqa: E402


def test_config_default_and_lens():
    assert parakeet.config.Lens().defocus_spread_sigma is None
    lens = parakeet.lens.new(parakeet.config.Lens(defocus_spread_sigma=62.7))
    assert lens.defocus_spread_sigma == 62.7
    with pytest.raises(ValueError):
        parakeet.config.Lens(defocus_spread_sigma=-1.0)


def test_derived_unless_given():
    microscope = parakeet.microscope.new(parakeet.config.Microscope())
    derived = multem.iehwgd_to_sigma(
        defocus_spread(
            microscope.lens.c_c * 1e7,
            microscope.beam.energy_spread,
            microscope.lens.current_spread,
            microscope.beam.acceleration_voltage_spread,
        )
    )
    assert defocus_spread_sigma(microscope) == derived
    microscope.lens.defocus_spread_sigma = 99.6
    assert defocus_spread_sigma(microscope) == 99.6


def test_image_same_when_given_the_derived_value(tmp_path):
    config = _exit_wave(tmp_path)
    microscope = parakeet.microscope.new(
        parakeet.config.Microscope(**config["microscope"])
    )
    derived = float(defocus_spread_sigma(microscope))
    base = _optics(tmp_path, config, "base")
    same = _optics(tmp_path, config, "same", defocus_spread_sigma=derived)
    assert np.array_equal(base, same)
    wide = _optics(tmp_path, config, "wide", defocus_spread_sigma=200.0)
    assert not np.array_equal(base, wide)

    # a larger spread damps the image's high-frequency power
    def high_power(img):
        f = np.abs(np.fft.fft2(img - img.mean())) ** 2
        q = np.hypot(
            *np.meshgrid(
                np.fft.fftfreq(img.shape[0]),
                np.fft.fftfreq(img.shape[1]),
                indexing="ij",
            )
        )
        return f[q > 0.3].sum()

    assert high_power(wide) < high_power(base)


def test_binned_models_refuse(tmp_path):
    config = _exit_wave(tmp_path)
    config = yaml.safe_load(yaml.safe_dump(config))
    config["simulation"]["inelastic_model"] = "unfiltered"
    with pytest.raises(ValueError, match="defocus_spread_sigma"):
        _optics(tmp_path, config, "unf", defocus_spread_sigma=62.7)
