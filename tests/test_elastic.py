#
# Copyright (C) 2026 Diamond Light Source and Rosalind Franklin Institute
#
# This code is distributed under the GPLv3 license, a copy of
# which is included in the root directory of this package.
#
"""The elastic scattering a band-limited grid cannot hold (parakeet.elastic)"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet.config
import parakeet.elastic as E
import parakeet.inelastic

KV = 300.0
DX = 1.5
QN = E.grid_q(DX)
WATER = E.water_number_density(0.94)


def quad(element, q_lo, q_hi, model, weight=None, n=200001):
    """dsigma integrated by the trapezoid rule on a fine grid (A^2)"""
    q = np.linspace(q_lo, q_hi, n)
    lam, g = E.wavelength(KV), E.gamma(KV)
    f = E._dsigma_dq(element, lam, g, q, model)
    if weight is not None:
        f = f * weight(q)
    return float(np.trapezoid(f, q) if hasattr(np, "trapezoid") else np.trapz(f, q))


@pytest.mark.parametrize("model", E.MODELS)
@pytest.mark.parametrize("element", ["H", "C", "O", "Au"])
def test_the_closed_form_is_the_integral(element, model):
    for lo, hi in [(0.0, 0.2), (QN, 0.6), (0.1, 3.0)]:
        assert E.cross_section(element, KV, lo, hi, model) == pytest.approx(
            quad(element, lo, hi, model), rel=1e-6
        )


@pytest.mark.parametrize("model", E.MODELS)
def test_limits_and_monotonicity(model):
    assert E.cross_section("O", KV, 0.3, 0.3, model) == 0.0
    a = E.cross_section("O", KV, QN, 0.5, model)
    b = E.cross_section("O", KV, QN, 0.8, model)
    c = E.cross_section("O", KV, 0.4, 0.8, model)
    assert 0 < c < b and a < b
    total = E.cross_section("O", KV, 0.0, np.inf, model)
    assert total == pytest.approx(
        E.cross_section("O", KV, 0.0, QN, model)
        + E.cross_section("O", KV, QN, np.inf, model)
    )
    with pytest.raises(ValueError):
        E.cross_section("O", KV, 0.5, 0.4, model)


def test_the_two_models_agree_in_order_of_magnitude():
    # Lenz is a screened Rutherford atom, iam the tabulated one: the same
    # physics, not the same numbers
    for element in ("C", "O", "Au"):
        r = E.cross_section(element, KV, QN, np.inf, "lenz") / E.cross_section(
            element, KV, QN, np.inf, "iam"
        )
        assert 0.3 < r < 3, (element, r)


def test_the_missing_part_is_one_minus_the_window_squared():
    # No aperture: everything the grid leaves out is band, nothing lost
    lost, band = E.missing_cross_sections(WATER, KV, DX)
    assert lost == 0.0
    expect = 0.0
    for el, n in WATER.items():
        below = quad(el, 0.0, QN, "iam", weight=lambda q: 1 - E.window(q, DX) ** 2)
        expect += n * (below + E.cross_section(el, KV, QN, np.inf))
    assert band == pytest.approx(expect, rel=1e-5)


def test_an_aperture_splits_lost_from_band():
    lam = E.wavelength(KV)
    for beta in (4e-3, 11.7e-3):  # inside the grid's angles, and beyond them
        q_acc = beta / lam
        lost, band = E.missing_cross_sections(WATER, KV, DX, q_acc)
        _, everything = E.missing_cross_sections(WATER, KV, DX)
        assert lost + band == pytest.approx(everything, rel=1e-6)
        assert lost > 0 and band > 0


def test_density_scales_and_mixtures_add():
    a = E.missing_cross_sections(WATER, KV, DX)[1]
    b = E.missing_cross_sections({k: 2 * v for k, v in WATER.items()}, KV, DX)[1]
    assert b == pytest.approx(2 * a)
    carbon = {"C": 0.05}
    mix = {"H": WATER["H"], "O": WATER["O"], "C": 0.05}
    assert E.missing_cross_sections(mix, KV, DX)[1] == pytest.approx(
        a + E.missing_cross_sections(carbon, KV, DX)[1]
    )


def test_the_tail_beyond_the_fit_is_small_for_water():
    assert 0 < E.tail_fraction(WATER, KV, QN) < 0.02


def test_the_config_checks_a_composition():
    m = parakeet.config.Material(density=0.94, number_density_A3={"H": 0.06, "O": 0.03})
    assert m.number_density_A3 == {"H": 0.06, "O": 0.03}
    with pytest.raises(ValueError):
        parakeet.config.Material(number_density_A3={"Xx": 0.1})
    with pytest.raises(ValueError):
        parakeet.config.Material(number_density_A3={"O": -1.0})
    s = parakeet.config.Simulation(elastic_out={"model": "lenz"})
    assert s.elastic_out.model == "lenz" and s.elastic_out.halo is False
    assert parakeet.config.Simulation(elastic_out={"halo": True}).elastic_out.halo
    with pytest.raises(ValueError):
        parakeet.config.Simulation(elastic_out={"model": "mott"})


# -- the halo -----------------------------------------------------------------


def test_the_rings_follow_the_aberration_function():
    lam = E.wavelength(KV)
    c10, cs = -30000.0, 2.7e7
    q_acc = 11.7e-3 / lam
    r, w, rec = E.band_rings(WATER, KV, DX, q_acc, c10, cs)
    # Every ring is the displacement of some q in the band
    q = np.linspace(0.5 * QN, q_acc, 100001)
    radius = lam * q * np.abs(c10 + cs * lam**2 * q**2)
    assert r.min() >= radius.min() * (1 - 1e-3) and r.max() <= radius.max() * (1 + 1e-3)
    # and the weights are the band's cross-section, less the reported tail
    band = E.missing_cross_sections(WATER, KV, DX, q_acc)[1]
    assert w.sum() == pytest.approx(band * (1 - rec["tail_share"]), rel=1e-9)
    assert rec["tail_share"] < 1e-4


def test_a_uniform_source_gets_its_band_back_where_the_rings_fit():
    lam = E.wavelength(KV)
    r, w, _ = E.band_rings(WATER, KV, DX, 11.7e-3 / lam, -30000.0, 2.7e7)
    src = np.ones((600, 600))
    h, info = E.halo(src, DX, r, w)
    # Rings of 100-310 A, a field of 900 A: the centre receives what it gave
    assert h[300, 300] == pytest.approx(1.0, abs=1e-3)
    assert info["beyond_diagonal"] == 0.0
    # and the field loses only what lands past its edge
    assert 0 < info["left_field"] < 0.5
    assert h.sum() == pytest.approx(src.sum() * (1 - info["left_field"]), rel=1e-9)


def test_a_point_source_lands_on_its_rings():
    r = np.array([60.0])
    w = np.array([1.0])
    src = np.zeros((301, 301))
    src[150, 150] = 1.0
    h, info = E.halo(src, DX, r, w)
    assert h.sum() == pytest.approx(1.0, rel=1e-9) and info[
        "left_field"
    ] == pytest.approx(0, abs=1e-12)
    y, x = np.indices(h.shape)
    rho = np.hypot(y - 150, x - 150) * DX
    assert np.sum(h * rho) / h.sum() == pytest.approx(60.0, rel=0.05)


def test_rings_wider_than_the_field_leave_it():
    src = np.ones((64, 64))
    h, info = E.halo(src, DX, np.array([1e6]), np.array([1.0]))
    assert not h.any() and info["left_field"] == 1.0


def _two_canvases(margins, field=(96, 128), seed=7):
    """One smooth random source, cut into canvases that differ only in margin"""
    rng = np.random.default_rng(seed)
    big = max(margins)
    full = rng.random((field[0] + 2 * big, field[1] + 2 * big)) + 0.5
    return [
        full[big - m : big - m + field[0] + 2 * m, big - m : big - m + field[1] + 2 * m]
        for m in margins
    ]


def test_on_the_field_grid_the_margin_changes_nothing_in_the_field():
    # Rings of 30-75 A (a coarse pixel of 5 px) and margins of 4, 1 and 0 px mod
    # the coarse pixel, both beyond the halo's reach: the field's halo agrees to
    # round-off, where the canvas grid moves with the margin
    r, w = np.array([30.0, 45.0, 75.0]), np.array([0.2, 0.5, 0.3])
    field = (96, 128)
    margins = (84, 91, 150)
    got, canvas = [], []
    for m, src in zip(margins, _two_canvases(margins, field)):
        h, info = E.halo(src, DX, r, w, anchor=(m, m), field=field)
        assert info["grid"] == "field" and info["reach_px"] < min(margins)
        assert info["coarse_offset_px"] == [(-m) % info["coarse_binning"]] * 2
        got.append(h[m : m + field[0], m : m + field[1]])
        hc, _ = E.halo(src, DX, r, w)
        canvas.append(hc[m : m + field[0], m : m + field[1]])
    for g in got[1:]:
        np.testing.assert_allclose(g, got[0], rtol=1e-12, atol=0)
    assert np.abs(canvas[1] - canvas[0]).max() > 1e-6 * canvas[0].max()


def test_the_field_grid_records_its_reach_and_conserves_without_a_rescale():
    r, w = np.array([30.0, 45.0, 75.0]), np.array([0.2, 0.5, 0.3])
    field = (96, 128)
    m = 90
    (src,) = _two_canvases((m,), field)
    h, info = E.halo(src, DX, r, w, anchor=(m, m), field=field)
    a = info["coarse_pixel_A"]
    # the kernel reaches its outermost ring's bin, the stencil and the source
    # pixel a coarse pixel more
    assert 75.0 <= info["kernel_support_A"] <= 75.0 + 2 * a
    assert info["reach_A"] == pytest.approx(info["kernel_support_A"] + a)
    assert info["reach_px"] == pytest.approx(info["reach_A"] / DX)
    # nothing rescales it: its sum is the interpolation's, near what landed
    assert info["interpolation_conservation"] == pytest.approx(1.0, abs=1e-3)
    assert info["left_canvas"] == info["left_field"]
    assert info["left_canvas"] < info["left_detector_field"] < 1


def test_the_canvas_grid_is_the_default_of_the_function_and_unchanged():
    # Without anchor and field the function lays its grid at the canvas corner
    # and rescales to what landed, as before
    r, w = np.array([30.0, 45.0, 75.0]), np.array([0.2, 0.5, 0.3])
    (src,) = _two_canvases((90,))
    h, info = E.halo(src, DX, r, w)
    assert "grid" not in info and "reach_px" not in info
    assert h.sum() == pytest.approx(src.sum() * (1 - info["left_field"]), rel=1e-9)


def test_the_halo_grid_setting():
    # elastic_out is off unless given; given, its halo grid is the field's
    assert (
        parakeet.config.Simulation(elastic_out={"halo": True}).elastic_out.halo_grid
        == "field"
    )
    s = parakeet.config.Simulation(elastic_out={"halo": True, "halo_grid": "canvas"})
    assert s.elastic_out.halo_grid == "canvas"
    with pytest.raises(Exception):
        parakeet.config.Simulation(elastic_out={"halo_grid": "corner"})


# -- the optics' use of it, with no engine ------------------------------------

NX = 64
MARGIN = 4
R = 30.0


def simulator(document, materials=None, aperture=None, monkeypatch=None, band=True):
    from parakeet.simulate._optics import OpticsImageSimulator

    if monkeypatch is not None:
        import parakeet.simulate.engine

        monkeypatch.setattr(
            parakeet.simulate.engine, "engine_band_limited", lambda: band
        )
    field = NX * DX
    return OpticsImageSimulator(
        microscope=SimpleNamespace(
            detector=SimpleNamespace(origin=(0.0, 0.0), nx=NX, ny=NX, pixel_size=DX),
            beam=SimpleNamespace(energy=KV),
            objective_aperture_cutoff_freq=aperture,
        ),
        scan=SimpleNamespace(orientation=[(0.0, 0.0, 0.0)], position=[(0.0, 0.0, 0.0)]),
        simulation={
            "elastic_out": {"model": "iam", "halo": False},
            "materials": materials or {},
            "ice_parameters": {"density": 0.94},
            "inelastic_map_stride": 8,
        },
        sample={
            "regions": {"document": document},
            "shape": {
                "type": "cuboid",
                "cuboid": {
                    "length_x": field,
                    "length_y": field,
                    "length_z": 2 * R + 20,
                },
            },
            "centre": [field / 2, field / 2, R + 10],
        },
    )


def sphere_doc(material="water"):
    c = NX * DX / 2
    return {
        "schema": "parakeet-regions/1",
        "medium": "vacuum",
        "regions": [
            {
                "id": "s",
                "kind": "sphere",
                "material": material,
                "centre_A": [c, c, R + 10],
                "radius_A": R,
            }
        ],
    }


def test_the_amplitude_loss_is_the_exact_chord(monkeypatch):
    sim = simulator(sphere_doc(), monkeypatch=monkeypatch)
    tau, record = sim.elastic_out(0, MARGIN)
    mu = sum(E.missing_cross_sections(WATER, KV, DX))
    k = np.arange(NX + 2 * MARGIN)
    x = (k - MARGIN) * DX - NX * DX / 2
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    chord = 2 * np.sqrt(np.clip(R**2 - r2, 0, None))
    assert np.max(np.abs(tau - mu * chord)) < 1e-9
    assert record["regime"].startswith("band-limited")
    assert record["materials"]["water"]["lambda_lost_A"] is None  # no aperture
    assert record["materials_without_composition"] == []


def test_without_the_band_limited_potential_it_refuses(monkeypatch):
    sim = simulator(sphere_doc(), monkeypatch=monkeypatch, band=False)
    with pytest.raises(ValueError, match="band-limited"):
        sim.elastic_out(0, MARGIN)


def test_a_material_without_a_composition_is_named(monkeypatch, caplog):
    sim = simulator(
        sphere_doc("glass"),
        materials={"glass": {"density": 1.0}},
        monkeypatch=monkeypatch,
    )
    tau, record = sim.elastic_out(0, MARGIN)
    assert not tau.any()
    assert record["materials_without_composition"] == ["glass"]
    assert "glass" in caplog.text


def test_a_material_with_a_composition_uses_it(monkeypatch):
    dense = {k: 2 * v for k, v in WATER.items()}
    sim = simulator(
        sphere_doc("dense"),
        materials={"dense": {"density": 1.88, "number_density_A3": dense}},
        monkeypatch=monkeypatch,
    )
    tau, _ = sim.elastic_out(0, MARGIN)
    water, _ = simulator(sphere_doc(), monkeypatch=monkeypatch).elastic_out(0, MARGIN)
    assert np.allclose(tau, 2 * water, rtol=1e-12, atol=0)


def test_the_zero_loss_depth_is_unchanged_by_sharing_the_paths():
    # Without elastic_out the shared maps are the sampled ones the zero-loss
    # filter always used (parakeet.inelastic.optical_depth_map)
    import parakeet.config as C
    import parakeet.sample._new
    import parakeet.sample._regions

    sim = simulator(sphere_doc())
    sim.simulation = dict(sim.simulation, elastic_out=None)
    regions = parakeet.sample._regions.parse(
        parakeet.sample._new.regions_document(C.SampleRegions(document=sphere_doc()))
    )
    expect = parakeet.inelastic.optical_depth_map(
        regions,
        {"water": parakeet.inelastic.MEAN_FREE_PATH},
        sim.sample["shape"],
        sim.sample["centre"],
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0),
        NX,
        NX,
        MARGIN,
        DX,
        stride=8,
    )
    assert np.array_equal(sim.optical_depth(0, MARGIN), expect)


def test_the_zero_loss_record_names_each_materials_mean_free_path(monkeypatch):
    # Water from the ice parameters' default, the glass sphere's own value:
    # the record says which was set and which fell back to Parakeet's default
    from parakeet.simulate._optics import zero_loss_record

    sim = simulator(
        sphere_doc("glass"),
        materials={"glass": {"density": 1.0, "inelastic_mfp_A": 2000.0}},
        monkeypatch=monkeypatch,
    )
    mfp = sim.inelastic_mean_free_paths()
    assert mfp["water"] == (parakeet.inelastic.MEAN_FREE_PATH, "default")
    assert mfp["glass"] == (2000.0, "set")
    paths = sim.path_maps(0, MARGIN)
    tau = sim.optical_depth(0, MARGIN)
    assert np.allclose(tau, paths["glass"] / 2000.0, rtol=1e-12, atol=0)
    fraction = parakeet.inelastic.filter_transmission_tau(
        tau, slit_width=20.0, zlp_fwhm=1.0
    )
    record = zero_loss_record(mfp, paths, 20.0, 1.0, fraction)
    glass = record["materials"]["glass"]
    assert glass["inelastic_mfp_A"] == 2000.0 and glass["source"] == "set"
    assert glass["mean_path_A"] == pytest.approx(
        float(paths["glass"].mean()), rel=1e-12
    )
    assert record["slit_eV"] == 20.0 and record["zlp_fwhm_eV"] == 1.0
    assert record["default_mfp_A"] == parakeet.inelastic.MEAN_FREE_PATH
    assert record["electron_fraction"]["max"] == pytest.approx(
        float(fraction.max()), rel=1e-12
    )
    assert record["electron_fraction"]["min"] < record["electron_fraction"]["max"]
    json.dumps(record)  # the optics logs it as JSON


# -- MD/IAM ratio tables (the isotropic slot) ----------------------------------

LIPID = {"C": 0.03344, "H": 0.06529, "N": 0.000796, "O": 0.00637, "P": 0.000796}
PROTEIN = {"C": 0.00579, "H": 0.06166, "N": 0.00164, "O": 0.02824, "S": 0.00005}
COMPOSITIONS = {
    "water": WATER,
    "lipid": LIPID,
    "protein": PROTEIN,
    "carbon": {"C": 0.1},
}
Q_ACC = 11.7e-3 / E.wavelength(KV)


def table(r=None, q=None, dz=43.0, axes=None, s=None):
    """A ratio table; r a constant or a function of q, the same on every axis"""
    q = np.linspace(0.17, 3.0, 254) if q is None else np.asarray(q, float)
    if axes is None:
        vals = (
            np.full_like(q, 1.0)
            if r is None
            else (r(q) if callable(r) else np.full_like(q, r))
        )
        axes = {a: {"q": q.tolist(), "R": vals.tolist()} for a in "xyz"}
    return E.RatioTable(axes, {a: dz for a in "xyz"}, E.ISOTROPIC_S if s is None else s)


def setting(**over):
    q = np.linspace(0.17, 3.0, 50).tolist()
    s = {
        "entries": "projection",
        "q_units": "inv_angstrom",
        "orientation": "isotropic",
        "axes": {a: {"q": q, "R": [1.1] * len(q)} for a in "xyz"},
        "dz_eff_A": {"x": 43.67, "y": 43.67, "z": 42.86},
        "phase": "glass",
    }
    s.update(over)
    return {k: v for k, v in s.items() if v is not None}


@pytest.mark.parametrize("name", sorted(COMPOSITIONS))
@pytest.mark.parametrize("q_acc", [Q_ACC, np.inf])
def test_an_all_ones_table_reproduces_the_closed_forms(name, q_acc):
    # the numerical path with R = 1 against the closed forms
    n = COMPOSITIONS[name]
    lost, band = E.missing_cross_sections(n, KV, DX, q_acc)
    lost_r, band_r = E.missing_cross_sections(n, KV, DX, q_acc, ratio=table())
    assert abs(band_r / band - 1) <= 1e-6
    if np.isfinite(q_acc):
        assert abs(lost_r / lost - 1) <= 1e-6
    else:
        assert lost == lost_r == 0.0


def test_an_all_ones_table_leaves_the_rings_alone():
    r0, w0, rec0 = E.band_rings(WATER, KV, DX, Q_ACC, -40000.0, 2.7e7)
    r1, w1, rec1 = E.band_rings(WATER, KV, DX, Q_ACC, -40000.0, 2.7e7, ratio=table())
    assert np.array_equal(r0, r1)
    assert np.max(np.abs(w1 / w0 - 1)) <= 1e-6


def test_a_constant_table_scales_the_band_and_the_loss():
    lost, band = E.missing_cross_sections(LIPID, KV, DX, Q_ACC)
    # R = 1.25 up to 3 1/A, 1 beyond: the band (below q_acc < 3) scales by 1.25 exactly
    lost_r, band_r = E.missing_cross_sections(LIPID, KV, DX, Q_ACC, ratio=table(1.25))
    assert abs(band_r / band - 1.25) <= 1e-6
    assert 1.0 < lost_r / lost < 1.25
    rec = table(1.25).record(LIPID, KV, DX, Q_ACC)
    assert abs(rec["band_ratio"] - 1.25) <= 1e-6
    assert rec["band_anisotropy_xy_minus_z"] == 0.0


@pytest.mark.parametrize("s", [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
def test_equal_axes_do_not_depend_on_the_orientation(s):
    # E_x = E_y = E_z gives R_eff = E_z exactly, whatever s
    q = np.linspace(0.17, 3.0, 254)
    r = 1 + 0.3 * np.exp(-(((q - 0.27) / 0.05) ** 2))
    ref = table(lambda x: 1 + 0.3 * np.exp(-(((x - 0.27) / 0.05) ** 2)))
    t = table(lambda x: 1 + 0.3 * np.exp(-(((x - 0.27) / 0.05) ** 2)), s=s)
    qq = np.linspace(0.1, 4.0, 997)
    assert np.array_equal(t(qq), ref(qq))
    assert np.array_equal(E.effective_ratio(r, r, r, s), r)
    assert not np.any(t.anisotropy(qq))


def test_the_effective_ratio_is_the_projection_mix():
    # face-on (s = 0) is E_z, edge-on (s = 1) is E_xy, isotropic the equal mean
    ex, ey, ez = np.array([1.2]), np.array([1.4]), np.array([2.0])
    assert E.effective_ratio(ex, ey, ez, 0.0)[0] == 2.0
    assert E.effective_ratio(ex, ey, ez, 1.0)[0] == pytest.approx(1.3, abs=1e-15)
    assert E.effective_ratio(ex, ey, ez, 2.0 / 3.0)[0] == pytest.approx(
        (1.2 + 1.4 + 2.0) / 3, abs=1e-15
    )


def test_outside_the_knots_the_first_value_is_held_and_one_is_beyond():
    # below the first knot the first value; past the last, R = 1
    q = np.linspace(0.2, 2.5, 100)
    t = table(lambda x: 1.5 + 0 * x, q=q)
    assert np.all(t(np.array([0.05, 0.1, 0.19])) == 1.5)
    assert np.all(t(np.array([2.6, 5.0, 60.0])) == 1.0)


def test_a_thin_slab_table_says_its_band_starts_below_where_it_is_trusted():
    # 4 / t above the band's lower edge q_N / 2 is recorded
    thin = table(dz=20.0).record(WATER, KV, DX, Q_ACC)
    thick = table(dz=43.0).record(WATER, KV, DX, Q_ACC)
    assert thin["band_below_q_min"] and thin["q_min"] == pytest.approx(0.2)
    assert not thick["band_below_q_min"]
    assert thick["band_lower_edge_q"] == pytest.approx(QN / 2)
    held = table(q=np.linspace(0.18, 3.0, 50)).record(WATER, KV, DX, Q_ACC)[
        "held_below_first_knot"
    ]
    assert set(held) == {"x", "y", "z"} and held["x"] == [
        pytest.approx(QN / 2),
        pytest.approx(0.18),
    ]


def test_the_setting_requires_its_conventions():
    # a table without entries or q_units, or in another convention, is refused
    M = parakeet.config.Material
    nd = {"number_density_A3": WATER}
    M(**nd, sq_ratio=setting())
    for missing in ("entries", "q_units", "orientation", "axes", "dz_eff_A"):
        with pytest.raises(Exception, match=missing):
            M(**nd, sq_ratio={k: v for k, v in setting().items() if k != missing})
    with pytest.raises(Exception):
        M(**nd, sq_ratio=setting(q_units="inv_angstrom_2pi"))
    with pytest.raises(Exception):
        M(**nd, sq_ratio=setting(entries="q_direction"))
    with pytest.raises(Exception, match="region_normal"):
        M(**nd, sq_ratio=setting(orientation="region_normal"))
    with pytest.raises(Exception, match="number_density_A3"):
        M(sq_ratio=setting())
    with pytest.raises(Exception, match="axes"):
        bad = setting()
        del bad["axes"]["z"]
        M(**nd, sq_ratio=bad)
    with pytest.raises(Exception):
        M(
            **nd,
            sq_ratio=setting(axes={a: {"q": [0.3, 0.2], "R": [1, 1]} for a in "xyz"})
        )


def test_the_setting_reads_a_file_and_records_its_digest(tmp_path):
    import hashlib

    p = tmp_path / "water.json"
    p.write_text(json.dumps({k: v for k, v in setting().items()}))
    m = parakeet.config.Material(number_density_A3=WATER, sq_ratio={"file": str(p)})
    assert m.sq_ratio.file_sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert m.sq_ratio.entries == "projection" and m.sq_ratio.q_units == "inv_angstrom"
    with pytest.raises(Exception, match="phase"):
        parakeet.config.Material(
            number_density_A3=WATER, sq_ratio={"file": str(p), "phase": "liquid"}
        )
    with pytest.raises(Exception, match="sha256"):
        parakeet.config.Material(
            number_density_A3=WATER, sq_ratio={"file": str(p), "file_sha256": "0" * 64}
        )


def test_the_optics_apply_a_table_and_record_it(monkeypatch):
    # a material with a constant-1.1 table: its band is 1.1 times the IAM's, and the record says so
    plain = {"density": 0.94, "number_density_A3": WATER}
    tabled = dict(plain, sq_ratio=parakeet.config.SqRatio(**setting()).model_dump())
    tau0, rec0 = simulator(
        sphere_doc("w"), materials={"w": plain}, aperture=Q_ACC, monkeypatch=monkeypatch
    ).elastic_out(0, MARGIN)
    tau1, rec1 = simulator(
        sphere_doc("w"),
        materials={"w": tabled},
        aperture=Q_ACC,
        monkeypatch=monkeypatch,
    ).elastic_out(0, MARGIN)
    assert rec0["materials"]["w"]["sq_ratio"] == "none (independent atoms)"
    r = rec1["materials"]["w"]["sq_ratio"]
    assert r["band_ratio"] == pytest.approx(1.1, abs=1e-6)
    assert r["orientation_s"] == pytest.approx(2.0 / 3.0)
    assert r["provenance"]["phase"] == "glass"
    assert "w, whose MD/IAM ratio tables" in rec1["approximations"][0]
    lost0, band0 = E.missing_cross_sections(WATER, KV, DX, Q_ACC)
    lost1, band1 = E.missing_cross_sections(
        WATER, KV, DX, Q_ACC, ratio=E.ratio_table(setting())
    )
    on = tau0 > 0
    assert np.allclose(
        tau1[on] / tau0[on], (lost1 + band1) / (lost0 + band0), rtol=1e-12, atol=0
    )


def test_without_a_table_the_optics_are_unchanged(monkeypatch):
    # the absent path takes the same code: identical depth to the IAM's
    sim = simulator(sphere_doc(), monkeypatch=monkeypatch, aperture=Q_ACC)
    tau, rec = sim.elastic_out(0, MARGIN)
    mu = sum(E.missing_cross_sections(WATER, KV, DX, Q_ACC))
    k = np.arange(NX + 2 * MARGIN)
    x = (k - MARGIN) * DX - NX * DX / 2
    chord = 2 * np.sqrt(np.clip(R**2 - x[None, :] ** 2 - x[:, None] ** 2, 0, None))
    assert np.max(np.abs(tau - mu * chord)) < 1e-9
    assert sim._elastic_ratios == {}


# -- the molecules' own elastic term (simulation.molecule_elastic_out) ----------


def _with_molecule_maps(sim, maps):
    shape = (NX + 2 * MARGIN, NX + 2 * MARGIN)
    extras = {k: np.asarray(v, float).reshape((1,) + shape) for k, v in maps.items()}
    sim.exit_wave = SimpleNamespace(handle={"entry": {"extras": extras}})
    sim.simulation["molecule_elastic_out"] = True
    return sim


def test_a_molecule_made_of_water_changes_nothing(monkeypatch):
    # atoms at water's own number density, over the volume they displace: their missing scattering is exactly the
    # displaced ice's, so the term adds nothing
    shape = (NX + 2 * MARGIN, NX + 2 * MARGIN)
    path = np.zeros(shape)
    path[30:40, 30:40] = 25.0
    maps = {
        "molecule_path_all_A": path,
        "molecule_atoms_Z1_per_A2": path * WATER["H"],
        "molecule_atoms_Z8_per_A2": path * WATER["O"],
    }
    base, _ = simulator(sphere_doc(), monkeypatch=monkeypatch).elastic_out(0, MARGIN)
    sim = _with_molecule_maps(simulator(sphere_doc(), monkeypatch=monkeypatch), maps)
    tau, record = sim.elastic_out(0, MARGIN)
    assert np.allclose(tau, base, rtol=0, atol=1e-12)
    assert abs(record["molecules"]["net_A2"]) < 1e-9
    assert record["molecules"]["elements"] == ["H", "O"]


def test_carbon_atoms_add_their_missing_cross_section(monkeypatch):
    shape = (NX + 2 * MARGIN, NX + 2 * MARGIN)
    path = np.zeros(shape)
    path[20:30, 40:50] = 10.0
    rho = np.zeros(shape)
    rho[20:30, 40:50] = 0.02
    maps = {"molecule_path_all_A": path, "molecule_atoms_Z6_per_A2": rho}
    q_acc = 0.3
    base, _ = simulator(
        sphere_doc(), aperture=q_acc, monkeypatch=monkeypatch
    ).elastic_out(0, MARGIN)
    sim = _with_molecule_maps(
        simulator(sphere_doc(), aperture=q_acc, monkeypatch=monkeypatch), maps
    )
    tau, record = sim.elastic_out(0, MARGIN)
    c = sum(E.missing_cross_sections({"C": 1.0}, KV, DX, q_acc))
    w = sum(E.missing_cross_sections(WATER, KV, DX, q_acc))
    assert np.allclose(tau - base, rho * c - path * w, rtol=1e-12, atol=1e-15)
    assert record["molecules"]["added_A2"] == pytest.approx(
        float(rho.sum()) * DX * DX * c, rel=1e-12
    )
    assert "molecules" in sim._elastic_bands


def test_the_maps_are_required(monkeypatch):
    sim = simulator(sphere_doc(), monkeypatch=monkeypatch)
    sim.exit_wave = SimpleNamespace(handle={"entry": {"extras": {}}})
    sim.simulation["molecule_elastic_out"] = True
    with pytest.raises(RuntimeError, match="molecule maps"):
        sim.elastic_out(0, MARGIN)
