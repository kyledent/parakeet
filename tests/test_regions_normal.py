#
# Copyright (C) 2026 Diamond Light Source and Rosalind Franklin Institute
#
# This code is distributed under the GPLv3 license, a copy of
# which is included in the root directory of this package.
#
"""Membrane normals and the orientation weight s (parakeet.sample._regions)"""

import numpy as np
import pytest

import parakeet.config
import parakeet.elastic as E
import parakeet.sample._regions as R

from test_elastic import KV, DX, MARGIN, NX, Q_ACC, WATER, setting, simulator


def regions(*entries, medium="vacuum"):
    return R.parse({"schema": R.SCHEMA, "medium": medium, "regions": list(entries)})[1]


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def grid_rays(half, spacing, beam, centre=(0.0, 0.0, 0.0)):
    """Rays along beam over a square of side 2 half perpendicular to it,
    centred on centre, one per cell of spacing"""
    beam = np.asarray(beam, float) / np.linalg.norm(beam)
    u = np.cross(beam, [1.0, 0, 0] if abs(beam[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(beam, u)
    c = np.arange(-half + spacing / 2, half, spacing)
    a, b = np.meshgrid(c, c)
    p0 = (
        np.asarray(centre, float)
        + a.ravel()[:, None] * u
        + b.ravel()[:, None] * v
        - 1e4 * beam
    )
    return p0, beam, spacing**2


SHELLS = {
    "scale": {"mode": "scale", "factor": 0.8},
    "offset": {"mode": "offset", "thickness_A": 40.0},
}


def shell(
    inner, a=(200.0, 200.0, 200.0), axes=None, cuts=None, material="lipid", id="m"
):
    e = {
        "id": id,
        "kind": "ellipsoidal_shell",
        "material": material,
        "centre_A": [0.0, 0.0, 0.0],
        "semi_axes_A": list(a),
        "inner": inner,
    }
    if axes is not None:
        e["axes"] = np.asarray(axes).tolist()
    if cuts:
        e["cuts"] = cuts
    return e


# -- the normals --------------------------------------------------------------


def test_the_normals_by_kind():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(500, 3)) * 50
    sl, sp, cy, el = regions(
        {
            "id": "a",
            "kind": "slab",
            "material": "m",
            "origin_A": [0, 0, 0],
            "normal": [0, 1, 1],
            "u_axis": [1, 0, 0],
            "thickness_A": 40,
            "footprint": {"kind": "disc", "centre_uv_A": [0, 0], "radius_A": 100},
        },
        {
            "id": "b",
            "kind": "sphere",
            "material": "m",
            "centre_A": [1, 2, 3],
            "radius_A": 90,
        },
        {
            "id": "c",
            "kind": "cylinder",
            "material": "m",
            "centre_A": [0, 0, 0],
            "axis": [1, 1, 0],
            "radius_A": 90,
            "length_A": 300,
        },
        shell(SHELLS["scale"], a=(300.0, 200.0, 120.0), axes=rot_x(25)),
    )
    n = R.normal(sl, p)
    assert np.allclose(n, np.array([0, 1, 1]) / np.sqrt(2), atol=1e-15)
    n = R.normal(sp, p)
    d = p - [1, 2, 3]
    assert np.allclose(n, d / np.linalg.norm(d, axis=1)[:, None], atol=1e-14)
    n = R.normal(cy, p)
    assert np.allclose(n @ (np.array([1, 1, 0]) / np.sqrt(2)), 0, atol=1e-14)
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-14)
    # the ellipsoid: the gradient of the quadric, by finite differences
    A, a = rot_x(25), np.array([300.0, 200.0, 120.0])

    def F(x):
        loc = x @ A
        return np.einsum("ij,ij->i", loc / a, loc / a)

    h = 1e-3
    g = np.stack([(F(p + h * e) - F(p - h * e)) / (2 * h) for e in np.eye(3)], axis=1)
    g /= np.linalg.norm(g, axis=1)[:, None]
    n = R.normal(el, p)
    assert np.allclose(np.abs(np.einsum("ij,ij->i", n, g)), 1, atol=1e-9)


def test_a_box_has_no_normal():
    (b,) = regions(
        {
            "id": "b",
            "kind": "box",
            "material": "m",
            "centre_A": [0, 0, 0],
            "half_lengths_A": [10, 10, 10],
        }
    )
    with pytest.raises(R.RegionsError, match="no membrane normal"):
        R.normal(b, np.zeros((1, 3)))
    p0, beam, area = grid_rays(20, 1, [0, 0, 1])
    with pytest.raises(R.RegionsError, match="has none"):
        R.orientation_weight([b], ["m"], p0, beam, area)
    # a box of another material is fine
    assert R.orientation_weight([b], ["x"], p0, beam, area)["x"]["s"] is None


# -- G4: a flat slab at a known angle -----------------------------------------


@pytest.mark.parametrize("theta", [0.0, 30.0, 60.0, 90.0])
def test_a_slab_at_a_known_angle(theta):
    n = rot_x(theta) @ [0, 0, 1.0]
    (sl,) = regions(
        {
            "id": "s",
            "kind": "slab",
            "material": "lipid",
            "origin_A": [0, 0, 0],
            "normal": n.tolist(),
            "u_axis": [1, 0, 0],
            "thickness_A": 40,
            "footprint": {"kind": "rectangle", "half_u_A": 300, "half_v_A": 300},
        }
    )
    p0, beam, area = grid_rays(150, 3.0, [0, 0, 1])
    w = R.orientation_weight([sl], ["lipid"], p0, beam, area)["lipid"]
    s = np.sin(np.radians(theta)) ** 2
    assert w["s"] == pytest.approx(s, abs=1e-12) and w["volume_A3"] > 0
    # R_eff with that s against the hand-computed mix
    q = np.linspace(0.17, 3.0, 60)
    ex, ez = 1 + 0.2 * np.exp(-(((q - 0.22) / 0.04) ** 2)), 1 + 0.1 * np.exp(
        -(((q - 0.3) / 0.05) ** 2)
    )
    t = E.RatioTable(
        {"x": {"q": q, "R": ex}, "y": {"q": q, "R": ex}, "z": {"q": q, "R": ez}},
        {a: 43.0 for a in "xyz"},
        w["s"],
    )
    assert np.allclose(
        t(q), ez + np.sin(np.radians(theta)) ** 2 * (ex - ez), rtol=0, atol=1e-12
    )


# -- G5: a sphere shell, s = 2/3 ----------------------------------------------


@pytest.mark.parametrize("inner", sorted(SHELLS))
@pytest.mark.parametrize("beam", [[0, 0, 1], [0, 1, 1], [1, 2, 3]])
def test_a_sphere_shell_is_isotropic(inner, beam):
    sh = regions(shell(SHELLS[inner]))
    p0, b, area = grid_rays(205, 1.0, beam)
    w = R.orientation_weight(sh, ["lipid"], p0, b, area)["lipid"]
    assert abs(w["s"] - 2.0 / 3.0) <= 1e-4
    # the volume of the shell, to the lateral quadrature
    a_in = 160.0 if inner == "scale" else 160.0
    assert w["volume_A3"] == pytest.approx(
        4 / 3 * np.pi * (200.0**3 - a_in**3), rel=1e-3
    )


@pytest.mark.parametrize("cut", [[0, 0, 1], [1, 1, 0], [1, -2, 0.5]])
def test_a_half_sphere_shell_is_isotropic(cut):
    # (n . b)^2 is even in n, so half a sphere averages it as the whole one
    sh = regions(shell(SHELLS["scale"], cuts=[{"normal": cut, "offset_A": 0.0}]))
    p0, b, area = grid_rays(205, 1.0, [1, 2, 3])
    assert (
        abs(R.orientation_weight(sh, ["lipid"], p0, b, area)["lipid"]["s"] - 2.0 / 3.0)
        <= 1e-4
    )


def test_grazing_pieces_are_converged_in_n_gl():
    # a thin shell, beam along a cut plane: many short grazing pieces
    sh = regions(
        shell(
            {"mode": "offset", "thickness_A": 8.0},
            cuts=[{"normal": [1, 0, 0], "offset_A": 120.0}],
        )
    )
    p0, b, area = grid_rays(205, 1.0, [0, 0, 1])
    s4 = R.orientation_weight(sh, ["lipid"], p0, b, area, n_gl=4)["lipid"]["s"]
    s8 = R.orientation_weight(sh, ["lipid"], p0, b, area, n_gl=8)["lipid"]["s"]
    assert abs(s4 - s8) <= 1e-6


# -- ownership, materials ------------------------------------------------------


def test_ownership_decides_which_normal_counts():
    # two crossed slabs of one material: the higher priority one owns the overlap
    def slab(id, theta, prio):
        return {
            "id": id,
            "kind": "slab",
            "material": "lipid",
            "priority": prio,
            "origin_A": [0, 0, 0],
            "normal": (rot_x(theta) @ [0, 0, 1.0]).tolist(),
            "u_axis": [1, 0, 0],
            "thickness_A": 40,
            "footprint": {"kind": "rectangle", "half_u_A": 100, "half_v_A": 100},
        }

    regs = regions(slab("a", 0.0, 1), slab("b", 90.0, 0))
    p0, b, area = grid_rays(150, 0.5, [0, 0, 1])
    w = R.orientation_weight(regs, ["lipid"], p0, b, area)["lipid"]
    va, vb = w["regions"]["a"]["volume_A3"], w["regions"]["b"]["volume_A3"]
    assert w["regions"]["a"]["s"] == 0.0 and w["regions"]["b"]["s"] == pytest.approx(
        1.0, abs=1e-15
    )
    # a: 200 x 200 x 40, all of it; b: 200 x 40 x 200 less the 40 x 40 x 200 it shares with a
    assert va == pytest.approx(200 * 200 * 40, rel=1e-3)
    assert vb == pytest.approx(200 * 40 * 200 - 200 * 40 * 40, rel=1e-3)
    assert w["s"] == pytest.approx(vb / (va + vb), rel=1e-12)  # s = 0 on a, 1 on b


def test_materials_are_weighed_apart():
    regs = regions(
        shell(SHELLS["scale"], material="lipid"),
        {
            "id": "w",
            "kind": "sphere",
            "material": "water",
            "centre_A": [500, 0, 0],
            "radius_A": 50,
        },
    )
    p0, b, area = grid_rays(600, 2.0, [0, 0, 1])
    w = R.orientation_weight(regs, ["lipid", "other"], p0, b, area)
    assert w["other"]["s"] is None and w["other"]["volume_A3"] == 0
    assert set(w["lipid"]["regions"]) == {"m"}


# -- the setting and the optics ------------------------------------------------


def test_the_setting_needs_the_normal_on_z():
    M = parakeet.config.Material
    nd = {"number_density_A3": WATER}
    M(**nd, sq_ratio=setting(orientation="region_normal", normal_axis="z"))
    for bad in (None, "x"):
        with pytest.raises(Exception, match="normal_axis"):
            M(**nd, sq_ratio=setting(orientation="region_normal", normal_axis=bad))
    with pytest.raises(Exception, match="s must be"):
        E.ratio_table(setting(orientation="region_normal", normal_axis="z"), s=1.5)
    with pytest.raises(Exception, match="2/3"):
        E.ratio_table(setting(), s=0.0)


def lipid_doc(theta):
    c = NX * DX / 2
    return {
        "schema": R.SCHEMA,
        "medium": "vacuum",
        "regions": [
            {
                "id": "s",
                "kind": "slab",
                "material": "lipid",
                "origin_A": [c, c, 40.0],
                "normal": (rot_x(theta) @ [0, 0, 1.0]).tolist(),
                "u_axis": [1, 0, 0],
                "thickness_A": 30,
                "footprint": {
                    "kind": "rectangle",
                    "half_u_A": 2 * c,
                    "half_v_A": 2 * c,
                },
            }
        ],
    }


def anisotropic(**over):
    q = np.linspace(0.17, 3.0, 50).tolist()
    return setting(
        orientation="region_normal",
        normal_axis="z",
        axes={
            "x": {"q": q, "R": [1.3] * 50},
            "y": {"q": q, "R": [1.3] * 50},
            "z": {"q": q, "R": [1.0] * 50},
        },
        **over
    )


@pytest.mark.parametrize("theta", [0.0, 90.0])
def test_the_optics_weigh_the_table_by_the_frame(monkeypatch, theta):
    # face-on the table is E_z (1.0), edge-on E_xy (1.3); the record carries s
    m = {
        "density": 1.0,
        "number_density_A3": WATER,
        "sq_ratio": parakeet.config.SqRatio(**anisotropic()).model_dump(),
    }
    sim = simulator(
        lipid_doc(theta),
        materials={"lipid": m},
        aperture=Q_ACC,
        monkeypatch=monkeypatch,
    )
    tau, rec = sim.elastic_out(0, MARGIN)
    r = rec["materials"]["lipid"]["sq_ratio"]
    s = 0.0 if theta == 0 else 1.0
    assert r["orientation_weight"]["s"] == pytest.approx(s, abs=1e-12)
    assert r["orientation_s"] == pytest.approx(s, abs=1e-12)
    assert r["band_ratio"] == pytest.approx(1.0 + 0.3 * s, abs=1e-6)
    assert r["provenance"]["normal_axis"] == "z"


def test_the_medium_cannot_take_region_normal(monkeypatch):
    m = {
        "density": 1.0,
        "number_density_A3": WATER,
        "sq_ratio": parakeet.config.SqRatio(**anisotropic()).model_dump(),
    }
    doc = lipid_doc(0.0)
    doc["medium"] = "lipid"
    sim = simulator(
        doc, materials={"lipid": m}, aperture=Q_ACC, monkeypatch=monkeypatch
    )
    with pytest.raises(ValueError, match="medium"):
        sim.elastic_out(0, MARGIN)


def test_orientation_weight_rounding_is_kept_in_the_unit_interval():
    from parakeet.sample._regions import _unit_interval

    assert _unit_interval(1.0 + 2.2e-16) == 1.0
    assert _unit_interval(-2.2e-16) == 0.0
    assert _unit_interval(0.25) == 0.25
    # a value outside by more than rounding is left for sq_ratio to refuse
    assert _unit_interval(1.01) == 1.01
