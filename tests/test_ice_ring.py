import pytest

from parakeet.config import (
    RING_PEAK_OVER_BROAD,
    WATER_VARIANCE_CONSTANT,
    Config,
    IceParameters,
    _ring_moment,
)


def test_vitreous_ring_sets_peak_and_width():
    p = IceParameters(ring="vitreous")
    assert p.m2 == pytest.approx(1 / 3.6)
    assert p.s2 == pytest.approx(0.027)
    # The rest of the model is left alone
    d = IceParameters()
    assert (p.m1, p.s1, p.a1, p.density) == (d.m1, d.s1, d.a1, d.density)


def test_vitreous_ring_keeps_the_flat_level():
    # The engine fixes each slice's variance at the variance per molecule,
    # shared by the terms' 2-D weights; the broad term's absolute level is its
    # share times that variance, and the ring must leave it where it was
    p, d = IceParameters(ring="vitreous"), IceParameters()

    def broad_level(x, v):
        broad = x.a1 * _ring_moment(x.m1, x.s1)
        return v * broad / (broad + x.a2 * _ring_moment(x.m2, x.s2))

    assert broad_level(p, p.variance_constant) == pytest.approx(
        broad_level(d, WATER_VARIANCE_CONSTANT), rel=1e-12
    )


def test_vitreous_ring_height_is_the_x_ray_value():
    p = IceParameters(ring="vitreous")
    assert p.a2 / p.a1 == pytest.approx(RING_PEAK_OVER_BROAD)
    assert RING_PEAK_OVER_BROAD == 8.9
    # The narrower, lower ring carries less, so the total is below water's
    assert p.variance_constant < WATER_VARIANCE_CONSTANT


def test_ring_moment_matches_quadrature():
    import numpy as np

    q = np.linspace(0, 10, 1000001)  # past every tail (s1 = 0.731)
    for m, s in ((0.0, 0.731), (1 / 2.88, 0.081), (1 / 3.6, 0.027)):
        f = q * np.exp(-0.5 * (q - m) ** 2 / s**2)
        num = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(q)))
        assert _ring_moment(m, s) == pytest.approx(num, rel=1e-6)


def test_default_is_unchanged():
    p = IceParameters()
    assert p.ring is None
    assert p.m2 == pytest.approx(1 / 2.88)
    assert p.s2 == pytest.approx(0.081)
    assert p.a2 == pytest.approx(0.801)


def test_round_trip_through_a_written_config():
    p = IceParameters(ring="vitreous")
    q = IceParameters(**p.model_dump())
    assert (q.m2, q.s2, q.a2, q.variance_constant, q.ring) == (
        p.m2,
        p.s2,
        p.a2,
        p.variance_constant,
        "vitreous",
    )


def test_conflicting_values_are_refused():
    with pytest.raises(ValueError, match="sets m2"):
        IceParameters(ring="vitreous", m2=1 / 3.7)
    with pytest.raises(ValueError, match="sets s2"):
        IceParameters(ring="vitreous", s2=0.081)
    with pytest.raises(ValueError, match="sets a2"):
        IceParameters(ring="vitreous", a2=0.801)
    with pytest.raises(ValueError, match="sets variance_constant"):
        IceParameters(ring="vitreous", variance_constant=WATER_VARIANCE_CONSTANT)


def test_a_written_out_default_is_accepted():
    # A full dump carries variance_constant: None, which is not a value
    d = IceParameters().model_dump()
    for k in ("m2", "s2", "a2"):
        d.pop(k)
    d["ring"] = "vitreous"
    p = IceParameters(**d)
    assert p.variance_constant is not None


def test_ring_with_a_tabulated_spectrum_is_refused():
    with pytest.raises(ValueError, match="tabulated spectrum"):
        IceParameters(ring="vitreous", preset="vitreous_ice_md")


def test_ring_reaches_the_simulation_config():
    c = Config(simulation={"ice_parameters": {"ring": "vitreous"}})
    assert c.simulation.ice_parameters.m2 == pytest.approx(1 / 3.6)
