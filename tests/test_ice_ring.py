import pytest

from parakeet.config import Config, IceParameters


def test_vitreous_ring_sets_peak_and_width():
    p = IceParameters(ring="vitreous")
    assert p.m2 == pytest.approx(1 / 3.6)
    assert p.s2 == pytest.approx(0.027)
    # The rest of the model is left alone
    d = IceParameters()
    assert (p.m1, p.s1, p.a1, p.a2, p.density) == (
        d.m1,
        d.s1,
        d.a1,
        d.a2,
        d.density,
    )


def test_default_is_unchanged():
    p = IceParameters()
    assert p.ring is None
    assert p.m2 == pytest.approx(1 / 2.88)
    assert p.s2 == pytest.approx(0.081)


def test_round_trip_through_a_written_config():
    p = IceParameters(ring="vitreous")
    q = IceParameters(**p.model_dump())
    assert (q.m2, q.s2, q.ring) == (p.m2, p.s2, "vitreous")


def test_conflicting_values_are_refused():
    with pytest.raises(ValueError, match="sets m2"):
        IceParameters(ring="vitreous", m2=1 / 3.7)
    with pytest.raises(ValueError, match="sets s2"):
        IceParameters(ring="vitreous", s2=0.081)


def test_ring_with_a_tabulated_spectrum_is_refused():
    with pytest.raises(ValueError, match="tabulated spectrum"):
        IceParameters(ring="vitreous", preset="vitreous_ice_md")


def test_ring_reaches_the_simulation_config():
    c = Config(simulation={"ice_parameters": {"ring": "vitreous"}})
    assert c.simulation.ice_parameters.m2 == pytest.approx(1 / 3.6)
