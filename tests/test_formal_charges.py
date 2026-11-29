#
# test_formal_charges.py
#
# simulation.formal_charges decides whether a structure's formal charges reach
# the engine. The default passes every atom as the neutral atom; 'ions' passes
# the charges unchanged.
#
import logging

import numpy as np
import pytest

import parakeet.config
from parakeet.sample import AtomData, engine_charges


def atoms(n, seed=0):
    rng = np.random.default_rng(seed)
    return AtomData(
        atomic_number=rng.integers(1, 30, n),
        x=rng.uniform(0, 100, n),
        y=rng.uniform(0, 100, n),
        z=rng.uniform(0, 50, n),
        sigma=np.zeros(n),
        occupancy=np.ones(n),
        charge=rng.integers(-1, 2, n),
        group=np.zeros(n, dtype=int),
    )


def test_default_is_neutral():
    assert parakeet.config.Simulation().formal_charges == "neutral"


def test_only_known_modes():
    with pytest.raises(Exception):
        parakeet.config.Simulation(formal_charges="partial")


def test_engine_charges_follows_the_setting(caplog):
    a = atoms(100)
    n = int(np.count_nonzero(a.data["charge"]))
    assert n > 0
    with caplog.at_level(logging.INFO, logger="parakeet.sample"):
        assert engine_charges(a, {"formal_charges": "neutral"}) is False
    assert ("Passing %d atoms with a formal charge as neutral" % n) in caplog.text
    assert engine_charges(a, {}) is False
    assert engine_charges(a, None) is False
    assert engine_charges(a, {"formal_charges": "ions"}) is True


def test_engine_charges_is_quiet_without_charges(caplog):
    a = atoms(50)
    a.data["charge"] = 0
    with caplog.at_level(logging.INFO, logger="parakeet.sample"):
        assert engine_charges(a, {"formal_charges": "neutral"}) is False
    assert "formal charge" not in caplog.text


def test_to_multem_neutral_and_ions():
    multem = pytest.importorskip("multem")
    if not hasattr(multem.AtomList, "from_arrays"):
        pytest.skip("this python-multem has no AtomList.from_arrays")
    a = atoms(300, seed=4)
    ions = a.to_multem(charges=True)
    neutral = a.to_multem(charges=False)
    assert sorted({at[7] for at in ions}) == sorted(set(a.data["charge"].astype(int)))
    assert {at[7] for at in neutral} == {0}
    # everything but the charge is unchanged
    assert all(x[:7] == y[:7] for x, y in zip(ions, neutral))
    # the default keeps the charges, as before
    assert all(x == y for x, y in zip(a.to_multem(), ions))
