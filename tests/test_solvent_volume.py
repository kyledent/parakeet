#
# test_solvent_volume.py
#
# Copyright (C) 2026 Diamond Light Source and Rosalind Franklin Institute
#
# This code is distributed under the GPLv3 license, a copy of
# which is included in the root directory of this package.
#
import numpy as np
import pandas
import pytest

import parakeet.sample
import parakeet.simulate.engine as engine
from parakeet.sample import AtomData


def test_residue_classes():
    assert parakeet.sample.residue_volume_class("ALA") == "protein"
    assert parakeet.sample.residue_volume_class("G") == "nucleic"
    assert parakeet.sample.residue_volume_class("DA") == "nucleic"
    assert parakeet.sample.residue_volume_class("HOH") == "other"


def test_atom_volume_formula():
    # vbar * (m + h * m_H) * 1.66054
    assert parakeet.sample.atom_volume(12.011, "protein") == pytest.approx(
        0.73 * (12.011 + 1.008) * 1.66054
    )
    assert parakeet.sample.atom_volume(30.974, "nucleic") == pytest.approx(
        0.55 * (30.974 + 0.5 * 1.008) * 1.66054
    )
    assert parakeet.sample.atom_volume(
        12.011, "protein", implicit_h=False
    ) == pytest.approx(0.73 * 12.011 * 1.66054)


def test_default_volumes():
    v = parakeet.sample.default_volumes(np.array([6, 26]))
    assert v[0] == pytest.approx(0.73 * (12.011 + 1.008) * 1.66054, rel=1e-4)
    assert v[1] == pytest.approx(0.73 * 55.845 * 1.66054, rel=1e-4)


def test_atomdata_kwargs_without_volume():
    a = AtomData(
        atomic_number=[6, 7],
        x=[0, 1],
        y=[0, 1],
        z=[0, 1],
        sigma=[0.1, 0.1],
        occupancy=[1, 1],
        charge=[0, 0],
        group=[-1, -1],
    )
    assert list(a.data["volume"]) == [0, 0]


def test_gemmi_atoms_carry_volumes(tmp_path):
    gemmi = pytest.importorskip("gemmi")
    st = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for name, el in (("ALA", "C"), ("G", "P")):
        r = gemmi.Residue()
        r.name = name
        a = gemmi.Atom()
        a.name = el
        a.element = gemmi.Element(el)
        r.add_atom(a)
        chain.add_residue(r)
    model.add_chain(chain)
    st.add_model(model)
    data = AtomData.from_gemmi_structure(st).data
    assert data["volume"].iloc[0] == pytest.approx(
        parakeet.sample.atom_volume(12.011, "protein"), rel=1e-4
    )
    assert data["volume"].iloc[1] == pytest.approx(
        parakeet.sample.atom_volume(30.974, "nucleic"), rel=1e-4
    )


class Capture:
    def __init__(self):
        self.calls = []

    def set_solvent_volume(self, sigma, x, y, z, v):
        self.calls.append(
            (sigma, np.asarray(x), np.asarray(y), np.asarray(z), np.asarray(v))
        )


@pytest.fixture
def engine_has_volume(monkeypatch):
    monkeypatch.setattr(engine, "require_engine_features", lambda *a, **k: None)


def test_set_solvent_volume_passes_points_and_defaults(engine_has_volume):
    d = pandas.DataFrame(
        {
            "atomic_number": [6, 8],
            "x": [1.0, 2.0],
            "y": [3.0, 4.0],
            "z": [5.0, 6.0],
            "volume": [10.0, 0.0],
        }
    )
    m = Capture()
    engine.set_solvent_volume(m, AtomData(data=d), {"solvent_displacement": "volume"})
    sigma, x, y, z, v = m.calls[0]
    assert sigma == engine.SOLVENT_VOLUME_SIGMA_A
    assert list(x) == [1.0, 2.0] and list(z) == [5.0, 6.0]
    assert v[0] == 10.0
    assert v[1] == pytest.approx(parakeet.sample.default_volumes(np.array([8]))[0])


def test_set_solvent_volume_no_atoms_still_sets_the_rule(engine_has_volume):
    m = Capture()
    engine.set_solvent_volume(m, AtomData(data=pandas.DataFrame()), {})
    assert len(m.calls) == 1 and len(m.calls[0][4]) == 0


def test_legacy_sets_nothing(engine_has_volume):
    m = Capture()
    engine.set_solvent_volume(m, None, {"solvent_displacement": "legacy"})
    assert m.calls == []
