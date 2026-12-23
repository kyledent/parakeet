#
# test_molecule_inelastic.py
#
# simulation.molecule_inelastic_mfp_A: the exit wave records each frame's
# projected molecule volume, and the zero_loss and plasmon unfiltered models
# add the molecules' own inelastic path and take off the ice they displace.
#
import numpy as np
import pandas as pd
import pytest
import yaml

from parakeet.simulate.engine import atom_volumes, molecule_path_map


class _Atoms:
    def __init__(self, **cols):
        self.data = pd.DataFrame(cols)


def test_path_map_conserves_volume_and_places_atoms():
    atoms = _Atoms(
        atomic_number=[6, 8],
        x=[12.5, 31.0],
        y=[5.5, 20.2],
        z=[0.0, 0.0],
        volume=[20.0, 0.0],  # the second takes the protein default
    )
    v, n_default = atom_volumes(atoms)
    assert n_default == 1 and v[0] == 20.0 and v[1] > 0
    px = 2.0
    # shifted by +4 A; the map starts at simulation pixel 2 (4 A)
    m = molecule_path_map(atoms, 4.0, 4.0, px, 2, (16, 24))
    assert m.dtype == np.float32
    assert m.sum() * px**2 == pytest.approx(v.sum(), rel=1e-6)
    assert m[int(5.5 // px), int(12.5 // px)] * px**2 == pytest.approx(20.0)
    assert m[int(20.2 // px), int(31.0 // px)] * px**2 == pytest.approx(v[1], rel=1e-6)


def test_path_map_spread_keeps_volume():
    atoms = _Atoms(atomic_number=[6], x=[20.0], y=[20.0], z=[0.0], volume=[20.0])
    sharp = molecule_path_map(atoms, 0, 0, 1.0, 0, (40, 40))
    wide = molecule_path_map(atoms, 0, 0, 1.0, 0, (40, 40), sigma_A=2.0)
    assert wide.sum() == pytest.approx(sharp.sum(), rel=1e-5)
    assert wide.max() < sharp.max()


def test_path_map_empty():
    atoms = _Atoms(atomic_number=[], x=[], y=[], z=[], volume=[])
    assert not molecule_path_map(atoms, 0, 0, 1.0, 0, (4, 4)).any()


def test_nucleic_atoms_from_volumes():
    import parakeet.sample as ps
    from parakeet.simulate.engine import nucleic_atoms

    rows = [
        (6, ps.atom_volume(12.011, "protein", True), False),
        (8, ps.atom_volume(15.999, "protein", False), False),
        (6, ps.atom_volume(12.011, "nucleic", True), True),
        (15, ps.atom_volume(30.974, "nucleic", True), True),
        (1, ps.atom_volume(1.008, "nucleic", False), True),
        (1, ps.atom_volume(1.008, "protein", False), False),
        (6, 0.0, False),  # no volume: the protein default
        (20, ps.atom_volume(40.078, "other", False), False),
    ]
    atoms = _Atoms(
        atomic_number=[r[0] for r in rows],
        x=[0.0] * len(rows),
        y=[0.0] * len(rows),
        z=[0.0] * len(rows),
        volume=[r[1] for r in rows],
    )
    assert nucleic_atoms(atoms).tolist() == [r[2] for r in rows]
    bad = _Atoms(
        atomic_number=[6], x=[0.0], y=[0.0], z=[0.0], volume=[12.011 * 1.66054 * 0.65]
    )
    with pytest.raises(ValueError, match="neither class"):
        nucleic_atoms(bad)


def test_ratio_config_rules():
    import parakeet.config

    s = parakeet.config.Simulation(
        molecule_inelastic_ratio={"protein": 0.61, "nucleic": 0.52}
    )
    assert s.molecule_inelastic_ratio == {"protein": 0.61, "nucleic": 0.52}
    with pytest.raises(ValueError):
        parakeet.config.Simulation(molecule_inelastic_ratio={"protein": 0.61})
    with pytest.raises(ValueError):
        parakeet.config.Simulation(
            molecule_inelastic_ratio={"protein": 0.61, "nucleic": 0.0}
        )
    with pytest.raises(ValueError):
        parakeet.config.Simulation(
            molecule_inelastic_ratio={"protein": 0.61, "nucleic": 0.52},
            molecule_inelastic_mfp_A=2000.0,
        )


multem = pytest.importorskip("multem")

import parakeet.io  # noqa: E402
import parakeet.sample  # noqa: E402
import parakeet.simulate  # noqa: E402

from test_full_ctf import _optics  # noqa: E402


def _exit_wave(tmp_path, mfp_mol, ratio=None, elastic=False):
    n, px = 64, 1.0
    field = n * px
    rng = np.random.default_rng(3)
    xyz = rng.uniform([8, 8, 40], [field - 8, field - 8, 60], size=(60, 3))
    lines = [
        "ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n"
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
        "simulation": {
            "ice": False,
            "margin": 0,
            "padding": 8,
            "molecule_inelastic_mfp_A": mfp_mol,
            "molecule_inelastic_ratio": ratio,
            "molecule_elastic_out": elastic,
        },
        "multiprocessing": {"device": "cpu", "nproc": 1},
        "output": {"dtype": "float32"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    sample = str(tmp_path / "sample.h5")
    parakeet.sample.new(str(path), sample)
    parakeet.simulate.exit_wave(str(path), sample, str(tmp_path / "exit_wave.h5"))
    return config, sample


def _with(config, **sim):
    config = yaml.safe_load(yaml.safe_dump(config))
    config["simulation"].update(sim)
    return config


def test_exit_wave_records_the_molecule_volume(tmp_path):
    config, sample = _exit_wave(tmp_path, 1000.0)
    ew = parakeet.io.open(str(tmp_path / "exit_wave.h5"))
    path = parakeet.io.read_extra(ew, "molecule_path_A", 0)
    assert path is not None and path.shape == ew.data.shape[1:]
    s = parakeet.sample.load(sample)
    total = atom_volumes(s.get_atoms())[0].sum()
    assert path.sum() * 1.0**2 == pytest.approx(total, rel=1e-5)


def test_zero_loss_molecules(tmp_path):
    from parakeet.inelastic import MEAN_FREE_PATH

    # a molecule mfp equal to the ice's changes nothing; a short one darkens
    config, _ = _exit_wave(tmp_path, float(MEAN_FREE_PATH))
    plain = _with(config, inelastic_model="zero_loss", molecule_inelastic_mfp_A=None)
    same = _with(config, inelastic_model="zero_loss")
    short = _with(config, inelastic_model="zero_loss", molecule_inelastic_mfp_A=20.0)
    a = _optics(tmp_path, plain, "plain")
    b = _optics(tmp_path, same, "same")
    c = _optics(tmp_path, short, "short")
    assert np.allclose(a, b, rtol=1e-6, atol=1e-7)
    assert c.mean() < a.mean()


def test_plasmon_molecules_keep_electrons(tmp_path):
    config, _ = _exit_wave(tmp_path, 20.0)
    base = _with(
        config,
        inelastic_model="unfiltered",
        unfiltered_spectrum="plasmon",
        molecule_inelastic_mfp_A=None,
    )
    mol = _with(config, inelastic_model="unfiltered", unfiltered_spectrum="plasmon")
    a = _optics(tmp_path, base, "base", c_c=2.7)
    b = _optics(tmp_path, mol, "mol", c_c=2.7)
    assert b.mean() == pytest.approx(a.mean(), rel=1e-3)
    assert not np.allclose(a, b)


def test_landau_refuses(tmp_path):
    config, _ = _exit_wave(tmp_path, 1000.0)
    landau = _with(config, inelastic_model="unfiltered")
    with pytest.raises(ValueError, match="molecule_inelastic_mfp_A"):
        _optics(tmp_path, landau, "landau")


def test_ratio_matches_one_length_for_protein(tmp_path):
    from parakeet.inelastic import MEAN_FREE_PATH

    r = 0.61
    config, _ = _exit_wave(tmp_path, None, ratio={"protein": r, "nucleic": 0.52})
    ew = parakeet.io.open(str(tmp_path / "exit_wave.h5"))
    p_prot = parakeet.io.read_extra(ew, "molecule_path_protein_A", 0)
    p_nuc = parakeet.io.read_extra(ew, "molecule_path_nucleic_A", 0)
    assert p_prot.sum() > 0 and not p_nuc.any()  # an all-alanine model
    by_ratio = _optics(tmp_path, _with(config, inelastic_model="zero_loss"), "ratio")
    # the same frame with the equivalent single length (the exit wave's own path map is
    # not needed for that rule: write a second exit wave)
    (tmp_path / "one").mkdir()
    config1, _ = _exit_wave(tmp_path / "one", r * float(MEAN_FREE_PATH))
    by_length = _optics(
        tmp_path / "one", _with(config1, inelastic_model="zero_loss"), "len"
    )
    assert np.allclose(by_ratio, by_length, rtol=1e-6, atol=1e-7)


def test_element_maps_count_the_atoms():
    from parakeet.simulate.engine import molecule_element_maps

    atoms = _Atoms(
        atomic_number=[6, 6, 8],
        x=[10.0, 11.0, 20.0],
        y=[10.0, 10.0, 20.0],
        z=[0.0] * 3,
        volume=[1.0, 1.0, 1.0],
    )
    m = molecule_element_maps(atoms, 0.0, 0.0, 2.0, 0, (16, 16), sigma_A=2.0)
    assert sorted(m) == [6, 8]
    assert m[6].sum() * 4.0 == pytest.approx(2.0, rel=1e-5)
    assert m[8].sum() * 4.0 == pytest.approx(1.0, rel=1e-5)


def test_exit_wave_records_element_maps(tmp_path):
    config, sample = _exit_wave(tmp_path, None, elastic=True)
    ew = parakeet.io.open(str(tmp_path / "exit_wave.h5"))
    c = parakeet.io.read_extra(ew, "molecule_atoms_Z6_per_A2", 0)
    path = parakeet.io.read_extra(ew, "molecule_path_all_A", 0)
    assert c is not None and path is not None
    s = parakeet.sample.load(sample)
    assert c.sum() == pytest.approx(60.0, rel=1e-5)  # 60 alanine CA atoms, 1 A pixels
    assert path.sum() == pytest.approx(atom_volumes(s.get_atoms())[0].sum(), rel=1e-5)
