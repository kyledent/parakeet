#!/usr/bin/env python3
"""
Solvent displacement under atoms in GRF ice: a known-answer test (see PREREG.md).

With simulation.ice on, the engine keeps a third of the ice field wherever an
atom's potential is positive. This builds one particle three ways in the same
box -- in vacuum (V), in explicit packed water with the water it occupies
removed (E), and in GRF ice (G) -- plus the two media alone (W, I), projects
each with `parakeet simulate potential`, and compares the particle's integrated
excess projected potential.

    displacement.py --particle 6SKK.cif.gz --name 6SKK --outdir DIR --json out.json
        [--angpix 1.06 2.0] [--dcut 2.8] [--dcut-sens 2.4 3.2] [--orientations 2]

All atoms are written with charge 0 (the engine renders charged atoms as ions)
and the same sigma, so the arms differ only in their medium.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import gemmi
import mrcfile
import numpy as np
import pandas
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import parakeet.sample
import parakeet.simulate
from parakeet.sample import AtomData
try:                                            # Parakeet with per-atom volumes (solvent_displacement "volume")
    from parakeet.sample import atom_volume
except ImportError:                             # older Parakeet: volumes unused
    def atom_volume(mass, cls, implicit_h=True):
        return 0.0

SIGMA = 0.085
MARGIN_A = 60.0          # water on each side of the particle's bounding sphere
SLICE_A = 3.0
VP_A3_PER_DA = 1.21      # partial specific volume 0.73 cm^3/g
H_MASS = 1.008


def read_particle(path):
    """Heavy atoms of the model (no water, no H): atomic numbers, xyz, mass in Da."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_waters()
    z, xyz, vol, mass = [], [], [], {"protein": 0.0, "nucleic": 0.0, "other": 0.0}
    nh = {"protein": 0, "nucleic": 0, "other": 0}
    for ch in st[0]:
        for res in ch:
            info = gemmi.find_tabulated_residue(res.name)
            cls = ("protein" if info is not None and info.is_amino_acid() else
                   "nucleic" if info is not None and info.is_nucleic_acid() else "other")
            for at in res:
                z.append(at.element.atomic_number)
                xyz.append(at.pos.tolist())
                mass[cls] += at.element.weight
                nh[cls] += 1
                vol.append(atom_volume(at.element.weight, cls))
    z = np.asarray(z, dtype=np.uint8)
    xyz = np.asarray(xyz, dtype=np.float64)
    PARTICLE_VOLUME[:] = vol                      # Parakeet's own per-atom volumes (the engine's input)
    return z, xyz - xyz.mean(axis=0), mass, nh


PARTICLE_VOLUME = []    # per-atom displaced volume of the particle, in read order (read_particle)


def atom_frame(z, xyz, volume=None):
    """A frame in AtomData's own column order; volume (A^3 per atom) where Parakeet has the column."""
    n = len(z)
    cols = {
        "atomic_number": z,
        "x": xyz[:, 0],
        "y": xyz[:, 1],
        "z": xyz[:, 2],
        "sigma": np.full(n, SIGMA),
        "occupancy": np.ones(n),
        "charge": np.zeros(n),
        "group": np.full(n, -1),
        "volume": np.zeros(n) if volume is None else np.asarray(volume, float),
    }
    return pandas.DataFrame({k: np.asarray(cols[k]).astype(t) for k, t in AtomData.column_data.items()})


SOLVENT = {}            # simulation.solvent_displacement / solvent_envelope_tau_V for the GRF arms (--solvent, --tau)


def config(box, angpix, grf, seed=None, explicit_water=False, tau=None):
    nx = int(round(box / angpix))
    return {
        "microscope": {
            "beam": {"energy": 300, "electrons_per_angstrom": 30.0},
            "lens": {"c_10": -20000, "c_30": 2.7, "c_c": 2.7},
            "detector": {"nx": nx, "ny": nx, "pixel_size": angpix},
        },
        "sample": {
            "box": [box, box, box],
            "centre": [box / 2, box / 2, box / 2],
            "shape": {"type": "cuboid",
                      "cuboid": {"length_x": box, "length_y": box, "length_z": box}},
            **({"ice": {"generate": True, "density": 940.0, "pack": True}} if explicit_water else {}),
        },
        "scan": {"mode": "still", "num_images": 1},
        "simulation": {
            "ice": bool(grf),
            "slice_thickness": SLICE_A,
            "margin": 0,
            "allow_uncalibrated_sampling": True,
            **({"seed": int(seed)} if seed is not None else {}),
            **(SOLVENT if grf else {}),
            **({"solvent_envelope_tau_V": float(tau)} if (grf and tau is not None) else {}),
        },
        "multiprocessing": {"device": "gpu", "nproc": 1, "gpu_id": [0]},
    }


def water_atoms(box, d):
    """Parakeet's hard-sphere packed water filling the box, as (O xyz, H1 xyz, H2 xyz)."""
    d.mkdir(parents=True, exist_ok=True)
    cfg = d / "c.yaml"
    cfg.write_text(yaml.safe_dump(config(box, 2.0, False, explicit_water=True), sort_keys=False))
    parakeet.sample.new(str(cfg), str(d / "water.h5"))
    data = parakeet.sample.load(str(d / "water.h5")).get_atoms().data
    xyz = data[["x", "y", "z"]].to_numpy(np.float64)
    zz = data["atomic_number"].to_numpy()
    O, H = xyz[zz == 8], xyz[zz == 1]
    if len(H) != 2 * len(O) or np.any((zz != 8) & (zz != 1)):
        raise RuntimeError("water sample is not O + 2H: %d O, %d H" % (len(O), len(H)))
    # pair each H with its O (O-H 0.96 A; packed O-O >= ~2.5 A, so the nearest O is the parent)
    dist, owner = cKDTree(O).query(H)
    if dist.max() > 1.2 or np.any(np.bincount(owner, minlength=len(O)) != 2):
        raise RuntimeError("H-O pairing failed: max O-H %.3f A" % dist.max())
    return O, H, owner


def solvated(O, H, owner, pxyz, dcut):
    """Water with every molecule whose O lies within dcut of a particle atom removed (whole molecules)."""
    near = cKDTree(pxyz).query(O, distance_upper_bound=dcut)[0] < dcut
    keep_o = ~near
    keep_h = keep_o[owner]
    z = np.concatenate([np.full(keep_o.sum(), 8), np.full(keep_h.sum(), 1)]).astype(np.uint8)
    return z, np.concatenate([O[keep_o], H[keep_h]]), int(near.sum())


def project(box, angpix, grf, seed, atoms, d, tau=None):
    """`parakeet simulate potential` of the given atoms; returns P (sum of slices, V*A per pixel)."""
    d.mkdir(parents=True, exist_ok=True)
    cfg = d / "c.yaml"
    cfg.write_text(yaml.safe_dump(config(box, angpix, grf, seed, tau=tau), sort_keys=False))
    # an empty-box sample, then the atoms
    parakeet.sample.new(str(cfg), str(d / "s.h5"))
    if atoms is not None:
        s = parakeet.sample.load(str(d / "s.h5"), mode="r+")
        s.add_atoms(AtomData(data=atom_frame(*atoms)))   # (z, xyz) or (z, xyz, volume)
        del s
    parakeet.simulate.potential(str(cfg), str(d / "s.h5"), str(d / "potential"))
    slices = sorted(d.glob("potential_*.mrc"))
    if not slices:
        raise RuntimeError("no potential slices in %s" % d)
    P, n_slices = None, 0
    for f in slices:                      # one stack (n_slices, ny, nx), or one file per slice
        a = mrcfile.read(str(f)).astype(np.float64)
        if a.ndim == 3:
            n_slices += a.shape[0]
            a = a.sum(axis=0)
        else:
            n_slices += 1
        P = a if P is None else P + a
    mrcfile.write(str(d / "projection.mrc"), P.astype(np.float32), overwrite=True)
    return P, n_slices


def measure(P, angpix, r_xy, edge_px=8):
    n = P.shape[0]
    c = (np.arange(n) + 0.5) * angpix - n * angpix / 2
    r = np.hypot(c[None, :], c[:, None])
    inner = edge_px <= np.arange(n)
    inner = inner & (np.arange(n) < n - edge_px)
    edge_ok = inner[None, :] & inner[:, None]
    bgmask = (r > r_xy + 30.0) & edge_ok
    b = float(P[bgmask].mean())
    disc = r < r_xy + 15.0
    delta = float((P[disc] - b).sum() * angpix ** 2)
    bins = np.arange(0, r_xy + 40.0, 1.0)
    idx = np.digitize(r.ravel(), bins) - 1
    ex = (P - b).ravel()
    prof = [float(ex[idx == i].mean()) if np.any(idx == i) else None for i in range(len(bins) - 1)]
    return {"b": b, "n_bg_px": int(bgmask.sum()), "delta_VA3": delta, "profile_r_A": bins[:-1].tolist(),
            "profile": prof}


def calibrate(a, rec, z, xyz0, box, centre, out):
    """Amendment 4: V_G/V_p of one particle against solvent_envelope_tau_V (arms V, I, G; paired G - I)."""
    rng = np.random.default_rng(20261203)
    rots = [np.zeros(3)] + [Rotation.random(random_state=rng.integers(1 << 31)).as_rotvec()
                            for _ in range(a.orientations - 1)]
    for angpix in a.angpix:
        for k, rv in enumerate(rots):
            pxyz = Rotation.from_rotvec(rv).apply(xyz0) + centre
            r_xy = float(np.hypot(*(pxyz[:, :2] - centre[:2]).T).max())
            seed = 3000 + k
            PV, ns = project(box, angpix, False, None, (z, pxyz), out / ("V_k%d_%g" % (k, angpix)))
            PI, _ = project(box, angpix, True, seed, None, out / ("I_k%d_%g" % (k, angpix)),
                            tau=a.calibrate_taus[0])
            n = PV.shape[0]
            c = (np.arange(n) + 0.5) * angpix - n * angpix / 2
            r = np.hypot(c[None, :], c[:, None])
            disc = r < r_xy + 15.0
            i = np.arange(n)
            edge = (i >= 8) & (i < n - 8)
            far = (r > r_xy + 30.0) & edge[None, :] & edge[:, None]
            dV = float(PV[disc].sum() * angpix ** 2)
            wI = float(PI[far].mean()) / box
            for tau in a.calibrate_taus:
                PG, _ = project(box, angpix, True, seed, (z, pxyz), out / ("G_k%d_%g_tau%g" % (k, angpix, tau)),
                                tau=tau)
                D = PG - PI
                dG = float(D[disc].sum() * angpix ** 2)
                m = {"arm": "G", "k": k, "angpix": angpix, "tau_V": tau, "delta_V": dV, "delta_G": dG,
                     "w_I": wI, "far_mean_G_minus_I": float(D[far].mean()), "r_xy_A": r_xy}
                rec["runs"].append(m)
                print("   %g A/px k%d tau %.2f V: delta_G %.4g, delta_V %.4g, w_I %.4f, far %.4f"
                      % (angpix, k, tau, dG, dV, wI, m["far_mean_G_minus_I"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particle", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--angpix", type=float, nargs="+", default=[1.06, 2.0])
    ap.add_argument("--dcut", type=float, default=2.8)
    ap.add_argument("--dcut-sens", type=float, nargs="*", default=[2.0, 2.2, 2.4, 2.6, 3.0])
    ap.add_argument("--orientations", type=int, default=2)
    ap.add_argument("--waters", type=int, default=2, help="independent water packings (Amendment 2)")
    ap.add_argument("--solvent", choices=["volume", "envelope", "legacy"], default=None,
                    help="simulation.solvent_displacement for the GRF arms (default: the engine's own default)")
    ap.add_argument("--calibrate-taus", type=float, nargs="*", default=None,
                    help="calibration only (Amendment 4): arms V, I, G with solvent_envelope_tau_V swept over these")
    a = ap.parse_args()
    if a.solvent:
        SOLVENT["solvent_displacement"] = a.solvent

    out = Path(a.outdir) / a.name
    z, xyz0, mass_by, nh_by = read_particle(a.particle)
    mass = sum(mass_by.values())
    r3 = float(np.linalg.norm(xyz0, axis=1).max())
    box = float(math.ceil((2 * r3 + 2 * MARGIN_A) / 10.0) * 10.0)
    centre = np.full(3, box / 2)
    n_heavy = len(z)
    m_with_h = mass + n_heavy * H_MASS
    rec = {"particle": a.name, "file": Path(a.particle).name, "n_heavy_atoms": n_heavy,
           "mass_heavy_Da": mass, "mass_with_1H_per_heavy_Da": m_with_h,
           "V_p_A3": m_with_h * VP_A3_PER_DA,
           "mass_heavy_by_class_Da": mass_by, "n_heavy_by_class": nh_by, "r_max_3d_A": r3, "box_A": box, "dcut_A": a.dcut,
           "slice_A": SLICE_A, "sigma": SIGMA, "orientations": [], "runs": []}
    print("== %s: %d heavy atoms, %.0f kDa (+1H/heavy %.0f kDa), r_max %.1f A, box %.0f A"
          % (a.name, n_heavy, mass / 1e3, m_with_h / 1e3, r3, box), flush=True)

    t0 = time.time()
    if a.calibrate_taus:
        rec["solvent"] = dict(SOLVENT)
        calibrate(a, rec, z, xyz0, box, centre, out)
        Path(a.json).write_text(json.dumps(rec, indent=1))
        print("TOTAL %.0f s" % (time.time() - t0))
        return
    rng = np.random.default_rng(20261203)
    rots = [np.zeros(3)] + [Rotation.random(random_state=rng.integers(1 << 31)).as_rotvec()
                            for _ in range(a.orientations - 1)]
    rec["n_water"] = []
    # Amendment 2: two independent water packings; every arm paired with its own medium (same water / same seed)
    for wr in range(a.waters):
        np.random.seed(1 + wr)                       # the water rotations; the packer draws its own positions
        O, H, owner = water_atoms(box, out / ("water%d" % wr))
        rec["n_water"].append(int(len(O)))
        print("   water %d: %d molecules, packed in %.0f s" % (wr, len(O), time.time() - t0), flush=True)
        wz = np.concatenate([np.full(len(O), 8), np.full(len(H), 1)]).astype(np.uint8)
        for angpix in a.angpix:
            P, ns = project(box, angpix, False, None, (wz, np.concatenate([O, H])),
                            out / ("W_w%d_%g" % (wr, angpix)))
            m = measure(P, angpix, 0.0)
            m.pop("profile"); m.pop("profile_r_A")
            m.update({"arm": "W", "w": wr, "angpix": angpix, "n_slices": ns, "w_V": m["b"] / box})
            rec["runs"].append(m)
            print("   %g A/px W w%d: b %.3f V*A, w %.4f V" % (angpix, wr, m["b"], m["w_V"]), flush=True)
            for k, rv in enumerate(rots):
                pxyz = Rotation.from_rotvec(rv).apply(xyz0) + centre
                r_xy = float(np.hypot(*(pxyz[:, :2] - centre[:2]).T).max())
                if angpix == a.angpix[0] and wr == 0:
                    rec["orientations"].append({"k": k, "rotvec": rv.tolist(), "r_xy_A": r_xy})
                seed = 2000 + 10 * wr + k
                arms = [("I", True, None, seed), ("G", True, (z, pxyz, np.asarray(PARTICLE_VOLUME)), seed)]
                if wr == 0:
                    arms.append(("V", False, (z, pxyz), None))
                for dc in [a.dcut] + list(a.dcut_sens):      # Amendment 1: the sweep at every orientation
                    sz, sxyz, nrem = solvated(O, H, owner, pxyz, dc)
                    arms.append((("E" if dc == a.dcut else "E%g" % dc), False,
                                 (np.concatenate([sz, z]), np.concatenate([sxyz, pxyz])), None))
                    rec.setdefault("removed_waters", {})["w%d_k%d_d%g" % (wr, k, dc)] = nrem
                for arm, grf, atoms, sd in arms:
                    t1 = time.time()
                    d = out / (("%s_k%d_%g" % (arm, k, angpix)) if arm == "V"
                               else ("%s_w%d_k%d_%g" % (arm, wr, k, angpix)))
                    P, ns = project(box, angpix, grf, sd, atoms, d)
                    m = measure(P, angpix, r_xy)
                    m.update({"arm": arm, "w": None if arm == "V" else wr, "k": k, "angpix": angpix,
                              "seed": sd, "n_slices": ns, "r_xy_A": r_xy, "seconds": time.time() - t1})
                    rec["runs"].append(m)
                    print("   %g A/px w%d k%d %-5s delta %.4g V*A^3  b %.3f  (%.0f s)"
                          % (angpix, wr, k, arm, m["delta_VA3"], m["b"], m["seconds"]), flush=True)
    Path(a.json).write_text(json.dumps(rec, indent=1))
    print("TOTAL %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
