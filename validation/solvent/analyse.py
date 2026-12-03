#!/usr/bin/env python3
"""
Analyse displacement.py's output by PREREG.md Amendment 1.

    analyse.py --results DIR [--results DIR2 ...] --out OUTDIR

DIR holds <particle>.json and out/<particle>/<arm>_k<k>_<angpix>/projection.mrc. Writes OUTDIR/summary.json,
OUTDIR/summary.md and OUTDIR/fig_profiles.png.
"""

import argparse
import json
from pathlib import Path

import mrcfile
import numpy as np
from scipy import ndimage

DA_TO_A3 = 1.66054                      # 1 cm^3/g = 1.66054 A^3/Da
VBAR = {"protein": 0.73, "nucleic": 0.55, "other": 0.73}
H_PER_HEAVY = {"protein": 1.0, "nucleic": 0.5, "other": 0.0}
H_MASS = 1.008


def v_p(rec):
    """Partial-specific volume of the particle, by composition (A^3)."""
    v = 0.0
    for c, m in rec["mass_heavy_by_class_Da"].items():
        m_h = m + rec["n_heavy_by_class"][c] * H_PER_HEAVY[c] * H_MASS
        v += m_h * VBAR[c] * DA_TO_A3
    return v


def proj(res, name, arm, angpix, w=None, k=None):
    tag = arm + ("_w%d" % w if w is not None else "") + ("_k%d" % k if k is not None else "") + "_%g" % angpix
    return mrcfile.read(str(res / "out" / name / tag / "projection.mrc")).astype(np.float64)


def analyse_one(res, rec, angpix, w, k):
    """Amendment 2: every arm paired with its own medium (same water packing / same GRF seed)."""
    name, box = rec["particle"], rec["box_A"]
    runs = {(r["arm"], r.get("w"), r.get("k"), r["angpix"]): r for r in rec["runs"]}
    Vp = v_p(rec)
    r_xy = runs[("V", None, k, angpix)]["r_xy_A"]
    wW = runs[("W", w, None, angpix)]["w_V"]
    wI = runs[("I", w, k, angpix)]["b"] / box
    PV, PW = proj(res, name, "V", angpix, k=k), proj(res, name, "W", angpix, w=w)
    PI, PG = proj(res, name, "I", angpix, w, k), proj(res, name, "G", angpix, w, k)
    n = PV.shape[0]
    c = (np.arange(n) + 0.5) * angpix - n * angpix / 2
    r = np.hypot(c[None, :], c[:, None])
    i = np.arange(n)
    edge = (i >= 8) & (i < n - 8)
    far = (r > r_xy + 30.0) & edge[None, :] & edge[:, None]
    disc = r < r_xy + 15.0
    px2 = angpix ** 2
    dV = float(PV[disc].sum() * px2)
    DG = PG - PI
    dG = float(DG[disc].sum() * px2)
    e_arms = sorted((float(a[1:]) if len(a) > 1 else rec["dcut_A"], a) for (a, ww, kk, ap) in runs
                    if a.startswith("E") and ww == w and kk == k and ap == angpix)
    DE = {dc: proj(res, name, a, angpix, w, k) - PW for dc, a in e_arms}
    dcs = np.array([dc for dc, _ in e_arms])
    dE = np.array([DE[dc][disc].sum() * px2 for dc in dcs])
    vE = (dV - dE) / (wW * Vp)
    K4 = max([abs(float(DG[far].mean()))] + [abs(float(DE[dc][far].mean())) for dc in dcs])
    out = {"particle": name, "angpix": angpix, "w": w, "k": k, "V_p_A3": Vp, "w_W": wW, "w_I": wI,
           "delta_V": dV, "delta_G": dG, "delta_ref": dV - wW * Vp, "R_int": dG / (dV - wW * Vp),
           "VG_over_Vp": (dV - dG) / (wI * Vp), "R_prereg_dcut2.8": dG / float(dE[dcs == rec["dcut_A"]][0]),
           "dcut_sweep": dcs.tolist(), "delta_E": dE.tolist(), "VE_over_Vp": vE.tolist(),
           "K3": bool(4.3 <= wW <= 4.8 and 4.3 <= wI <= 4.8), "K4_far_mean_VA": K4, "K4": bool(K4 < 0.05)}
    j = int(np.searchsorted(vE, 1.0))
    if j == 0 or j == len(vE):
        out["K2prime"] = False
        return out, None
    t = (1.0 - vE[j - 1]) / (vE[j] - vE[j - 1])
    out["dcut_star"] = float(dcs[j - 1] + t * (dcs[j] - dcs[j - 1]))
    out["K2prime"] = True
    DEs = DE[dcs[j - 1]] + t * (DE[dcs[j]] - DE[dcs[j - 1]])
    m_in = PV > 0.2 * np.percentile(PV, 99)
    rpx = int(round(5.0 / angpix))
    yy, xx = np.mgrid[-rpx:rpx + 1, -rpx:rpx + 1]
    shell = ndimage.binary_dilation(m_in, structure=(xx ** 2 + yy ** 2) <= rpx ** 2) & ~m_in
    gi, ei = DG[m_in].mean(), DEs[m_in].mean()
    gs, es = DG[shell].mean(), DEs[shell].mean()
    out.update({"n_core_px": int(m_in.sum()), "n_shell_px": int(shell.sum()),
                "core_G": float(gi), "core_Estar": float(ei), "X_in": float(gi / ei - 1.0),
                "shell_G": float(gs), "shell_Estar": float(es), "halo_VA": float(gs - es),
                "halo_over_wL": float((gs - es) / (wW * box))})
    bins = np.arange(0, box / 2, 3.0)
    idx = np.digitize(r.ravel(), bins) - 1
    prof = {}
    for lab, D in (("G", DG), ("E*", DEs)):
        e = D.ravel()
        prof[lab] = [float(e[idx == q].mean()) if np.any(idx == q) else np.nan for q in range(len(bins) - 1)]
    return out, {"r": bins[:-1] + 1.5, **prof}


def calibration(rec):
    """Amendment 4: V_G/V_p against tau, and the tau where it is 1 (mean over orientations, interpolated)."""
    Vp = v_p(rec)
    out = {"particle": rec["particle"], "calibration": True, "V_p_A3": Vp, "by_tau": []}
    for angpix in sorted({r["angpix"] for r in rec["runs"]}):
        taus = sorted({r["tau_V"] for r in rec["runs"] if r["angpix"] == angpix})
        vals = []
        for t in taus:
            rs = [r for r in rec["runs"] if r["angpix"] == angpix and r["tau_V"] == t]
            v = [(r["delta_V"] - r["delta_G"]) / (r["w_I"] * Vp) for r in rs]
            vals.append(float(np.mean(v)))
            out["by_tau"].append({"angpix": angpix, "tau_V": t, "VG_over_Vp": float(np.mean(v)),
                                  "floor": float(max(v) - min(v)),
                                  "far_max": float(max(abs(r["far_mean_G_minus_I"]) for r in rs))})
        vals = np.array(vals)
        # V_G/V_p falls as tau rises (a higher threshold, a smaller envelope)
        j = int(np.searchsorted(-vals, -1.0))
        if 0 < j < len(vals):
            t = (1.0 - vals[j - 1]) / (vals[j] - vals[j - 1])
            out["tau_star_%g" % angpix] = float(taus[j - 1] + t * (taus[j] - taus[j - 1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profiles = [], {}
    for res in map(Path, a.results):
        for jf in sorted(res.glob("*.json")):
            rec = json.loads(jf.read_text())
            if any("tau_V" in r for r in rec["runs"]):
                rows.append(calibration(rec))
                continue
            angs = sorted({r["angpix"] for r in rec["runs"]})
            ws = sorted({r["w"] for r in rec["runs"] if r.get("w") is not None})
            ks = sorted({r["k"] for r in rec["runs"] if r.get("k") is not None})
            for angpix in angs:
                per = []
                for w in ws:
                    for k in ks:
                        o, p = analyse_one(res, rec, angpix, w, k)
                        per.append(o)
                        if p is not None and w == 0 and k == 0:
                            profiles[(rec["particle"], angpix)] = p
                dVs = [o["delta_V"] for o in per]
                summ = {"particle": rec["particle"], "angpix": angpix,
                        "K1": bool((max(dVs) - min(dVs)) / np.mean(dVs) < 0.005),
                        "K2prime": all(o["K2prime"] for o in per), "K3": all(o["K3"] for o in per),
                        "K4": all(o["K4"] for o in per), "n_realisations": len(per), "per_realisation": per}
                for q in ("R_int", "VG_over_Vp", "R_prereg_dcut2.8", "X_in", "halo_VA", "halo_over_wL",
                          "dcut_star"):
                    v = [o[q] for o in per if q in o]
                    if len(v) == len(per):
                        summ[q] = {"mean": float(np.mean(v)), "floor": float(max(v) - min(v))}
                for q, ref in (("R_int", 1.0), ("X_in", 0.0), ("halo_VA", 0.0)):
                    if q in summ:
                        summ[q]["measurable"] = bool(abs(summ[q]["mean"] - ref) > 3 * summ[q]["floor"])
                rows.append(summ)
    (outdir / "summary.json").write_text(json.dumps(rows, indent=1))
    lines = ["| particle | Å/px | K1 | K2' | K3 | K4 | R_int | V_G/V_p | X_in | halo V·Å (/wL) | d_cut* Å | R prereg |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda s, q, fmt: (fmt % s[q]["mean"] + " ± " + fmt % s[q]["floor"]) if q in s else "—"
    for s in rows:
        if s.get("calibration"):
            continue
        lines.append("| %s | %g | %s | %s | %s | %s | %s | %s | %s | %s (%s) | %s | %s |" % (
            s["particle"], s["angpix"], s["K1"], s["K2prime"], s["K3"], s["K4"], f(s, "R_int", "%.3f"),
            f(s, "VG_over_Vp", "%.3f"), f(s, "X_in", "%+.3f"), f(s, "halo_VA", "%.1f"),
            f(s, "halo_over_wL", "%+.4f"), f(s, "dcut_star", "%.2f"), f(s, "R_prereg_dcut2.8", "%.2f")))
    lines.append("")
    lines.append("± is the floor: the spread (max − min) over water packings × orientations. Columns as defined in PREREG.md "
                 "Amendments 1–2 (paired estimators); R prereg is the original Δ_G/Δ_E at d_cut 2.8, kept for the record.")
    for s in rows:
        if s.get("calibration"):
            lines += ["", "Calibration (%s): V_G/V_p against solvent_envelope_tau_V" % s["particle"], "",
                      "| Å/px | tau (V) | V_G/V_p | floor | max far-field mean |", "|---|---|---|---|---|"]
            lines += ["| %g | %.2f | %.4f | %.4f | %.4f |" % (b["angpix"], b["tau_V"], b["VG_over_Vp"], b["floor"],
                      b["far_max"]) for b in s["by_tau"]]
            lines += ["", "tau where V_G/V_p = 1: %s" % {k: v for k, v in s.items() if k.startswith("tau_star")}]
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if profiles:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = sorted(profiles)
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.4), squeeze=False)
        for ax, key in zip(axes[0], keys):
            p = profiles[key]
            for lab, sty in (("G", "-"), ("E*", "--")):
                ax.plot(p["r"], p[lab], sty, label={"G": "GRF ice (engine)", "E*": "explicit water at d_cut*"}[lab])
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_title("%s, %g Å/px (water 0, k0)" % key, fontsize=9)
            ax.set_xlabel("projected radius (Å)")
            ax.set_ylabel("paired excess P − P_medium (V·Å)")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(outdir / "fig_profiles.png", dpi=150)


if __name__ == "__main__":
    main()
