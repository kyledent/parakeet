# Solvent displacement under atoms in GRF ice: pre-registration

Written before any run. The measurement is `displacement.py`; results go in `results/`.

## Question

With `simulation.ice: true`, the engine adds the ice field to the atomic potential as
`p + (p > 0 ? r/3 : r)`. So wherever an atom's potential is positive, a third of the ice stays.
A real particle displaces all of the water in its volume, and none outside it. How far does the
GRF arm's particle contrast differ from a particle in explicit water, and how is the difference
distributed: inside the particle, or as a shell around it?

## Arms

For each particle and sampling, the box, slicing and atoms are identical across arms. All atoms are
heavy atoms from the deposited model, with charge 0 and the same `sigma`.

| arm | water | engine ice |
|---|---|---|
| V, vacuum | none | off |
| E, explicit | Parakeet's hard-sphere packed water (`sample.ice.pack`), with every water molecule whose O lies within `d_cut` of a particle heavy atom removed (whole molecules; H paired to O) | off |
| G, GRF | none | on |
| W, water only | the same packed water, nothing removed | off |
| I, GRF only | none | on |

- **Particles:**
  - `6SKK`, the HIV-1 CA hexamer from the (−13,8) tube;
  - `4V1W`, apoferritin;
  - `6Q8Y`, the yeast 80S ribosome (protein + RNA).
- **Samplings:** 1.06 and 2.0 Å/px, with 3 Å slices and margin 0.
- **Primary `d_cut`:** 2.8 Å. Sensitivity at 2.4 and 3.2 Å, at the first orientation only.
- **Realisations:** two particle orientations in the same water box, and the GRF arm with two seeds, one per
  orientation. The integrated excess is orientation-invariant, so the spread between orientations is the
  floor.

## Measurements

P is the sum of the potential slices (V·Å per pixel). The background b is the mean of P over pixels
at projected radius r > R_bg = R_xy + 30 Å, excluding 8 px at the box edges. R_xy is the particle's
largest projected radius from its centroid.

- **Δ = Σ_{r < R_in} (P − b) · px²**, with R_in = R_xy + 15 Å, in V·Å³: the integrated excess
  projected potential. This disc includes the shell where the halo sits.
- **w = b / L_z**, the mean potential of the medium (V).
- **The radial profile** of (P − b), in 1 Å bins.

## Known-answer checks (gates: if either fails, the reference is not trusted and R is not reported as a finding)

- **K1, orientation invariance of the vacuum arm:** Δ_V agrees between the two orientations to within 0.5 %.
- **K2, the explicit arm displaces a physical volume:** the implied displaced volume
  V_E = (Δ_V − Δ_E)/w_W lies within 0.75–1.35 × V_p.
  - V_p = M × 1.21 Å³/Da, i.e. partial specific volume 0.73 cm³/g.
  - M is the deposited heavy-atom mass plus 1 H per heavy atom; the H count is an approximation and is
    stated.
- **K3, the media agree:** w_W and w_I each fall in 4.3–4.8 V (Parakeet's water MIP is 4.57 V; the
  packed and GRF means differ by ~1.8 %, `validation/grf/README.md`).

## Primary result

**R = Δ_G / Δ_E** at 1.06 Å/px, per particle. The independent-atom estimate in
`MATERIALS_DESIGN.md` §4.9 predicts R ≈ 1.45 for protein.

- **Reading:**
  - |R − 1| > 3 × floor means the double-count is real at that size.
  - |R − 1| ≤ 3 × floor means it is not measurable.
  - The floor is the larger of the two orientation spreads, |ΔR| between orientations.
- **Secondary:**
  - V_G = (Δ_V − Δ_G)/w_I: the GRF's effective displaced volume, which the 1/3 rule predicts as
    (2/3) × V_support.
  - The halo: the mean of [(P_G − b_G) − (P_E − b_E)] in the shell R_xy ± 5 Å, reported against
    the floor.
  - The same quantities at 2.0 Å/px.
  - The d_cut sensitivity of Δ_E and R.

No engine change follows from this test itself; it informs the decision about one.

## Amendment 1 (2026-12-03, after the pilot, BEFORE the full run)

**Pilot.** 6SKK at 1.06 Å/px. Its numbers are kept and reported, not replaced.

| | k0 | k1 |
|---|---|---|
| Δ_V | 1.17694e6 | 1.17694e6 |
| Δ_G | 3.38e5 | 3.52e5 |
| Δ_E at d_cut 2.8 | 8.3e4 | 8.7e4 |

- **K1 passes:** Δ_V is identical in both orientations.
- **K3 passes:** w_W = 4.555 V, w_I = 4.584 V.
- **K2 passes only at its edge, and badly conditioned:** V_E/V_p = 1.347 at d_cut 2.8, 1.146 at 2.4 and 1.510 at 3.2.
- **So the pre-registered R = Δ_G/Δ_E (≈ 4) measures the deletion rule, not the engine.** It is reported as such and NOT read as the double-count's size.

**Changes, decided before any further run:**

1. **Integral reference anchored on the partial specific volume, not on a deletion rule.**
   - Δ_ref = Δ_V − w_W · V_p, where V_p = Σ_c M_c · v̄_c.
   - v̄ is 0.73 cm³/g for protein and 0.55 cm³/g for nucleic acid (ribosome RNA). Residues are classified by gemmi.
   - **Primary 1: R_int = Δ_G / Δ_ref.**
   - **Secondary:** V_G/V_p = (Δ_V − Δ_G)/(w_I V_p).
2. **The explicit arm as the SHAPE reference only.**
   - d_cut is swept from 2.0 to 3.0 Å in 0.2 Å steps, at both orientations.
   - E* is the projection at d_cut*, where V_E = V_p, interpolated linearly between the two bracketing d_cut.
3. **Masks from the vacuum projection** (orientation k):
   - core M_in = P_V > 0.2 · p99(P_V);
   - shell = M_in dilated by 5 Å, minus M_in.
   - **Primary 2, the inside contrast: X_in = mean_{M_in}(P_G − b_G) / mean_{M_in}(P_E* − b_E) − 1.** §4.9 predicts ≈ +0.45.
   - **Halo:** H = mean_shell(P_G − b_G) − mean_shell(P_E* − b_E), in V·Å, and as a fraction of w_W·L_z.
4. **Floor:** the spread over orientations of each quantity. A quantity is "measurable" if |value| > 3 × floor.
5. **Gates:**
   - K1 and K3 unchanged.
   - K2 is replaced by **K2'**: d_cut* lies inside the swept range (2.0–3.0 Å). If it does not, E* is not used and only R_int is reported.

**Not changed:** particles, samplings, arms, seeds, slice thickness, box rule.

## Amendment 2 (2026-12-03, after the first full run, BEFORE the rerun)

**What the first full run showed.** All three particles at 1.06 and 2.0 Å/px.
Its `analysis/summary.md` is kept as run 1.

- **The background estimator is wrong for the explicit arm.** Hard-sphere packed water has long-wavelength
  density lumps of about 1 % in projection: the band means of the water-only projection run 1082.6–1106.0 V·Å
  across 8.5–130 Å from the edge. The background region for E (r > R_xy + 30 Å) and the one for W (r > 30 Å)
  sample different lumps.
- **The size of the error, for 6SKK at d_cut 2.8:**
  - the background-based Δ_E was 8.3e4 in the pilot and 2.04e5 in run 1;
  - the paired Δ_E = Σ(P_E − P_W) over the same water was 9.0e4 and 7.4e4;
  - the far-field mean of P_E − P_W is 0.0000.
- **The orientation floor was too small.** Both orientations share one water packing, so the floor did not
  include the water.
- **What survives:** R_int and V_G/V_p use only Δ_V, Δ_G and w, so they are not affected by the explicit-arm
  error. The GRF background is stable (the GRF has little low-frequency power, V8a), but Δ_G was also unpaired
  (the I seed differed from G's).
- **What does not:** X_in, the halo and d_cut* of run 1 used the biased E background, so they are void.

**Changes:**

1. **Paired estimators.**
   - Δ_E = Σ_disc (P_E − P_W)·px², over the same water packing.
   - Δ_G = Σ_disc (P_G − P_I)·px², where P_I is rendered with **the same GRF seed** as P_G.
   - X_in and the halo use the same paired differences: (P_G − P_I) against (P_E* − P_W), over M_in and over
     the shell.
2. **New gate K4:** the far-field mean (r > R_xy + 30 Å) of each paired difference is below 0.05 V·Å.
3. **Floor:** **two independent water packings** × two orientations, with one GRF seed per (packing,
   orientation). The floor is the spread over all four.
4. **Unchanged:** R_int = Δ_G/Δ_ref with Δ_ref = Δ_V − w_W V_p, the d_cut* rule, the masks, K1–K3 and K2',
   the particles, samplings, slicing and box rule.

## Amendment 3 (2026-12-03, written while run 2 was running and before any 1.5 Å/px data existed)

**One extra sampling: 1.5 Å/px with 3 Å slices.** This is a sampling in common use for cell-scale scenes, and it
lies between the two samplings already in the test.

- **Unchanged:** everything else (particles, arms, estimators, gates K1–K4 and K2', floor, masks).
- **Run:** a separate run, after run 2, with `--angpix 1.5`.
- **Reading:** as for the other samplings. In addition, it is reported whether R_int at 1.5 Å/px lies between the
  1.06 and 2.0 values for each particle (monotonic in sampling) or not.

## Amendment 4 (written before the fixed engine is built or run): acceptance of the envelope fix

> Restored to this file on 2026-12-04. It was written on 2026-12-03 at 22:37 UTC, in a separate checkout of this
> file, before the envelope fix was built (22:40) or run; that copy was not the one committed. The text below is
> unchanged.

**The fix.** Per slice, the engine smooths the atomic potential p with a Gaussian of width σ_env (in Å), and
divides it by the slice thickness to get a potential density s (V). It forms an envelope
e = clamp((s − τ_lo)/(τ_hi − τ_lo), 0, 1), and adds the medium as **p + r·(1 − e)** instead of
p + (p > 0 ? r/3 : r). The old rule stays selectable, **only** for A/B regression on the same build.

**Calibration, before acceptance.**
- σ_env = 2.0 Å and the ramp τ_lo/τ_hi = τ_mid·(0.5, 1.5) are fixed here.
- τ_mid is set once on **2LYZ (hen lysozyme), which is not in the test set**, at 1.06 Å/px. Its value is the one
  that gives V_G/V_p = 1.00 for 2LYZ, read from a sweep of τ_mid.
- τ_mid is then frozen and recorded in this file, under Amendment 4a, before the acceptance run.

**Acceptance run.** The three test particles (6SKK, 4V1W, 6Q8Y) at 1.06, 1.5 and 2.0 Å/px, with the same
arms, estimators, realisations and gates as run 2. Every gate K1–K4 and K2' must pass.

**Acceptance criteria: every cell must pass all three.**

| criterion | tolerance |
|---|---|
| R_int | \|R_int − 1\| ≤ 0.05 |
| X_in | \|X_in\| ≤ max(0.10, 3 × the cell's floor in run 2 / Amendment 3) |
| halo | \|halo\| ≤ max(10 V·Å, 3 × the cell's floor in run 2 / Amendment 3) |

The resulting tolerances, from the floors measured before the fix:

| particle | Å/px | X_in tolerance | halo tolerance (V·Å) |
|---|---|---|---|
| 6SKK | 1.06 / 1.5 / 2.0 | 0.153 / 0.387 / 0.744 | 24.9 / 35.4 / 52.2 |
| 4V1W | 1.06 / 1.5 / 2.0 | 0.100 / 0.150 / 0.249 | 15.3 / 24.0 / 12.3 |
| 6Q8Y | 1.06 / 1.5 / 2.0 | 0.100 / 0.100 / 0.100 | 10.0 / 24.3 / 10.2 |

**Regression checks.**
- **(K5)** In legacy mode, the fixed build reproduces run 2's R_int for 6SKK at 1.06 Å/px within run 2's floor
  (0.011).
- **(K6)** The GRF-only arm I has no atoms, so it has no envelope: the far-field mean of P_I(envelope) −
  P_I(legacy) is below 0.05 V·Å.
- Parakeet's test suite passes on the fixed build.

**These tolerances are not moved after the run.** A failing cell is reported as a failure.

### Amendment 4a: the frozen calibration (written before the acceptance run)

2LYZ at 1.06 Å/px, two orientations, σ_env = 2.0 Å, ramp τ_mid·(0.5, 1.5). V_G/V_p falls monotonically with τ_mid:

| τ_mid (V) | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|
| V_G/V_p | 1.328 | 1.200 | 1.098 | 1.009 | 0.925 | 0.845 | 0.764 | 0.683 | 0.603 |

V_G/V_p = 1 at τ_mid = 2.552 V by interpolation. **Frozen: σ_env = 2.0 Å, τ_mid = 2.55 V** (ramp 1.275–3.825 V).
These are Parakeet's defaults (`SOLVENT_ENVELOPE_SIGMA_A`, `SOLVENT_ENVELOPE_TAU_V`) for the acceptance run.

## Amendment 5 (written before the volume envelope is built or run): the volume envelope

**Why.** The potential envelope (Amendment 4, python-multem `9a822bd`, kept as an unmerged reference) failed:
it displaced 1.05 × V_p for protein and 1.14 × V_p for the 80S. A threshold on potential density cannot match
both protein (v̄ 0.73) and RNA (v̄ 0.55), and no single per-element volume table can either (it would need a
negative volume for P). So each atom carries its own displaced volume.

**Per-atom volume** (set by Parakeet when atoms are read from a model; the same rule as the analysis reference V_p):

    v_i = v̄_c · (m_i + h_c · m_H) · 1.66054 Å³

- c is the residue class from gemmi's residue table:

  | class | v̄_c (cm³/g) | h_c (implicit H per heavy atom) |
  |---|---|---|
  | protein (amino acids) | 0.73 | 1.0 |
  | nucleic (nucleotides) | 0.55 | 0.5 |
  | other | 0.73 | 0.0 |

- If a residue has explicit H atoms, its heavy atoms take h = 0 and each H atom takes v̄_c·m_H.
- Sources: 0.73 cm³/g is the conventional protein partial specific volume; 0.55 cm³/g is the conventional
  nucleic-acid value (RNA: 0.53–0.57 in the literature). **These are conventions, and the reference V_p uses the
  same rule. So R_int ≈ 1 tests the engine's bookkeeping (deposition, slicing, smoothing, pairing), not the
  physical truth of v̄.**
- Atoms with no volume (samples built before this column existed, or atoms added without one) get the element
  default with the protein constants (h = 1 for C, N, O and S).

**Deposition, per slice [z_0, z_e).**
- Each atom contributes w_i = v_i · ½[erf((z_e − z_i)/(√2 σ)) − erf((z_0 − z_i)/(√2 σ))], for |z_i − slice| ≤ 4σ.
- The contribution is laid bilinearly on the masker's pixel grid (pixel (i, j) at (i·px, j·px), periodic), then
  smoothed laterally by a Gaussian σ (FFT).
- The result is divided by px²·(z_e − z_0), giving an occupancy f.
- The medium is added as **p + r·(1 − f), f unclipped**, so the displaced volume is Σ w_i exactly.
- **σ = 2.0 Å. There is no fitted parameter, so no calibration step.**
- The fraction of pixels with f > 1, and the maximum of f, are reported as diagnostics, not as criteria.

**Acceptance: identical to Amendment 4.**
- The same three particles and samplings, the same arms, estimators, realisations, gates K1–K4 and K2'.
- The same tolerance table: |R_int − 1| ≤ 0.05; X_in and halo within the per-cell tolerances of Amendment 4.
- K5: legacy mode on this build reproduces run 2's 6SKK R_int at 1.06 Å/px within 0.011.
- K6: the GRF-only arm's mean difference between the volume mode and legacy mode is below 0.05 V·Å.
- **Informational, not acceptance:** 2LYZ and the RNA-only tRNA^Phe 1EHZ at 1.06 Å/px, R_int reported.
- **Tolerances are not moved after the run.**
