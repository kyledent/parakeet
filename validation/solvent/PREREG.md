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
