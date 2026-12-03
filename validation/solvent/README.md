# Solvent displacement under atoms in GRF ice

With `simulation.ice: true` the engine adds the ice field to the atomic potential as
`p + (p > 0 ? r/3 : r)` (python-multem `src/multem/multem_ext.cu`, `AddRandomFieldAndPotential`). A real
particle displaces all of the water in its own volume and none outside it. This test measures what the engine
actually produces, against a known answer.

```bash
validation/solvent/displacement.py --particle 6SKK.cif.gz --name 6SKK --outdir OUT --json OUT/6SKK.json \
    --angpix 1.06 1.5 2.0
validation/solvent/analyse.py --results OUT --out OUT/analysis
```

## Arms

Each particle (heavy atoms, charge 0) is projected with `parakeet simulate potential` (3 Å slices, margin 0) as
follows:

- **V:** in vacuum.
- **G:** in GRF ice. Its partner **I** is the same GRF seed with no particle.
- **E:** in explicit hard-sphere packed water, with every water molecule whose O lies within `d_cut` of a heavy
  atom removed. Its partner **W** is the same water with nothing removed.

Every estimator is a pixel-by-pixel difference against the partner (P_G − P_I, P_E − P_W). Packed water has
~1 % long-wavelength density lumps, and a background taken from another region biases an integral by about its
own size.

## Quantities

- **R_int:** the integrated excess of G against the partial-specific-volume reference Δ_V − w·V_p
  (v̄ 0.73 cm³/g protein, 0.55 RNA).
- **X_in, halo:** G against E at the d_cut where E displaces exactly V_p, over the particle's core and a 5 Å
  shell.

`PREREG.md` holds the pre-registered design and its declared amendments, and `results/` the summaries.

## Result

`results/`, two water packings × two orientations per cell; all gates pass.

| particle | 1.06 Å/px | 1.5 Å/px | 2.0 Å/px |
|---|---|---|---|
| 6SKK, CA hexamer | 0.95 | 0.23 | −0.55 |
| 4V1W, apoferritin | 1.38 | 0.86 | 0.32 |
| 6Q8Y, 80S ribosome | 1.16 | 0.89 | 0.62 |

R_int is given; 1 would be right. The rule keeps a third of the ice inside the particle and removes two thirds
in the shell where the atomic potential is still positive outside it. That shell grows with pixel size, so the
net contrast goes from roughly right at ~1 Å/px to collapsed or inverted at 2 Å/px.
