# Tsh-thinning transport headroom: restoring lost drive is not enough

Earlier fixed Tsh−0.5 nm with model-own shared-threshold retuning improved the half-gate current but lost effective harmonic drive. This bounded diagnostic quantifies the gap without proposing any new legal geometry. Exact prior 17-grid/28-bisection shared-threshold roots, same two unchanged participant carriers and same 16 frozen designs, previous 12 valid thinnings, original-and-thinned support A=11/B=6. All previous root statuses, support counts, paired harmonic drive losses and 13-node delay minima reproduced. No change in existing strict risks/speed guards, new external evaluation, or candidate selection.

For each *thinned* device, keep n, DIBL, geometry, CP load and all other values fixed; alter only K, Rs independently under five fixed hypothetical choices, compensate extracted CP Vt0 separately for n/p to exactly restore that device's original thinned full-drain nominal Ioff. At old 64-iteration current I, set internal biases g=−I Rs_new,d=VDD−2I Rs_new; use the supplied `id_int` and 64 threshold bisections to solve the strict positive CP-interior equilibrium I. No clipping or discard. Maximum relative individual Ioff numerical difference 4.55e−15 (64 iterations), 5.36e−8 (kit 24 iterations), complementary nominal leakage 2.84e−8. Load exactly unchanged. These independent per-device extracted threshold retunes and free CP modifications are not allowable shared process/geometry knobs. Same nominal leakage never establishes same leakage-tail risk.

## Required headroom

At the thinned point, restoring original harmonic drive only requires mean +.925% (A; min .122%, max 2.216%) or +.506% (B). But at fixed thinned load and unchanged log-delay dispersion, **actual old speed guards require hypothetical harmonic drive improvement relative to thinned of at least 15.089% (A; mean 19.865%) or 10.889% (B; mean 15.403%)**. These are exact algebraic required gains under that constant-spread assumption, not proven achievable or sufficient in physical variation. Original speed cap 6.60/6.85 ps.

| Virtual transport | Offset A mean low/high/harmonic Ieff gain vs thinned | Worst-model mean harmonic Ieff gain vs original (A/B) | Best virtual worst-model proxy A/B (ps) | Both-model virtual speed pass |
|---|---|---|---|---|
| K +5% | .797 / 3.079 / 2.944% | 2.004 / 2.424% | 7.39179 / 7.39179 | 0 / 0 |
| K +10% | 1.536 / 6.050 / 5.782% | 4.816 / 5.245% | 7.20588 / 7.20588 | 0 / 0 |
| Rs −10% | 1.061 / 3.030 / 2.913% | 1.974 / 2.393% | 7.35297 / 7.35297 | 0 / 0 |
| Rs −20% | 2.154 / 6.217 / 5.974% | 5.008 / 5.439% | 7.11215 / 7.11215 | 0 / 0 |
| K +5% and Rs −10% | 1.883 / 6.322 / 6.058% | 5.090 / 5.519% | 7.14692 / 7.14692 | 0 / 0 |

All five hypothetical arms restore original effective harmonic drive in every class-supported cell under both models (11/11 A,6/6 B). However, none comes close to sufficient improvement on the strict guards even after multiplying the original **thinned** 13-node proxy by the virtual nominal delay ratio at fixed load, assuming absolutely no change to log-delay dispersion. The virtual CP changes are not validated realizable transport improvements, and fixed-spread virtual guard counts are not p99 MC or safety evidence.

The earlier same-nominal-aggregate-leak local logN derivative for original (unthinned) shortlist was about −.119 low-gate, +.050 high-gate, +.040 effective harmonic drive per full normalized range. Published logN range width is one; naive derivative projection for +.2 therefore gives −2.359%, +1.001%, +.807% current changes respectively, ~−.800% nominal delay. This is unqueried extrapolation beyond the earlier small stencil, on a different geometry baseline; not a measured transport K change, not a claim that adding logN to thinning achieves the virtual K/Rs arm. It indicates the available prior knob estimate does not substantiate enough drive headroom.

**STOP this conditional transport-only recovery direction.** A substantial jointly realizable improvement in drive and/or load at independently verified same leakage and variation would be required to bridge the original guards; a modest mean drive recovery alone is not an actionable result. Old candidates unchanged. Exact CP coordinates, per-cell values, fitted parameters and weights kept private; output aggregate, source and lock only. Initial retry corrected only archived compact derivative key name (no model/protocol change).
