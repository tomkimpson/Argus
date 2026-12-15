# Why the scramble null under-disperses on CURN simulations (2026-12-15)

This note explains why K3 fired (spec §12 2026-12-15 (h)). It introduces no new statistic.

- Numbers: `scramble_dispersion.json`, from `stat/sim/scramble_dispersion.py`, which uses the
  first 200 CURN archives and Phase 1's 5000 scrambles.
- Template moments: computed in the same session from the same scramble archive, using the
  isotropic HD integral.

## Result

**The scramble null is too narrow because the true sky's HD template has more power than
any scramble's.**
- NG15's pulsars cluster on the sky, so close pairs are over-represented, and close pairs
  carry large HD values. On the true sky the mean square off-diagonal Γ_HD is **0.0304**.
  Of that, 0.0022 is the off-diagonal mean (0.047) squared.
- A sky scramble places pulsars isotropically. Its templates have mean square **0.0208**,
  equal to the isotropic expectation E[HD²] = 1/48 = 0.02083. Their off-diagonal mean is
  about 0 (5/50/95 %: −0.004 / −0.001 / 0.006).
- The ratio is **1.46**. The scramble null therefore measures S's spread for a template
  with 1/1.46 of the true template's power.

## Variance budget (200 CURN simulations, S̄ = Σ Ḡ (Γ_HD − I) = 2 g·x)

| quantity | value |
|---|---|
| V_data: variance of S̄ across simulations (sd 5.78) | 33.35 |
| mean over simulations of the scramble-null variance V_scr (rms sd 4.56) | 20.82 |
| ratio V_data / mean V_scr | **1.60** (sd of z: √1.60 = 1.27, observed 1.269) |
| V_scr from the mean pair score ḡ | 0.10 |
| V_scr from per-simulation fluctuations, 4 tr(C_g C_x) | 20.72 |
| V_data diagonal: 4 Σ x² Var(g), at true-HD weights | 33.99 |
| V_data diagonal if pair variances were exchangeable: 4 mean(x²) Σ Var(g) | 30.36 |
| V_data from pair covariances (pairs sharing a pulsar) | −0.64 |

Reading:
1. **Template power accounts for most of the gap.** Under exchangeable pairs and independent
   scramble templates, V_data / V_scr ≈ mean(x²) / (per-pair scramble variance)
   = 0.0304 / 0.0208 = 1.46.
2. **True-sky weighting adds the rest.** The pairs' score variances line up slightly with
   the true sky's large-|HD| pairs: the diagonal at true weights is 33.99 against 30.36
   exchangeable, a factor of 1.12. The rank correlation between Var(g) and |x| is weak
   (Spearman 0.02, p 0.34), so this comes from a few high-variance pairs, not a trend.
   1.46 × 1.12 = 1.63, against the observed 1.60.
3. **Pair covariances add almost nothing** (−0.64 of 33.35).
4. **The data-dependent scale is not the cause.**
   - Each simulation's scramble sd varies between simulations: 5/50/95 % = 2.96 / 4.28 /
     6.69.
   - Rescaling every simulation by one common sd gives a z sd of 1.263, against 1.269 with
     per-simulation scaling. So the mean-variance mismatch alone makes z's sd 1.27.
   - On the real data the scramble sd is 3.18. Its off-diagonal pair scores have an rms of
     0.74× the median simulation's.
5. Pair-score variance is spread across pulsars. The top 8 hold 37 %: J1909−3744 7.0 %,
   J1713+0747 5.6 %, then six pulsars at 3.9–4.4 % each.

## What it means

- **The scramble test is not wrong as a test of "the true geometry against no
  correlation".** But its null distribution of S is narrower than S's sampling distribution
  under CURN, by the factor √1.60 = 1.27 in sd. The main reason is that NG15's clustered
  sky gives Γ_HD 1.46× the power of an isotropic scramble.
- The main factor, 1.46, is a property of the array's sky geometry alone. It would affect a
  scramble null for this statistic on any array with this sky clustering.
- The ×1.12 alignment factor depends on the pair-score variances, so on the data model and
  the simulator. It was fitted on the same 200 simulations it explains; the PR #142 review
  re-estimated it on all 1000 as 1.15 (5–95 % 1.135–1.166), with total ratio 1.61.
  The match < 0.17 selection does not restore the power: the selected scrambles still sit
  at the isotropic 1/48.
- This supports adopting the simulation null (§12 (h)). It also suggests that a
  power-matched scramble would calibrate, but that changes the statistic, which §12 (h)
  rejected.
