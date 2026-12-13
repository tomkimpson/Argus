# ng15w: the capped rerun's pilot, a line scan, and the exit rule (2026-12-13)

Spec: `spec/detection-statistic.md` §12, 2026-12-13 (exit rule fixed before this run).
Decisions marked *unattended* were made overnight by the night-manager session and wait
for the user's confirmation.

## Runs

| job | what | wall | A100-h |
|---|---|---|---|
| 23132914 | `optimise.py --tag ng15w --warm-from ng15 --budget-hours 0.75` (code a25528f) | 47.6 min | 0.79 |
| 23145831 | `line_scan.py --tag ng15w --labels box12,single4,single3 --hessian single3,single4` | 12.9 min | 0.22 |
| 23147371 | `fit_G.py --tag ng15w` | 1.6 min | 0.03 |

`readout.json` is `fit_readout.py --tag ng15w` on CPU. See the end of this note for the night's total.

## Pilot (`optima.json`, `history.npz`)

- **Wiring passes.** The objective reproduces the harness exactly. Exactly box5, box11,
  box13 and box15 are non-finite at their start, as in the it-1225 run. Every live start's
  first lnL equals its it-1225 value exactly, so the warm map u → x is lossless.
- **Progress is too slow to matter.** 15 iterations at 182 s each (8.9 trials per
  iteration, mostly the box starts' failing searches). single3 rose 0.042 nat and single4
  0.004 nat. box0, box8, box10 and box12 stalled (3 failed searches in a row) with
  projected gradient 0.02–0.23 nat/dex, above GTOL. 0 of 32 converged.
- The leftover gradient sits on per-pulsar σp/γp pairs at or near the γp ceiling (−4),
  J1643−1224 in several starts.

## Line scan and Hessian (`line_scan.json`; Hessians in the gitignored outputs)

ΔlnL(t) along the unit free ascent direction, against the linear prediction t·|g_free|:

- **The gradient is right.** At single3 the ratio lies in 0.91–1.03 from t = 2e-7 to 1e-4 dex (1.000 at 1e-5).
- **lnL has a noise floor at 67 pulsars.** The scatter is ≈ 1e-5 nat at single4 and
  ≈ 5e-4 nat at box12, larger than the linear gain at any step below ≈ 1e-4 dex (single4)
  or 1e-3 dex (box12). So Armijo trials at small steps fail on noise, which is what stalled
  the box starts. It also shows in `G.json`: lnL recomputed unbatched differs from the
  fit's batched value by up to 1.5e-3 nat (the check's 1e-6 tolerance, met at 9e-9 on
  subset3, fails here). The tolerance was left alone.
- **single4, the best start, is at its optimum.** The best gain along the gradient is
  4e-5 nat, and the Newton gain on the positive-curvature subspace is 0.006 nat. Its
  |g_free| of 0.24 nat/dex sits on stiff directions (eigenvalues up to 1.2e3), where it is
  worth almost nothing. GTOL = 1e-2 nat/dex in x is not a meaningful convergence target
  on this likelihood.
- **single3, the common-process-off start, has no local route toward the common
  process.** Its free gradient is 1.36 nat/dex. The quadratic model on the
  positive-curvature subspace offers 0.10 nat, not the 1.17 that separates it from
  single4. Its three clearly negative curvature directions (eigenvalues −0.12, −0.034,
  −0.014) each lie in one pulsar's (σp, γp): J0645+5158 at the γp ceiling (−4.00),
  J1455−3330 at γp −9.06 and J1745+1017 at −4.44. None carries weight on the pivot or γa.
  36 more eigenvalues are negative but small (≲ 7e-3). This is local evidence only: a
  Hessian cannot show whether a barrier separates single3 from the common-process-on
  region.

## Exit rule (`readout.json`, `exit_rule_2026_12_13`)

The best live lnL is 7786952.020 (single4). Five starts lie within 3 nat:

| start | ΔlnL | z | p |
|---|---|---|---|
| single4 | 0 | 5.06 | 4e-4 |
| probe_c1d27 | 0.61 | 5.42 | 2e-4 |
| single3 (common process off, pivot −12.29) | 1.17 | 3.26 | 6.6e-3 |
| probe_c2d98 | 2.14 | 5.75 | 2e-4 |
| single6 | 2.17 | 4.35 | 1.2e-3 |

z spans 2.49 across them, and 1.40 without single3 (single6 4.35 against probe_c2d98
5.75). So the spread is no longer only the common-process-off point. On the pilot's state
**the rule fires**, on clause 1 (0 of 32 converged under GTOL, which the noise floor makes
unreachable) and clause 2 (single3 unconverged and 1.17 nat from the best).

Two caveats. The rule was evaluated early, at 0.8 of the 25 A100-h, not at the cap. And
clause 2's reference was changed after the first readout, from the best converged start
(there was none) to the best live start (`fit_readout.py`, commit 42eec15).

**single6 was still climbing** at the pilot's end: +2.5 nat over 15 iterations, +0.23 on
the last, 2.17 nat below single4. Had it overtaken single4 by more than ≈ 1.8 nat,
single3 would have left the 3-nat set. **Unattended decision:** a bounded resume of
`ng15w` (job 23148251, 2.55 h, identical arguments) to settle this, then `fit_G.py` again
(job 23171956; the same 1.5e-3 nat recompute mismatch) and the readout. The full 24 h
link was not submitted.

## After the resume (iteration 61; the files here are this state)

| start | status | ΔlnL | z | p |
|---|---|---|---|---|
| single4 | max_iter | 0 | 5.06 | 4e-4 |
| probe_c1d27 | max_iter | 0.61 | 5.43 | 2e-4 |
| single3 (common process off) | max_iter | 1.13 | 3.25 | 6.6e-3 |
| single6 | max_iter | 1.82 | 4.36 | 1.2e-3 |
| probe_c2d98 | max_iter | 2.14 | 5.75 | 2e-4 |

- single6 flattened out at +0.04 nat over the last 25 iterations, and the best rose
  0.003 nat. The 3-nat set is the same five starts. z spans 2.50, and 1.40 without
  single3.
- 4 of 32 converged: box1, box2, box4 and box9, all 400–670 nat below the best. K2's
  converged-only plausible set is box4 alone, which says nothing about θ̂.
- 192 s per iteration, 8.8 trials per iteration.
- **The exit rule fires** on clauses 1 and 2, as on the pilot's state.
- GPU for the night: ≈ 3.8 A100-h (subset3_pqn 0.12, pilot 0.79, line scan 0.22, resume
  2.55, two fit_G runs 0.08). ≈ 21 A100-h of the cap is unspent. K2 says the pivot to
the draw-averaged statistic (option (a)) is made with the user, so (a) has not been
started.
Open for the user: K2/(a), and whether GTOL should be replaced by a Newton-decrement test
(it changes what "converged" means in K2).
