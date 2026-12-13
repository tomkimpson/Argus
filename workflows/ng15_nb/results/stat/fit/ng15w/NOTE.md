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

`readout.json` is `fit_readout.py --tag ng15w` on CPU. With subset3_pqn (0.12 A100-h) the
night used ≈ 1.2 of the 25 A100-h cap.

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
- **single3, the common-process-off start, is in a real basin.** Its Newton gain on the
  positive subspace is 0.10 nat. Its three negative-curvature directions (eigenvalues
  −0.12, −0.034, −0.014) are each one pulsar's white-like σp/γp ridge (J0645+5158,
  J1455−3330, J1745+1017), pinned against the γp ceiling, with zero weight on the pivot or
  γa. Nothing local moves it toward the common process.

## Exit rule (`readout.json`, `exit_rule_2026_12_13`)

The best live lnL is 7786952.020 (single4). Five starts lie within 3 nat:

| start | ΔlnL | z | p |
|---|---|---|---|
| single4 | 0 | 5.06 | 4e-4 |
| probe_c1d27 | 0.61 | 5.42 | 2e-4 |
| single3 (common process off, pivot −12.29) | 1.17 | 3.26 | 6.6e-3 |
| probe_c2d98 | 2.14 | 5.75 | 2e-4 |
| single6 | 2.17 | 4.35 | 1.2e-3 |

z spans 2.49 across them. **The rule fires** on clause 1 (0 of 32 converged under GTOL)
and clause 2 (single3 unconverged and within 3 nat). In substance it is clause 3: the
Hessian shows single3 is a genuine optimum ≈ 1.1 nat below the best, so further iterations
would not remove it, and its z differs from the best's by 1.8.

**Unattended decision:** the 24 h long link was not submitted. It could not change the
verdict, and the remaining ≈ 24 A100-h of the cap is unspent. K2 says the pivot to the
draw-averaged statistic (option (a)) is made with the user, so (a) has not been started.
Open for the user: K2/(a), and whether GTOL should be replaced by a Newton-decrement test
(it changes what "converged" means in K2).
