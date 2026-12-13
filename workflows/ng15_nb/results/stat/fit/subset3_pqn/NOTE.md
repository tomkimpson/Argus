# subset3 under the projected L-BFGS: task 2.1's check, rerun (2026-12-13)

SLURM 23131087, one A100, code at ec87520 (`optimise.py`, solver `projected-lbfgs-1`). Same
3 pulsars (B1855+09, J0030+0451, J0613−0200), seed and 8 starts (4 box + 4 single) as
`../subset3/`. Pass rule fixed before submission: task 2.1's clause, starts in the same
basin agree to ≤ 0.1 nat, basins keyed as in `../task_2.1_note.md`.

**Verdict: passes, by the same margin as the 2026-12-01 run.**

| basin (γa side; on/off for B1855, J0030, J0613) | starts | lnL − best | span in basin |
|---|---|---|---|
| low; on, on, on | single2 | 0 | — |
| low; on, off, on | box0, box2 | −0.4025 | 1.2e-6 |
| high; on, off, on | single1, single3 | −1.7039, −1.7988 | **0.0949** |
| high; off, off, on | box1, box3, single0 | −1.9157 | 3.5e-8 |

- Best lnL 518157.2141, equal to `../subset3/` to 1e-4 nat. Every start ends on an optimum
  the earlier run also found; box1 moved from (high; off, off, off) at −1.9246 to the
  neighbouring (high; off, off, on) optimum at −1.9157.
- The 0.095 nat basin is the same two sub-optima that the 2026-12-01 note flagged (single1
  and single3 reach the same values as before), so the margin is a property of the coarse
  basin key, not of the optimiser.
- All 8 converged under the stricter test (on-bound projection, rise ≥ 0); none stalled.
  Largest projected |∂lnL/∂x| 1.7e-4.
- **Cost.** 150 iterations, 601 batched evaluations (4.0 per iteration, counted as the
  slowest start's trials), 1.96 s per iteration, 314 s stepping, 7 min wall. The earlier
  optimiser took 250 iterations at 3.65 s per iteration (5.0 evaluations each): about 3×
  less wall time to the same optima.
