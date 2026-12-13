# subset3 under jaxopt L-BFGS-B: a dropped attempt (2026-12-13)

SLURM 23110546, one A100, code at 15153ae (`optimise.py` with jaxopt L-BFGS-B in x). Same
3 pulsars, seed and 8 starts as `../subset3/`. Kept as the record of why that optimiser
was dropped; superseded by the projected L-BFGS in `optimise.py`.

- **Quality.** 7 of 8 starts end on the earlier optimiser's optima, to 1e-4 nat. box2 ends
  at a different stationary point (projected |∂lnL/∂x| 2.6e-5), 1.87 nat below where the
  earlier optimiser took it. Under the task 2.1 note's basin key it is (γa low; σp on,
  off, off), a basin that note does not list, 2.28 nat below the best.
- **Status.** The run reports 3 converged and 5 stalled. The 5 stalled starts sit at
  stationary points (projected |g| 4e-6 to 2e-4): at an optimum no step can raise lnL, so
  the line search fails and three failures in a row marked them stalled before a
  convergence check could pass them. The amended rule counts a stalled start as converged
  when its projected gradient is below GTOL; under it all 8 would have converged.
- **Cost.** 13 s per iteration against 3.7 s for the earlier optimiser on the same
  starts. On a CPU toy (8 starts, vmapped) jaxopt's zoom search made about 30 objective
  evaluations per start per step under vmap against 2.1 unvmapped, and its backtracking
  search 10 against 1.8: under vmap a `lax.cond` with a batched predicate runs both
  branches, and several of jaxopt's branches evaluate the objective. Its warning count in
  the log (about 14,000) is inflated the same way and does not count real failures.
