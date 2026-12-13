# Task 2.1 check — 2026-12-01

Spec: `spec/detection-statistic.md` task 2.1, as amended 2026-12-01 (§12). Check: on a
3-pulsar subset of the real data, 8 starts that land in the same basin reach lnL values
agreeing to ≤ 0.1 nat.

**Run:** `results/stat/fit/subset3/` (SLURM 22093692, one A100, 15 m 38 s; B1855+09,
J0030+0451, J0613−0200; 4 box + 4 single-pulsar starts; line-search cap 10). All 8 converged
in 250 iterations, 1,242 likelihood evaluations (≈ 5 per iteration).

**Basins** are defined from the parameters, not from lnL: the side of the common-process
corner (log10 γa above or below −9) and each pulsar's red-noise state (on when
log10 σp > −16, probe 2's definition).

| basin (γa side; on/off for B1855, J0030, J0613) | starts | lnL − best | span in basin |
|---|---|---|---|
| low; on, on, on | single2 | 0 | — |
| low; on, off, on | box0, box2 | −0.4025 | 6.5e-7 |
| high; on, off, on | single1, single3 | −1.704, −1.799 | **0.095** |
| high; off, off, on | box3, single0 | −1.9157 | 4.2e-6 |
| high; off, off, off | box1 | −1.9246 | — |

**Verdict: passes, marginally** (largest within-basin span 0.095 nat ≤ 0.1). The 0.095 nat
basin is most likely two sub-optima that the coarse basin key does not separate: start
single1 ends 0.095 nat above single3 here, and on single3's value (−1.79883) in the
cap-4 rerun (`subset3_ls4/`).

The unamended check (all 8 within 0.1 nat) fails: the converged lnL values span 1.92 nat,
and only 1 of 8 starts finds the best basin. That is what triggered the amendment.

**Line-search cap:** cap 4 (`subset3_ls4/`, SLURM 22093693) took 6,819 evaluations over
2,000 iterations and left 2 starts unconverged, against cap 10's 1,242 evaluations. The
NG15 run keeps cap 10.

`b1855_only/` is a mis-submitted job (sbatch truncated the `--names` list at a comma),
kept as the one-pulsar case: 31 of 32 converged, in two basins 0.42 nat apart.
