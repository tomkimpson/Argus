# Phase 4: amplitude and comparison (tasks 4.2–4.4), 2026-12-14

Spec `spec/detection-statistic.md` §11 Phase 4. Code in `workflows/ng15_nb/stat/amplitude/`.
Numbers come from `amplitude.json` (tasks 4.2, 4.3) and `diag_discovery/` (task 4.4) in
this directory, unless another file is named.

## 4.2 The Argus amplitude: 400 v3 probe draws (unconverged draws, not a posterior)

The quantity is `log10_pivot_psd`: the ridge basis's two-sided OU density at the pivot,
6.3376e-09 Hz (`configs/frozen/ng15_nb_v3.ini`). The draws are the v3 probe at ε = 0,
4 chains × 100 (sha-256 `742bf6da…`, as in `results/stat/inputs.json`). Percentiles use
numpy's linear interpolation, as N2 does. Source: `amplitude.json` → `task_4_2`.

| | 5 % | 50 % | 95 % |
|---|---|---|---|
| pooled (400) | −6.147 | −5.893 | −5.685 |
| chain 0 | −6.165 | −5.957 | −5.753 |
| chain 1 | −6.123 | −5.885 | −5.639 |
| chain 2 | −6.146 | −5.884 | −5.703 |
| chain 3 | −6.064 | −5.863 | −5.683 |

Verify:
- the quantiles recomputed through `array/probe3_criteria.load` differ by 0.0 (tolerance
  1e-12);
- the pivot re-derived from the stored (`log10_ha`, `log10_gamma_a`) at 6.3376e-09 Hz
  differs by at most 9.8e-15. So the pivot frequency is the one the probe used, and
  `reference/ou_psd.log10_ha_from_pivot` matches the library's ridge conversion (3.6e-15).

## 4.3 One convention: Argus, Discovery-OU and NANOGrav

**Convention.** We use the parent's N2 convention (`spec/spec.md` task 1.6,
`reference/kernel_systematic.py`): the log10 one-sided residual PSD of the common process,
in s²/Hz, at f = 1/(5 yr) = 6.3376e-09 Hz, with 1/T (T = 16.030 yr, 1.977 nHz) as
context. N2 notes that log10 A and h_a do not compare across kernels, so this note
quotes no OU log10 A at 1/yr. Each source goes through its own spectral model:
- Argus and Discovery-OU: `ou_psd.gw_psd_onesided`. At the pivot this is the pivot plus
  log10 2.
- NANOGrav: A_HD,13/3 = 2.4 (+0.7, −0.6) × 10⁻¹⁵ (median and 90 % interval; Agazie et al.
  2023, as recorded in the N2 note) through a γ = 13/3 power law.

**Verify (N2 reproduction).** Run on the v1-box runs that N2 used, this conversion
reproduces `results/n2_psd.json` (median, 16th, 84th percentiles at both frequencies) to a
largest difference of 8.9e-16 dex. That covers OU14 and OU30 at ε = 0 and ε = 1, and the
pl13 row from that run's log10 A draws. The run's A percentiles also reproduce N2's
A_HD,13/3 exactly (relative difference 0.0). Source: `amplitude.json` →
`task_4_3.n2_reproduction`.

**T1 amplitude row**, log10 one-sided PSD (s²/Hz), 5 / 50 / 95 %:

| Source | f = 1/(5 yr) | f = 1/T |
|---|---|---|
| Argus, v3 probe ε = 0, 400 draws (not a posterior) | −5.845 / −5.592 / −5.384 | −4.362 / −3.765 / −3.490 |
| Discovery-OU14 v3, ε = 0 (4000 draws) | −5.806 / −5.570 / −5.371 | −4.257 / −3.722 / −3.459 |
| Discovery-OU14 v3, ε = 1 (HD; context) | −5.927 / −5.672 / −5.462 | −4.455 / −3.889 / −3.553 |
| Published, HD, γ = 13/3 (90 % interval) | −6.037 / −5.787 / −5.565 | −3.844 / −3.594 / −3.372 |

Argus's per-chain 5/50/95 % at 1/(5 yr): −5.864/−5.656/−5.452, −5.822/−5.584/−5.338,
−5.845/−5.583/−5.402, −5.763/−5.562/−5.382.

**Overlap (T1's caption claim).** The rule was fixed in `amplitude.py` before any Argus
number was read: the pooled 5–95 % Argus draw range at 1/(5 yr) must intersect the
published 90 % interval mapped to the same frequency. **It does.** Argus
[−5.845, −5.384] and published [−6.037, −5.565] share [−5.845, −5.565]. The Argus median
(−5.592) lies inside the published interval, 0.19 dex above its median. Argus and
Discovery-OU at the same box and ε agree to 0.02 dex in the median.

Caveats:
- The Argus draws and the Discovery ε = 0 row are CURN (ε = 0), while the published value
  is an HD fit. On Discovery, ε = 0 → 1 lowers the median by 0.10 dex at 1/(5 yr).
- The published amplitude assumes γ = 13/3. The OU spectra are not power laws, so the 1/T
  column depends on the kernel (N2's finding); 1/(5 yr) is the comparison frequency.

## 4.4 Diagnostic: lnL(Argus) on Discovery OU-14 v3 draws (F6)

This is a diagnostic only (spec D3). We took every second draw of each chain of
`ng15nb_ou14_v3_eps000` (4 × 500 = 2000; sha-256 `d66ddc69…`) and evaluated Argus's sparse
filter at ε = 0 on one A100. The Argus lnL took 232 s (SLURM 23276264; the earlier
run 23274431 gave identical numbers). Δ = lnL(Argus) − lnL(Discovery). Each lnL carries its
own constant, so only the spread of Δ means anything. Sources: `diag_discovery/full.json`,
`readout.json` and `lnl.npz`; `check.json` holds the mapping checks and timing.

**Verify (mapping).**
- 5 draws round-trip Discovery sites → Discovery likelihood parameters → Argus p →
  Discovery parameters to 5.3e-15, and Argus → Discovery → Argus to 0.0. The tolerance is
  1e-10.
- The derived log10 h_a matches Discovery's stored `gw_log10_ha` to 3.6e-15 on all 2000
  draws.
- The pulsar order equals `common.pulsars()`.
- Argus at 3 of its own probe draws reproduces their stored lnL to 1.5e-6 nat.
- No other code reads `diag_discovery/`: grep finds it only in `discovery_lnl.py` and
  its SLURM script.

**Result.**
- The spread of Δ is **sd 3.54 nat**, 5/50/95 % at −5.8/0.0/+5.6 nat about the median.
  The per-chain sd is 3.38–3.65 and the chain means agree to 0.6 nat.
- For scale, lnL itself varies across the draws with sd 7.19 (Discovery) and 8.33
  (Argus), and the two lnL values correlate at r = 0.907.
- **Δ tracks one pulsar, J1705−1903.** Its log10 σp and log10 γp have Spearman ρ = 0.81
  each with Δ, and a linear fit on that pair explains R² = 0.64 of Δ's variance.
- Everything else is much weaker: J1012+5307 (ρ ≈ 0.20), J1903+0327 (ρ ≈ −0.17),
  J1022+1001 σp (0.14) and the GW pivot (0.12). Discovery's lnL is not among the top 10.
- J1705−1903 and J1012+5307 are two of the four pulsars compressed with epoch cells
  (`results/c1/epoch_rule.json`); J1903+0327 is a third. J1705−1903's red noise sits near
  the top of the γp box (draw median log10 γp −4.8 against a −4 ceiling), so it is flat
  (white-like) across the sampled band. There, Discovery's Fourier truncation (100
  per-pulsar red-noise modes and 14 common modes in this run, `resolved_config.ini`) and
  Argus's epoch-cell compression could both differ from Argus's full-band model. Which of
  the two causes it is not diagnosed here.

## Compute

Three SLURM jobs (check 23274205, full 23274431, full rerun 23276264 after dropping the
parameter array from `lnl.npz`), about 11 A100-minutes in total, against a 5 A100-h budget.
