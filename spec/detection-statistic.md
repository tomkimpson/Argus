# Spec: A one-pass state-space detection statistic for the SGWB on NANOGrav 15-yr data

**Status:** draft
**Created:** 2026-11-19  ·  **Last amended:** 2026-12-15 (K3 fired; the simulation null is the headline null, p = 3.0 × 10⁻³; K4 not fired)
**Parent spec:** [`spec/spec.md`](spec.md). This spec replaces the parent's Phases 5–7 and
its headline claim (§1, K0(b)). The parent's Phases 0–4, its data, compression and reference
sections (§3 A1–A5, C1–C4; §4 D1–D3, D5; §5 inputs and environments) and its non-goals (§7)
are inherited and not restated.

## 1. The claim

> ⚠️ DRAFT — revise after K2 (§12 2026-12-14 (c)): this still describes a single fixed noise point; the headline is now the draw-averaged statistic.
>
> ⚠️ DRAFT — revise after K3 (§12 2026-12-15 (h), (i)): the sky-scramble null is not calibrated on this array. The headline is now the CURN-simulation null, p = 3.0 × 10⁻³ (95 % interval 2.4 × 10⁻⁴–7.2 × 10⁻³), which is model-dependent. The resolution floor in the last paragraph is now 1/1001 from 1000 simulations, not the 5000-scramble floor.

> A time-domain state-space (Kalman-filter) likelihood, evaluated at a single best-fit noise
> model on the NANOGrav 15-yr narrowband data set (67 pulsars), yields a correlation
> statistic — the slope of the log-likelihood along the path from uncorrelated to
> Hellings–Downs correlations — that is significant against a sky-scramble null at
> **p ≤ 5 × 10⁻³**. The statistic needs no posterior sampling: one filter pass and its
> derivative per noise setting. The result is stable across the plausible noise settings, the
> null is shown to be calibrated on simulated data, and the common-process amplitude is
> consistent with NANOGrav's.

This is a detection-significance claim, the state-space analogue of NANOGrav's optimal
statistic. It is **not** a Bayes-factor claim. The parent's lnB(HD/CURN) ≥ 2.3 headline is
dropped from Argus unless the speed track (Phase S) reopens it. Discovery-OU's
lnB = 5.18 ± 0.05 is quoted in the paper as the reference pipeline's number, labelled as such.

We do not claim parity with NANOGrav's optimal-statistic p < 10⁻⁴: 5000 scrambles resolve p
only down to 2 × 10⁻⁴ (inherited from the parent's §1).

## 2. Background

Inherited from the parent, plus what has happened since Phase 4:

- **The 67-pulsar joint posterior does not sample at an affordable cost.** Three probes
  (v1, v2, v3 configs) missed every convergence threshold. The last, on v3 (γa ≤ −7.0,
  150 + 100, 4 × A100, 4 d 16.5 h), failed all five of its criteria
  (`workflows/ng15_nb/results/array/probe3_v3_criteria.json`).
- **The cause is cost per gradient, not one bad parameter.** Argus's value-plus-gradient is
  6.6–6.7 s per chain (0.84 s batched over 32 points). The Discovery-OU reference samples a
  nominally equivalent model at an estimated ~10 ms per gradient. A 1000 + 1000 rung at the
  probes' depth-8 trees is ≈ 37 d and ≈ 3,500 A100-h, and the ladder needs five.
- **The reference does not meet the parent's Phase 5 bar either.** Discovery OU-14 at ε = 0
  (v1 box, 4 × 1000 + 1000) has max r̂ 1.035 and min ESS 47
  (`results/summaries/ng15nb_ou14_eps000.json`), and its lnB was accepted as reliable.
- **The kernel carries the detection.** Discovery-OU on the v3 box gives
  lnB(HD/CURN) = 5.18 ± 0.05 (`results/lnb_hd_curn_ou14_v3.json`). The parent's K2 is
  answered: the OU kernel is not the limit.
- **The statistic and its null already exist for the stock filter.** At ε = 0 the
  path-sampling integrand is exactly linear in the ORF,
  d lnL/dε = Σᵢⱼ Gᵢⱼ (Γ − I)ᵢⱼ with G = ∂lnL/∂C at C = I. One reverse-mode gradient with
  respect to the correlation matrix scores any number of scrambles by dot product
  (`workflows/ng15_sgwb_demo/scripts/scramble_ensemble_eps0.py`, validated on MDC2 1b to
  1e-15 per draw; scramble generator `scripts/sky_scrambles.py`).
- **The sparse array filter takes the ORF as an input array**
  (`compression/union.py::array_loglike_sparse`, `inp["orf"]`), so G is reachable there. It
  has not been computed on the sparse path yet.
- **400 Argus draws exist at ε = 0**, produced without any Discovery input:
  `/fred/oz022/tkimpson/Argus-ng15nb-p5c/workflows/ng15_nb/outputs/ng15_nb_v3_probe_eps000/ng15_nb_v3_probe_eps000_results.nc`.
  They are not a converged posterior. Here they serve as a spread of plausible noise
  settings.
- **Why a filter cannot learn the hyperparameters in one pass.** The GWB changes second
  moments (variances and cross-pulsar covariances), not means. Amplitudes enter only the
  process noise, so a state augmented with them has zero first-order innovation sensitivity,
  and the red-noise posteriors are on/off bimodal. A particle version needs rejuvenation
  passes over past data. So the single pass is available for the *statistic at fixed noise*,
  not for the hyperparameter posterior.

## 3. Scientific validity

- **Model.** The parent's model and production box (`configs/frozen/ng15_nb_v3.ini`:
  ridge basis, diffuse timing prior, uniform red-noise boxes γp [−12, −4], σp [−22, −10],
  γa [−11, −7.0], fixed white noise in the compression). Nothing in the likelihood changes.
- **The statistic.** With θ the 136 noise and common-process parameters and Γ the ORF,
  S(θ; Γ) = ∂lnL/∂ε at ε = 0 along C(ε) = (1 − ε) I + ε Γ, which equals
  Σᵢⱼ Gᵢⱼ(θ) (Γ − I)ᵢⱼ. The observed value is S̄(Γ_HD) = Σᵢⱼ Ḡᵢⱼ (Γ − I)ᵢⱼ, with Ḡ the
  mean of G(θ) over the 400 v3 probe draws, which equals the mean of S(θ; Γ_HD) over the
  draws. The draws are unconverged, so S̄ is a draw average, not a posterior average.
  _(amended 2026-12-14: was S(θ̂; Γ_HD) at a best-fit point θ̂; K2 fired, §12)_
- **The null.** S̄(Γ_k) for ≥ 5000 sky-scrambled ORFs Γ_k, each with match
  |M̄| < 0.17 against Γ_HD (the parent's D6 rule). The one-sided p is the fraction of
  scrambles with S ≥ the observed value, counted as (n + 1)/(N + 1), with its binomial
  uncertainty.

**Assumptions and approximations.**
- **B1. A fixed set of noise settings (the 400 draws) stands in for the noise posterior.**
  _(amended 2026-12-14: was "a fixed noise point")_ It holds if S varies
  little, relative to the null's width, across the noise settings the data allow. Tested in
  Phases 1 and 2 (K1, K2). It breaks if the on/off red-noise states of a few pulsars move
  the statistic by more than the null's width.
- **B2. Sky scrambles give a calibrated null when the noise is fitted to the same data.**
  Tested on simulated data in Phase 3 (V3, K3). V3 scores simulations at the real-data
  draws without refitting, so it does not test the refit; the paper says so. _(amended 2026-12-14)_ NANOGrav makes the same assumption for
  their optimal statistic.
- **B3. The slope at ε = 0 is the detection statistic, not the evidence.** It ranks
  geometries by d lnZ/dε at CURN. A percentile here is not an lnB percentile.
- **B4. The best-fit point may sit on a box edge** (e.g. γa at −7.0, σp of "off" pulsars
  anywhere on a flat plateau). The optimum is then not unique. This is why the claim
  requires stability across optima, not a single number.
- A1–A5 of the parent are inherited.

**Correctness checks** (each is a gate in §11):
- **V1. The contraction is exact on the sparse filter.** On ≥ 10 of the existing draws, the
  dot product Σ G (Γ − I) agrees per draw with a scalar forward derivative of lnL in ε
  (JVP or central finite difference), for Γ_HD and for one scramble, to a relative error
  ≤ 1e-6.
- **V2. The value path is unchanged.** lnL from the statistic code at ε = 0 equals
  `SparseArrayFilter.get_likelihood` at the same θ to ≤ 1e-8 nats, and the parent's C2
  goldens (63618.93, 59454.72) still pass after any library change.
- **V3. The null is calibrated.** On ≥ 200 data sets, each simulated from Argus's own model
  at a seeded random v3 probe draw with the common process **uncorrelated** across pulsars
  (CURN), and each scored with Ḡ over the same 400 real-data draws, the scramble p-values
  are uniform: the false-alarm rate at nominal 5 % lies in [2 %, 9 %], and a KS test against
  uniform gives p > 0.01. The noise is not refitted per simulation (user decision,
  2026-12-14: a refit would mean rerunning the 4.7-day probe). _(amended 2026-12-14)_
- **V4. The statistic has power.** On ≥ 200 simulated data sets, each at a seeded random
  probe draw with HD correlations at that draw's common-process amplitude and scored as in
  V3, _(amended 2026-12-14)_ the median p is reported, and it is ≤ 0.05. If it is not, a real-data
  non-detection would be uninformative and the paper says so.
- **V5. Agreement with the reference (reported, loosely gated).** The mean of S(θ; Γ_HD)
  over the 400 Argus draws is compared with the Discovery OU-14 v3 ε = 0 integrand mean.
  - > ⚠️ DRAFT — revise: proposed gate is agreement within one draw-to-draw standard
    > deviation of the Discovery integrand (4.1 on the v1 box, where the mean is 24.6). The
    > two likelihoods differ by construction (14 common Fourier modes against a full-band
    > common process), so this number is a guess until Phase 1 measures it.

## 4. Approach

**D1. Detect with the ε = 0 score at a fixed noise point, not with a sampled Bayes factor.**
**Why:** the sampler route needs 10⁵–10⁶ gradients per rung at 6.6 s each, over five rungs,
and no approved lever closes that. The statistic needs one gradient per noise setting. It is
the parent's K0(a) made self-standing, and it uses what a state-space filter gives
naturally.
**Alternatives considered:**
- *Lever B (a sampled per-pulsar flat-PSD term) and a fourth probe.* Fixes one owner trade
  at best; does not supply the missing factor of 10–40. A 150 + 100 probe cannot resolve
  r̂ at 1.05.
- *State augmentation or a particle filter over the hyperparameters.* See §2: no first-order
  sensitivity to amplitudes, and particle rejuvenation re-runs the filter.
- *The long-baseline subset* (parent K4's pivot). Its cost saving is unmeasured, and it
  drops data the statistic route can keep.

**D2. Headline noise treatment: a best-fit point from a multi-start optimiser, with the
spread shown.** (User decision, 2026-11-19.)
- θ̂ maximised lnL at ε = 0 inside the v3 box, from 32 starts run in lockstep on one A100:
  16 uniform in the box, 8 from Argus's single-pulsar posteriors, 8 from the 400 v3 probe
  draws. The surface is multimodal (which component owns each pulsar's red signal), so θ̂
  is the best of the basins found, not a certified global maximum; the guard is that it
  must reach the highest lnL among the probe draws. _(amended 2026-12-01)_
- The paper reports S and p at θ̂, their range across the other optima within ΔlnL ≤ 3 of
  the best (gated, K2), and the spread of S over the 400 existing Argus draws (shown as a
  band, not gated).
- _(superseded 2026-12-14: K2 fired and the user switched the headline to the
  draw-averaged statistic, the alternative below. The optimiser's results stay in the paper
  as the spread of near-best fits. See §12.)_
**Why:** an optimiser costs hundreds of gradient evaluations and uses batched throughput
(0.84 s per evaluation), which a NUTS chain cannot. The unconverged draws are honest as a
spread of settings and dishonest as a posterior.
**Alternatives considered:**
- *Average S over Argus chain draws* (the parent's D6). The chains fail every convergence
  threshold, so the average is over a non-posterior. Kept as K2's pivot.
> ⚠️ DRAFT — revise: "ΔlnL ≤ 3" as the definition of a plausible optimum is a guess; fix it
> after Phase 2 shows the spread of optima.

**D3. Argus is independent of Discovery.** (User decision, 2026-11-19.)
- Nothing from Discovery may seed, warm-start, reweight or tune the Argus result: no
  initial points, mass matrices, step sizes or draws.
- Optimiser starts come from the prior box, from Argus's own single-pulsar posteriors
  (parent Phase 3), or from Argus's own v3 probe draws (§2; amended 2026-12-01).
- Discovery is allowed as a comparison (V5, T1) and as a diagnostic (the appendix ΔlnL
  check in Phase 4).

**D4. Reuse the linear-in-ORF trick; port it to the sparse filter as workflow code.**
New code lives in `workflows/ng15_nb/stat/`. The library filter is not edited for the
statistic. `scramble_ensemble_eps0.py` and `sky_scrambles.py` are imported or copied with
their validation, not rewritten.
**Why:** the trick is validated, and the user's standing preference is to change analysis
scripts before library source.

**D5. Speed work is a separate, time-boxed track** (Phase S: 3 weeks, 100 A100-h, benchmarks
only; user decision 2026-11-19). It reopens the Argus Bayes factor only through a parent
amendment, and only if per-chain value-plus-gradient gets ≥ 30× faster.
**Why:** each lever also makes the statistic cheaper, but none is needed for the claim, so
the track must not be able to stall it.

## 5. Data and reproducibility

Inputs, environments, seeds, provenance and pinning are the parent's (§5). Additions:

- **Existing draws.** The v3 probe `.nc` (path in §2) lives in a pinned worktree that is
  not tracked. Phase 1 records its SHA-256 and copies the readout, not the chain, into
  `workflows/ng15_nb/results/stat/`. Read it with h5py; posterior keys carry a site prefix
  (reuse the loaders in `array/probe3_criteria.py`).
- **Scramble ensembles** are seeded, saved as `.npz` under `workflows/ng15_nb/data/scrambles/`
  (gitignored), with a tracked summary JSON carrying the seed, count, match threshold and
  hash.
- **G matrices** (one 67 × 67 array per noise setting) are saved, so new ensembles are free
  to rescore.
- **Compute.**
  - > ⚠️ DRAFT — revise: every figure below is an estimate from the Phase 2 benchmark
    > rates (6.7 s per value-plus-gradient per point, 0.84 s batched over 32). The cost of a
    > gradient with respect to the 67 × 67 ORF is unmeasured; it is assumed equal to one
    > value-plus-gradient.
  - Phase 1: 400 gradients ≈ 1 A100-h, scrambles on CPU. Budget 10 A100-h.
  - Phase 2: 32 starts in lockstep at ≈ 5 likelihood evaluations per step (measured on
    the 3-pulsar subset, line-search cap 10) × 27 s per batched evaluation ≈ 2.3 min per
    step; 500–1000 steps ≈ 20–40 h on one A100. Budget 45 A100-h (was 30; amended
    2026-12-01), now ≈ 103 A100-h: ≈ 78 spent by the first run plus a 25 A100-h capped
    rerun (amended 2026-12-13).
  - Phase 3: 400 simulations × G at all 400 draws (0.56 s per draw batched, measured in
    Phase 1) ≈ 25 A100-h, no refits. Budget 50 A100-h. _(amended 2026-12-14)_ Extended
    2026-12-15 (§12 (h)): 800 more CURN simulations, about 52 A100-h, so Phase 3 ≈ 80 A100-h.
  - Phase 4: no profile; task 4.4's ≈ 2000 Discovery-draw evaluations ≈ 1 A100-h. Budget
    5 A100-h, was 40. _(amended 2026-12-14)_
  - Phase S: 100 A100-h (fixed).
  - Total ≈ 298 A100-h: Phase 1 10, Phase 2 ≈ 103, Phase 3 ≈ 80, Phase 4 5, Phase S 100
    (230 confirmed 2026-11-26; +15 for Phase 2 on 2026-12-01; +58 Phase 2 and −35 Phase 4 on
    2026-12-13/14, not re-confirmed by the user; +30 Phase 3 on 2026-12-15, §12 (h)). The parent's 1000 A100-h budget predates the three probes, whose
    spend has not been totalled here. The user confirms the new total before Phase 2.
- **GPUs:** A100 only (`--partition=milan-gpu --gres=gpu:a100:N`). Readouts that take more
  than a minute run on SLURM, not the login node.

## 6. The paper

> ⚠️ DRAFT — revise after K2 (§12 2026-12-14 (c)): "at a fixed noise model" is stale; the headline is now the draw-averaged statistic.
>
> ⚠️ DRAFT — revise after K3 (§12 2026-12-15 (h), (i)): "a sky-scramble p ≤ 5 × 10⁻³" in the Contribution, "the null is calibrated" in Story item 3 and "against the scramble null" in Story item 4 are stale. The headline null is the CURN simulations (p = 3.0 × 10⁻³), and the scramble null is shown to be too narrow on this array.

**Contribution.** A Kalman-filter likelihood detects Hellings–Downs correlations in the
NANOGrav 15-yr data at a sky-scramble p ≤ 5 × 10⁻³ using one filter pass at a fixed noise
model, independently of any Fourier-basis pipeline.

**Story.**

1. Introduction — every published GWB detection uses a Fourier-basis likelihood; a
   time-domain confirmation is missing, and this paper supplies one.
2. Method — the state-space model, exact epoch compression, and why the correlation
   statistic is one pass and linear in the ORF while the hyperparameter posterior is not.
3. Validation — the null is calibrated and the statistic has power on simulated data; the
   likelihood matches a dense oracle and a Fourier reference pulsar by pulsar.
4. Result — the observed statistic against the scramble null on NG15, and its stability
   across noise settings.
5. Comparison — amplitude and significance against NANOGrav and against a kernel-matched
   Fourier reference; what the OU kernel does and does not allow us to say.
6. Discussion — the cost of a full posterior in the time domain (the honest negative
   result), and what would make it affordable.

**Figures, tables and key numbers.**

| ID | Shows | Caption claim it must support | Where | Produced in |
|----|-------|-------------------------------|-------|-------------|
| F1 | Simulation-null (1000 CURN) histogram of the draw-averaged S̄, with the scramble null as a secondary, observed value marked _(amended 2026-12-15)_ | Null histogram of the draw-averaged S̄ from 1000 CURN simulations at the probe draws, observed value marked: the observed S̄ = 22.07 is reached by 2 of 1000 (p = 3.0 × 10⁻³, 95 % interval 2.4 × 10⁻⁴–7.2 × 10⁻³; one-sided Gaussian-equivalent z ≈ 2.7). The sky-scramble null (p = 2.0 × 10⁻⁴, the floor of 5000 scrambles) is shown as a secondary and is too narrow by a factor 1.27 in sd on this array (K3). _(amended 2026-12-15, §12 (i), (j))_ | main §4 | Phase 3 |
| F2 | S and p at each optimum and across the 400 Argus draws | The detection does not depend on the noise point: across the plausible optima and the four chain means the statistic stays within K1/K2's stability bound (a span of at most 1 in z = (S − null mean)/null sd), with the per-draw spread shown as a band. ⚠️ DRAFT — revise after K2 (§12 2026-12-14 (c)): the near-best optimiser end points span 2.50 in z (1.39 without single3), so this bound does not hold across them | main §4 | Phases 1, 2 |
| F3 | Scramble p-values on simulated data, without and with HD correlations | Scramble p-values on simulated data. With no correlations (1000 CURN simulations) the p-values are not uniform: the false-alarm rate is 10.3 % at nominal 5 % and 3.6 % at 1 %, because Γ_HD on NG15's clustered sky has 1.46 × the power of an isotropic scramble. With HD at each draw's amplitude (200 simulations) the median p is 8.0 × 10⁻⁴. _(amended 2026-12-15, §12 (i))_ | main §3 | Phase 3 |
| F4 | The draw-averaged S̄ _(amended 2026-12-14)_ recomputed on the data truncated to increasing time spans | The statistic grows with the data span as a real background should | main §4 | Phase 5 |
| T1 | p (Argus draw-averaged, with the near-best optimiser end points as a range), NANOGrav's optimal-statistic and Bayes-factor p; common amplitude from Argus (5/50/95 % over the 400 draws, not a posterior) _(amended 2026-12-14)_, Discovery-OU and published; Discovery-OU and published lnB as reference rows | Argus's draw range of the amplitude overlaps the published interval _(amended 2026-12-14)_ (at 1/(5 yr), one-sided log10 PSD: Argus 5–95 % [−5.845, −5.384] against published 90 % [−6.037, −5.565]; Argus draws are ε = 0, the published fit is HD; PR #141), and its significance is of the same order as NANOGrav's scramble p = 1.6 × 10⁻³ | main §5 | Phases 3, 4 |
| F5 | Pair scores Gᵢⱼ binned by angular separation, with the HD curve | The pairs that drive S follow the Hellings–Downs pattern in sign | appendix A | Phase 3 |
| F6 | lnL(Argus) − lnL(Discovery-OU) on Discovery draws | On 2000 Discovery OU-14 v3 draws the two likelihoods differ by a spread of 3.5 nats (sd), tracked by J1705−1903's red-noise parameters (Spearman ρ 0.81, R² 0.64), an epoch-cell pulsar with a flat red spectrum (diagnostic only; filled 2026-12-14, PR #141) | appendix B | Phase 4 |
| N1, N2, F4-parent | Compression accuracy, kernel systematic, per-pulsar PSD scatter (parent §6) | As in the parent | appendix C | done (parent Phases 1–3) |
| N3 | Cost per gradient before and after each speed lever | A full time-domain posterior costs Z A100-h per rung; lever W gives a factor V | appendix D, cited in §6 | Phase S |

> ⚠️ DRAFT — revise: F4 is the "online" figure and is the least certain. The diffuse
> timing-model term is fitted to the whole span, so a truncated-span rerun (noise held
> at the draws or refitted; amended 2026-12-14) is the honest construction, not a running sum. Whether it is main text,
> and whether the noise is refitted per span, is decided when Phase 5 is reached. F5's
> caption claim has no number yet.

**Appendix policy.** The main text carries the statistic, its null, its calibration and its
stability. Likelihood validation inherited from the parent, the Discovery diagnostics and
the speed benchmarks are appendices: they support trust in the method but are not steps in
the argument.

## 7. Non-goals

The parent's §7, with one exception: the parent lists #108 (the parallel filter) as a
non-goal, and Phase S's task S.4 benchmarks it. That exception covers a benchmark only.
Plus:

- An Argus Bayes factor, a path-sampling ladder, or a converged 136-dimensional posterior,
  unless Phase S reopens them through a parent amendment.
- Any further 4-chain 67-pulsar NUTS probe.
- Lever B (a sampled per-pulsar flat-PSD term) and any change to the likelihood or the box.
- Seeding, warm-starting, reweighting or tuning Argus from Discovery output (D3).
- State augmentation with hyperparameters, particle filters, SMC, or any claim of real-time
  detection. "One pass" means one pass at fixed noise.
- A null on lnB, phase-shift nulls, and per-frequency statistics.
- Fixing the MDC2 noise-JSON symlink and rerunning MDC2 results. That is a separate small
  PR and feeds nothing here.
- Resolving the J0645+5158 and B1855+09 questions from the v3 probe criteria. Those criteria
  are retired with the probe route.

## 8. Kill criteria

- **K1 (Phase 1, the opening test).** On the 400 existing draws, with ≥ 5000 scrambles:
  stop and return to the user if **either**
  - the pooled-mean statistic has scramble p > 0.05, **or**
  - the four chains' statistics span more than 1 in z = (S − null mean)/null sd.
  (User decisions, 2026-11-19 and 2026-11-26. Passing shows the route can carry the claim,
  not that the claim holds. The p-span is still reported beside the z-span but does not gate:
  near the 2 × 10⁻⁴ floor it is counting noise. The per-draw spread of S is reported as a
  band and never gated. _(amended 2026-11-26: was a factor of 10 in p)_)
- **K2 (Phase 2). The fixed noise point is ill-defined.** Fewer than 8 of 32 starts
  converge, or the statistic across the optima within ΔlnL ≤ 3 of the best spans more than 1
  in z (p-span reported, not gated; amended 2026-11-26). Pivot, with the user, to the
  draw-averaged statistic (D2's alternative) and say in the paper that it is not a posterior
  average. _(Fired 2026-12-14 and the switch was made with the user; see §12.)_
- **K3 (Phase 3). The null is not calibrated.** V3 fails. The scramble p then means
  nothing at fixed noise. Stop; the fallback is a null built from the V3 simulations at the
  draws (amended 2026-12-14), which
  the user must approve because it makes the significance model-dependent.
  _(Fired 2026-12-15; the simulation null was adopted with the user; see §12 (h).)_
- **K4 (Phase 3). The claim is not reached.** The headline p (draw-averaged, amended 2026-12-14) is > 5 × 10⁻³. Report the
  achieved p honestly and return to the user. V4's measured power says whether the shortfall
  is the method or the data.
  _(Not fired 2026-12-15 on the point estimate p_sim = 3.0e-3 under the simulation null; 95 % Monte Carlo interval 2.4e-4–7.2e-3; see §12 (i).)_
- **K5 (Phase S). The time box.** The track closes at 3 weeks or 100 A100-h, whichever
  comes first. Below a 30× gain in per-chain value-plus-gradient, the Argus Bayes factor
  stays out of scope. At or above it, the user decides whether to reopen the ladder.

## 9. Open questions

- [NEEDS CLARIFICATION: whether reverse-mode differentiation with respect to the ORF works
  through the sparse filter's checkpointed segments at the same memory and cost as the
  parameter gradient. Task 1.1.]
- [NEEDS CLARIFICATION: whether 5000 scrambles with match < 0.17 are obtainable for the
  67 NG15 sky positions in reasonable attempts. Task 1.3.]
- [NEEDS CLARIFICATION: the optimiser (L-BFGS or Adam in the unconstrained coordinates) and
  its convergence test. Task 2.1 fixes both before the 32-start run.]
- [NEEDS CLARIFICATION: whether a simulator for the compressed layout exists. If not, it is
  built in task 3.2: draw the states and the scalar observations from the model with the
  compression's H rows and σ_w, timing coefficients set to zero (they are marginalised
  under the diffuse prior).]
- ~~How to simulate the remainder~~ — resolved 2026-12-14 (§12): option A, redraw
  b₀ ~ N(0, A₀) and c₀ ~ χ² from the design, timing coefficients at zero
  (`results/stat/null/remainder_design_2026-12-14.md`).
- ~~What replaces θ̂ downstream~~ — resolved 2026-12-14 (§12): simulations at random
  draws scored with Ḡ, no refits.
- ~~How the amplitude interval is defined at fixed noise~~ — resolved 2026-12-14 (§12):
  5/50/95 % of the pivot amplitude over the 400 draws, no profile.

## 10. Risks

| Risk | Early warning |
|---|---|
| S swings with the on/off state of a few pulsars (B1) | Per-chain p-values in Phase 1 differ by more than 10× (K1); S correlates draw by draw with J1713+0747's or J0645+5158's σp |
| The optimiser returns many inequivalent optima on flat plateaus (B4) | lnL spread among converged starts > 3 nats, or θ̂ on several box edges |
| A maximum-likelihood noise point overfits and inflates or deflates S relative to a posterior average | S at θ̂ lies outside the 5–95 % range of S over the 400 draws (it did, 2026-12-14; the headline is now the draw average, §12) |
| The scramble null is too narrow at fixed noise (B2) | False-alarm rate above 9 % in V3 |
| Simulations from the OU model are kinder than real data | V3 passes but the real-data scramble histogram is visibly non-Gaussian or skewed where the simulated ones are not |
| The ORF gradient costs far more than a parameter gradient | Task 1.1's first timing exceeds 30 s per draw |
| The speed track absorbs attention | Phase S work appearing in a statistic-track PR; the time box in K5 |
| The independence rule is broken by convenience | Any Discovery path appearing in `stat/` code outside the V5 and F6 comparisons |

## 11. Task list

**Waves.** W0: P0 → W1: P1 (kill check) → W2: P2 ∥ PS → W3: P3 ∥ P4 → W4: P5 → W5: P6.
Nothing fans out before P1's K1 is evaluated.

### Phase 0 — Housekeeping and the parent's record

**Goal:** make the state of the old route durable before the new one starts.
**Feeds:** infra; §6 text (the negative result in the Discussion)
**Depends on:** —
**Touches:** `spec/spec.md` (§8, §11, §12 only), `spec/detection-statistic.md`,
`workflows/ng15_nb/results/stat/inputs.json`, remote branch _(amended 2026-11-20)_
**Done when:** `phase-5-array-pilot` exists on the remote, and the parent's §12 carries a
dated entry that the user has approved.
**PR:** #138 (merged 2026-11-20)

- [x] 0.1 Push `phase-5-array-pilot` (27 commits, local only) → infra — verify by
      `git branch -vv` showing an upstream with 0 ahead.
- [x] 0.2 Parent §12 entry: the v3 probe FAIL with its five numbers, K4 evaluated as
      triggered, the pivot taken (this spec, not the long-baseline subset), and Phases 5–7
      marked superseded with a link here → §6 text — verify by the user approving the
      wording before it is committed.
      _(done: wording approved with the Phase 0 plan, 2026-11-20; A1 caveat added after review)_
- [x] 0.3 Record the SHA-256 of the v3 probe `.nc` and the Discovery OU-14 v3 ε = 0 chain
      in `workflows/ng15_nb/results/stat/inputs.json` → infra — verify by recomputing both hashes.

### Phase 1 — The opening test on the existing draws

**Goal:** find out, for about one GPU-hour, whether the statistic is significant on real
NG15 and how much it moves with the noise setting.
**Feeds:** F2, V5 row of T1
**Depends on:** P0
**Touches:** `workflows/ng15_nb/stat/`, `workflows/ng15_nb/results/stat/opening/`,
`workflows/ng15_nb/data/scrambles/`
**Done when:** a committed readout gives the pooled and per-chain p-values with binomial
uncertainties, V1 and V2 pass, and K1 is evaluated in writing.
**PR:** #139 (merged 2026-11-20)

- [x] 1.1 `stat/orf_gradient.py`: G(θ) = ∂lnL/∂C at C = I through
      `array_loglike_sparse`, with wall time and peak memory logged → infra — verify by V2
      (lnL equal to `SparseArrayFilter.get_likelihood` to ≤ 1e-8 nats at 3 draws).
- [x] 1.2 Validate the contraction → infra — verify by V1 (per-draw relative error ≤ 1e-6
      on ≥ 10 draws, for Γ_HD and one scramble, against a scalar derivative in ε).
- [x] 1.3 Generate ≥ 5000 scrambles for the 67 NG15 positions with match < 0.17, seeded
      → F1, F2 — verify by the summary JSON reporting count, maximum match and hash, and
      by regenerating the first 10 from the seed.
- [x] 1.4 Compute and save G for all 400 draws (SLURM, one A100) → F2 — verify by 400
      finite 67 × 67 arrays and a rerun of 5 draws matching to 1e-8. (G need not come out
      symmetric if the filter reads one triangle of the ORF; the contraction is still
      exact. Symmetrise only for F5.)
- [x] 1.5 Readout: S per draw; pooled-mean and per-chain-mean S against the scramble
      distribution; p-values; S against J1713+0747's and J0645+5158's σp draw by draw
      → F2 — verify by the per-draw S for Γ_HD reproducing task 1.2's values exactly.
- [x] 1.6 Compare the pooled-mean S with the Discovery OU-14 v3 ε = 0 integrand mean
      → T1 — verify by V5, and by a written line fixing or replacing V5's tolerance.
- [x] 1.7 Evaluate K1 → §6 text — verify by a dated note in `results/stat/opening/` that
      quotes both trigger quantities and the verdict.
      _(done: K1 does not fire — pooled p = 2.0e-4, the 5000-scramble floor, z = 6.96;
      chain-p span 1.0; V1 1.4e-11/7.7e-11, V2 0.0 nats; V5 Δ = −0.14 draw sd;
      `workflows/ng15_nb/results/stat/opening/K1_2026-11-20.md`)_

### Phase 2 — The best-fit noise point

**Goal:** find θ̂ and show how well defined it is.
**Feeds:** F2, T1
**Depends on:** P1 (K1 passed)
**Touches:** `workflows/ng15_nb/stat/fit/`, `workflows/ng15_nb/results/stat/fit/`
**Done when:** ≥ 8 of 32 starts converge, the optima and their S and p are tabulated, and
K2 is evaluated. _(Closed 2026-12-14 by K2 firing, not by this condition: 4 of 32
converged. See §12.)_
**PR:** #140 (merged c26aac7; K2 fired)

- [x] 2.1 Optimiser driver over the v3 box at ε = 0, vmapped over 32 starts drawn from the
      prior box, Argus's own single-pulsar posteriors and the v3 probe draws; convergence
      test fixed in the script before the run → infra — verify by 8 starts on a 3-pulsar
      subset of the real data where starts that land in the same basin reach lnL values
      agreeing to ≤ 0.1 nat. _(amended 2026-12-01: was "all 8 agree to ≤ 0.1 nat"; the
      subset has five basins spanning 1.92 nat, `results/stat/fit/subset3/`)_
- [ ] 2.2 The 32-start run on NG15 (one A100, checkpointed) → F2 — verify by the count of
      converged starts and the lnL of each, with no Discovery path in the job's inputs, and
      by the best lnL reaching at least the highest stored lnL of the 400 probe draws
      (added 2026-12-01). _(closed without a tick 2026-12-14, `results/stat/fit/ng15w/`: 4 of 32
      converged at the last check; the best end point, 7786952.02, beats the best probe
      draw's 7786931.36, but the best converged one (box4) does not, so `optima.json` reads
      `best_reaches_probe_max: false`)_
- [ ] 2.3 G, S and p at every converged optimum → F2, T1 — verify by task 1.5's readout
      code run unchanged on the optima. _(run on all 32 end points, `readout.json`, but
      closed without a tick: fit_G's lnL recompute misses its 1e-6 nat tolerance by
      1.5e-3 nat at 67 pulsars, and `G.json` reads `pass: false`)_
- [ ] 2.4 Where θ̂ sits: box edges, the on/off state of each pulsar, and S at θ̂ against the
      5–95 % range of S over the 400 draws → §4 text — verify by a table in the results
      note listing every parameter within 1 % of a bound. _(superseded 2026-12-14: K2
      fired, so there is no θ̂)_
- [x] 2.5 Evaluate K2 and fix D2's "plausible optimum" rule → F2 — verify by a dated note
      and a §12 entry if the rule changes. _(done 2026-12-14: K2 fired; §12)_

### Phase 3 — The null, its calibration and the headline number

**Goal:** the paper's significance, and the evidence that it means what it says.
**Feeds:** F1, F3, F5, T1
**Depends on:** P2
**Touches:** `workflows/ng15_nb/stat/sim/`, `workflows/ng15_nb/results/stat/null/`,
`workflows/ng15_nb/data/scrambles/` (a second, separately named ensemble)
**Done when:** F1's p is reported at its resolution, V3 and V4 are evaluated, and K3 and K4
are evaluated.
**PR:** #143 (3.1, 3.5); #142 (3.2–3.4, 3.6; K3 fired 2026-12-15, simulation null adopted)

- [x] 3.1 Headline: S̄(Γ_HD) from the pooled-mean G of the 400 draws against ≥ 5000
      scrambles, one-sided p with binomial uncertainty → F1, T1 — verify by rescoring Ḡ with a second,
      independently seeded ensemble and the two p-values agreeing within their
      uncertainties.
      _(done: S̄ = 22.068; ensemble 1 (seed 20261120) reproduces Phase 1 exactly, p = 2.0e-4
      ± 2.0e-4 (floor), null mean −0.040, sd 3.178, z = 6.96; ensemble 2 (seed 20261214,
      max match 0.17 rule) p = 2.0e-4 ± 2.0e-4 (floor), null mean 0.022, sd 3.157,
      z = 6.98; |Δp| = 0, which is vacuous here because both p sit at the floor; the
      informative agreement is z 6.96 against 6.98 and null KS p = 0.51;
      `results/stat/null/headline.json`)_
- [x] 3.2 Simulator for the compressed layout at a given θ (amended 2026-12-14: was "at θ̂"),
      redrawing the remainder accumulators as well as the scalars (see §9) → F3 — verify,
      at each of 3 probe draws, by (i) the mean parameter gradient of lnL at that θ over 50
      simulated data sets being zero within 3 Monte Carlo standard errors
      in every parameter (amended 2026-12-14: "within" means |t| ≤ 4.7, the two-sided 1 %
      family-wise bound over the 136 × 3 = 408 tests; 3 SE would fail a correct simulator
      ≈ 82 % of the time; a coordinate also passes if |mean| is within its arithmetic floor,
      the largest difference between mathematically identical evaluations of the gradient:
      batched against unbatched, checkpoint segment 64 against 128 (all at C = I) — amended 2026-12-14
      after (i) failed on γp·T ≪ 1 coordinates, `results/stat/null/check_i_2026-12-14.md`),
      (ii) the normalised innovations having variance 1 within 2 %, (iii) no real-data array
      being read on the simulated path, and (iv) the ε-score S(θ; Γ) at the simulating θ
      having mean zero, |t| ≤ 4.7, for Γ_HD and one scramble (added 2026-12-14).
      _(done: option A, `stat/sim/simulate.py`; at draws (0,0), (1,50), (3,99), floor at
      C = I: (i) fails on 2 flat-γp coordinates; see §12 (g) — J1802−2124 γp at (0,0),
      t 301.9, |mean| 3.6e-6 against floor 3.1e-6; J0610−2100 γp at (3,99), t −72.4, 6.5e-7
      against 6.3e-7; J0509+0856 γp passes on its floor (2.9e-17 ≤ 7.9e-17); every other
      coordinate |t| ≤ 4.64; (ii) innovation variance 1.0008, 1.0030, 1.0014; (iii)
      NaN-poisoned y, b₀, c₀ give a bit-identical simulation; (iv) ε-score t for Γ_HD
      −1.82, −1.02, 0.57 and for a scramble 0.03, 0.39, −1.85;
      `results/stat/null/sim_verify.json`, `route_means_C_I.json`, `b0_probe.json`)_
- [x] 3.3 200 CURN simulations (no cross-correlation), each at a seeded random probe draw
      and scored with Ḡ over the 400 draws (G at every draw saved per simulation); no refits
      (amended 2026-12-14) → F3 — verify by V3.
      _(done, V3 failed and K3 fired, see §12 (h); extended to 1000 CURN simulations:
      false-alarm rate 10.3 % at nominal 5 % (103/1000; gate 2–9 %), 3.6 % at 1 %, KS p
      2.3e-5, scramble z sd 1.275; the cause is the true sky's Γ_HD power, 1.46× an
      isotropic scramble's (`scramble_dispersion_2026-12-15.md`);
      `results/stat/null/null_readout.json`, `F3_draft.png`)_
- [x] 3.4 200 simulations with HD correlations, each at a seeded random probe draw and that
      draw's amplitude, scored as in 3.3 (amended 2026-12-14) → F3 — verify by V4.
      _(done: V4 passes, median p 8.0e-4 over 200 HD simulations, 85.5 % at p ≤ 0.05, 42 %
      at the floor; z 5/50/95 % 0.81/4.02/9.20; optimistic while K3 fires (3.3);
      `results/stat/null/null_readout.json`)_
- [x] 3.5 Pair scores binned by angular separation → F5 — verify by the binned values
      summing back to S to 1e-10.
      _(done: 2211 pairs of the symmetrised Ḡ in 15 equal-count bins sum to S̄ within
      3.6e-15; reported only: binned mean pair score has HD's sign in 11 of 15 bins, the
      four misses within 0.71 se of zero; `results/stat/null/pair_scores.json`, draft
      `F5_draft.png`)_
- [x] 3.6 Evaluate K3 and K4 → §4 text — verify by a dated results note quoting every
      number with its source file.
      _(done: K3 fired (§12 (h)); the simulation null was adopted; K4 not fired on the point
      estimate p_sim = 3/1001 = 3.0e-3 (z 3.77; 2 of 1000 CURN S̄ ≥ 22.07), 95 %
      Clopper–Pearson interval 2.4e-4–7.2e-3 (§12 (i)); `results/stat/null/K3_K4_2026-12-15.md`)_

### Phase 4 — Amplitude and comparison

**Goal:** the consistency half of the claim, and the reference rows of T1.
**Feeds:** T1, F6
**Depends on:** P2
**Touches:** `workflows/ng15_nb/stat/amplitude/`, `workflows/ng15_nb/results/stat/amplitude/`
**Done when:** T1's amplitude row is filled for Argus, Discovery-OU and the published
value in one convention, and the overlap is stated.
**PR:** #141

- [x] 4.1 Decide the interval definition (§9) and record it in §12 → T1 — verify by the
      user's approval of the entry. _(done 2026-12-14: draw quantiles, §12)_
- [x] 4.2 The pivot amplitude's 5/50/95 % over the 400 v3 probe draws, per chain and
      pooled, labelled as unconverged draws, not a posterior (amended 2026-12-14: was an
      11-point profile from θ̂) → T1 — verify by recomputing the quantiles straight from the
      `.nc` with the h5py loaders in `array/probe3_criteria.py` and matching to 1e-12.
      _(done: two-sided pivot pooled 5/50/95 % −6.147/−5.893/−5.685, chain medians −5.957 to
      −5.863; probe3_criteria recompute differs by 0.0; `results/stat/amplitude/amplitude.json`)_
- [x] 4.3 Put Argus, Discovery-OU and the published amplitude in one convention (the
      library pivot is two-sided: add log10 2 for one-sided) → T1 — verify by the
      conversion reproducing the parent's N2 numbers.
      _(done: N2 reproduced to 8.9e-16 dex; one-sided PSD at 1/(5 yr), 5/50/95 %: Argus
      −5.845/−5.592/−5.384, Discovery-OU v3 ε = 0 −5.806/−5.570/−5.371, published
      −6.037/−5.787/−5.565; the ranges overlap; `results/stat/amplitude/NOTE.md`)_
- [x] 4.4 Diagnostic only: lnL(Argus) on ~2000 Discovery OU-14 v3 draws, the spread of the
      difference and what it tracks → F6 — verify by the parameter mapping round-tripping
      5 draws through both parameterisations to 1e-10, and by the output directory being
      read by no other task.
      _(done: round trip 5.3e-15; Δ sd 3.54 nat over 2000 draws, tracked by J1705−1903's
      red noise (Spearman ρ 0.81, R² 0.64); `results/stat/amplitude/diag_discovery/`)_

### Phase S — Speed track (time-boxed: 3 weeks, 100 A100-h, benchmarks only)

**Goal:** measure what each structural lever buys per gradient.
**Feeds:** N3; §6 text (Discussion)
**Depends on:** P1 (K1 passed)
**Touches:** `python/argus/jax_kalman_filter.py`, `workflows/ng15_nb/compression/`,
`workflows/ng15_nb/results/speed/`, `test/`
**Done when:** each lever has one measured attempt or a written reason it was not
attempted, K5 is evaluated, and no sampling run has been submitted.
**PR:** _not started_

- [ ] S.1 Baseline at the production layout: value, value-plus-gradient, single and
      batched over 32, with a per-step profile → N3 — verify by reproducing 0.84 s batched
      and 6.7 s single to within 15 %.
- [ ] S.2 Forward-mode derivative for a single direction (the ε score at one Γ) → N3 —
      verify by agreement with the reverse-mode contraction to 1e-8 relative, and its wall
      time against S.1's value time.
- [ ] S.3 Timing columns out of the per-step path (the 268 × 1,607 gain traffic) → N3 —
      verify by lnL equal to the baseline to ≤ 1e-8 nats at 5 points, V2's goldens passing,
      and the measured speed ratio.
- [ ] S.4 The parallel-scan filter at the production step count (~15k). The existing
      square-root version (`feat/kalman-sqrt-parallel`, `_run_kalman_filter_marginal_parallel`)
      predates the diffuse prior and covers the dense marginal path only, not the sparse
      one. First scope the port (diffuse prior, one scalar observation per step); attempt
      it only if the scope fits the remaining box, otherwise record why not → N3 — verify
      by lnL equal to the sparse filter's to ≤ 1e-6 nats at 5 points and the measured speed
      ratio, or by the written scope with its estimated effort.
- [ ] S.5 Evaluate K5 → N3 — verify by a results note with the best combined factor and a
      one-line recommendation on reopening the ladder.

Stat-track phases run from a pinned worktree, so Phase S's library edits cannot reach them
until merged.

### Phase 5 — The statistic against data span

To be specified when reached (F4): the draw-averaged S̄ (amended 2026-12-14) on the data truncated to increasing spans. Open
points are in the §6 draft flag.

### Phase 6 — Write-up

To be specified when reached. The introduction and abstract come last.

## 12. Amendment log

### 2026-12-15 (j) — F1's z replaced; stale claim text flagged after K3
**Trigger:** the PR #142 review noted that F1's "z = 3.8" is the distance of S̄ from the CURN mean in units of the CURN sd. The CURN tail is heavier than Gaussian, so it overstates the significance: the one-sided Gaussian-equivalent of p = 3.0 × 10⁻³ is z ≈ 2.7 (2.4–3.5 across the 95 % interval). §1 and §6 still claimed a calibrated sky-scramble null at p ≤ 5 × 10⁻³.
**Decision (Tom):** F1 quotes p with its interval and the Gaussian-equivalent z ≈ 2.7, not 3.8. The scramble secondary is quoted by its p alone. §1 and §6 carry a "⚠️ DRAFT — revise after K3" marker; they are rewritten when the paper is drafted. F1's Shows column now names the simulation null. Wording fixes: (f) points to (g) for the outcome; (g) states that J0509+0856 γp passes on its floor, as the 3.2 tick says; (i)'s variance budget is labelled as from the first 200 simulations.
**Rejected:** quoting both z values in the caption; keeping z = 3.8.
**Sections touched:** header, §1, §6 (Contribution, F1), §12 (f), (g), (i).

### 2026-12-15 (i) — K4 resolved under the simulation null; F1 and F3 re-captioned
**Trigger:** 1000 CURN simulations (jobs 23319410, 23437517). 2 of 1000 reach the observed S̄ = 22.07 (23.97, 24.76), so p_sim = 3/1001 = 3.0e-3 (z 3.77); 95 % Clopper–Pearson interval 2.4e-4–7.2e-3. K3 is confirmed on all 1000: false-alarm rate 10.3 % at nominal 5 % and 3.6 % at 1 %, KS p 2.3e-5, scramble z sd 1.275. The scramble null is too narrow because Γ_HD on NG15's clustered sky has 1.46× the mean square of an isotropic scramble, and the high-variance pairs align with it (×1.12), predicting a variance ratio of 1.63 against the observed 1.60 (both on the first 200 simulations).
**Decision (Tom):** K4 is judged on the point estimate and is not fired; the paper quotes p with its Monte Carlo interval and says the interval's upper end exceeds 5e-3. F1 now headlines the simulation null, with the scramble null as a labelled secondary. F3 becomes a calibration figure showing the scramble null's false-alarm rate on this array.
**Rejected:** extending CURN to 3000–5000 simulations (about 130–260 A100-h); declaring K4 fired on the interval's upper bound.
**Sections touched:** §6 (F1, F3), §8 (K4), §11 (3.3, 3.6, Phase 3 PR line), §12.

### 2026-12-15 (h) — K3 fired; the simulation null is adopted
**Trigger:** on the 200 CURN simulations (3.3) the scramble null's false-alarm rate is 10.0 % at nominal 5 % (20/200; gate 2–9 %) and 5.0 % at nominal 1 %; KS p 0.024. The CURN scramble z has sd 1.27, so the scramble null is about 27 % too narrow and the headline scramble p (2.0e-4, z 6.96) is overstated. Under K3's fallback, the null built from the CURN simulations, 1 of 200 exceeds the observed S̄ = 22.07: p = 2/201 = 0.00995 (z 3.84). N = 200 cannot resolve K4's p ≤ 5e-3. The HD power check (3.4) passes (median p 8.0e-4).
**Decision (Tom):** the simulation null is adopted as the headline null, which makes the significance model-dependent; the paper says so. CURN simulations are extended from 200 to 1000 (about 52 A100-h, taking Phase 3 to about 80 A100-h against its 50) so K4 can be resolved. A CPU diagnostic of why the scramble null under-disperses on CURN runs in parallel, for the paper's explanation. The scramble result is kept as a secondary, labelled miscalibrated by K3.
**Rejected:** reporting p ≈ 0.01 at N = 200; a calibrated or studentised scramble (changes the statistic).
**Sections touched:** §5 (Phase 3 compute), §8 (K3), §12.

### 2026-12-15 (g) — Check (i) closed as a float64-edge limitation
**Trigger:** with the floor re-measured at C = I, (i) still fails on J1802−2124 γp at draw (0,0) (|mean| 1.17× floor, t 302) and J0610−2100 γp at (3,99) (1.03×, t −72); γp·T ≈ 2e-3 in both. The route diagnostic (job 23349878) found batched and unbatched gradients agree to 0.3 %, so batching is not the cause. The b₀ probe (job 23394492) found the J1802 mean unchanged within ~1 % whether b₀ is eigen-split, recompressed, or has A₀ directions below 1e-10 removed (3.62–3.65e-6), so the simulator's b₀ is not the cause. Changing only the checkpoint segment, 128/8 to 64/4, which is mathematically identical, moves the J1802 mean 4× (3.6e-6 → 0.95e-6) and the J0610 mean 1.7× (−0.66e-6 → −1.11e-6). The failures are therefore float64 error in the filter's gradient where γp barely affects the likelihood. A small genuine mismatch beneath that error cannot be excluded.
**Decision (Tom):** (i) is recorded as failing on these flat-γp coordinates (J0509+0856 γp, at a ~1e-17 score scale, passes on its floor) as a known float64-edge limitation. F3 and the null calibration are gated on (ii) and (iv), which pass (innovation variance 1.0008/1.0030/1.0014; ε-score |t| ≤ 1.85). 3.2 is ticked with this caveat.
**Rejected:** scaling the floor by the segment spread (relaxes a tolerance without settling the cause); further investigation of filter gradient precision before using the simulations.
**Sections touched:** §11 (3.2), §12.

### 2026-12-14 (f) — Check (i) floor mismeasured; Phase 3 split

**Trigger:** the PR #142 review found that `arithmetic_floor` evaluated its unbatched gradients at Γ_HD and the batched ones at C = I, so the floor measured the HD–CURN model gap, not rounding. The (i) pass is withdrawn and 3.2 is unticked. The 400-simulation array (job 23319410) had already been submitted from 00eb54e; its scoring (Ḡ, S̄, significance) does not depend on the floor, and check (iv) still passes (|t| ≤ 1.85).
**Decision (Tom):** let the array run; merge 3.1 and 3.5 now; decide (i) when the C = I rerun (job 23320015) reports; 3.2–3.4 follow in PR #142.
**Rejected:** cancelling the array before investigating the J1802 γp bias; any waiver for flat-γp coordinates beyond the re-measured C = I floor.
**Sections touched:** §11 (Phase 3 PR line, 3.1, 3.2, 3.5), §12
**Outcome:** check (i) was settled in (g).

### 2026-12-14 (e) — Check (i) floor and ε-score check; Phase 4 closed

**Trigger:** task 3.2's check (i) failed: max |t| 301.9, 4.29 and 72.4 at the three draws,
most in γp or σp of pulsars with γp·T ≪ 1, where lnL is nearly flat. There the score's sd
across simulations (≈ 1e-7 nat/dex) is below the 64-vs-128 checkpoint-segment gap in some
coordinates; the batched-vs-unbatched figure first quoted (≈ 6e-5) compared Γ_HD with C = I
and is withdrawn (PR #142 review) (`results/stat/null/check_i_2026-12-14.md`). Checks (ii) and (iii) pass, and the ε-score
that F3 uses has zero mean (|t| ≤ 1.85 for Γ_HD and a scramble).
**Change (user decision, 2026-12-14):** a coordinate in (i) also passes within its
measured arithmetic floor, and a new check (iv) gates the ε-score at |t| ≤ 4.7. The
simulator is unchanged. Separately, Phase 4 closed with PR #141 (1023f77): T1's amplitude
convention is the parent's N2 one-sided PSD at 1/(5 yr); the Argus draw range overlaps the
published interval; F6's placeholders are filled (3.5 nat, J1705−1903).
**Sections touched:** §6 (T1, F6), §11 (3.2), §12

### 2026-12-14 (d) — Phase 3 simulator design and check (i)'s threshold

**Trigger:** task 3.2's design step (`results/stat/null/remainder_design_2026-12-14.md`).
c₀ adds only a constant to lnL; b₀ matters (60 of 67 pulsars have a top A₀ eigenvalue
> 0.1). Recompressing a simulated per-cell signal leaves b₀ unchanged to 2.6e-15 relative,
and 1000 recompressed white-noise simulations per pulsar match the closed forms. Check (i)
as written is 408 t-tests at n = 50, which a correct simulator fails ≈ 82 % of the time.
**Change (user decisions, 2026-12-14):** the simulator draws the compressed layout
directly from the model: states from the library's P₀, F and `get_Q_block` (Γ = I for CURN,
Γ_HD for HD), scalars y = h·x + err·ξ with timing coefficients at zero, b₀ ~ N(0, A₀) and
c₀ ~ χ² from A₀'s eigendecomposition and n_rem. It does not re-test the compression
approximation A1; a raw-TOA recompression run on ≈ 10 simulations is offered as a later
robustness check, not scheduled. Check (i) uses |t| ≤ 4.7 (family-wise 1 %).
**Sections touched:** §9, §11 (3.2), §12

### 2026-12-14 (c) — Stale claim text flagged after K2; Phase 2 record corrected

**Trigger:** PR #140's review. F2's caption still promises a z-span ≤ 1 across the plausible
optima, which the near-best end points contradict (2.50; 1.39 without single3). §1 and §6
still describe a single fixed noise point. The review also found that two more starts pass
the convergence test at the run's end state, and that task 2.2's guard was ticked against
`optima.json`'s own flag.
**Change:** F2, §1 and §6 carry a "⚠️ DRAFT — revise after K2" marker; no number or claim
was changed, and the rewording comes back to the user before Phase 3 writes F1/F2 (user
decision, 2026-12-14). The 2026-12-14 entry now says the run stopped on budget, not the
iteration limit, and notes 6 of 32 at the end state beside the recorded 4 of 32 (user
decision). Task 2.2 is closed without a tick.
**Sections touched:** header, §1, §6 (contribution, F2), §11 (2.2), §12

### 2026-12-14 (b) — Phases 3–4 re-anchored on the draw average

**Trigger:** the switch to the draw-averaged statistic (entry below) left Phases 3–4
naming a single fitted point θ̂ that no longer exists.
**Change (user decisions, 2026-12-14):**
- V3/V4 simulations: each data set is drawn at a seeded random v3 probe draw (CURN for V3;
  HD at that draw's amplitude for V4), and scored with Ḡ over the same 400 real-data draws,
  as the headline is. About 3.7 min per simulation on one A100, ≈ 25 A100-h for 400.
- No refits per simulation; the 20-refit check is dropped, and the paper says the noise is
  not refitted (B2).
- Amplitude (T1): the pivot amplitude's 5/50/95 % over the 400 draws, labelled as
  unconverged draws, not a posterior. No profile likelihood; 4.1 is done and 4.2 rewritten.
  T1's caption claim now reads "draw range overlaps the published interval".
- Phase 2 merges through a PR first; Phases 3 and 4 then run in parallel.
Phase 4's budget falls from 40 to 5 A100-h; the total falls by 35.
**Sections touched:** §3 (statistic, null, B1, B2, V3, V4), §5, §6 (F1, F3, F4, T1), §8 (K3,
K4), §9, §10, §11 (Phase 3, Phase 4, Phase 5), §12

### 2026-12-14 — K2 fired; the headline becomes the draw-averaged statistic

**Trigger:** the 2026-12-13 exit rule fired on the capped rerun (`results/stat/fit/ng15w/`,
`readout.json` and `NOTE.md`). Under K2's own first condition, 4 of 32 starts converged
at the last convergence check (iteration 50; box1, box2, box4 and box9), all 400–670 nat
below the best end point. The run stopped on its budget at iteration 61; applied to that end
state, the same test also passes single4 (the best) and box6, giving 6 of 32 — still below 8
(PR #140 review; the user kept 4 of 32 as the record, 2026-12-14). The five end points within
3 nat of the best were still active when the run stopped (`max_iter` is the label for active
starts) and have z 5.06, 5.43, 3.25 (single3, common process off), 4.36 and 5.75. That is a
span of 2.50, or 1.39 without single3. Their S values (10.7, 14.4, 0.0, 4.8, 14.9) all fall below the 5–95 % band
of the per-draw S (15.7–28.4), which is the §10 risk "a maximum-likelihood noise point
overfits". About 3.8 of the 25 A100-h were used.
**Change:** the user switched the headline to the draw-averaged statistic (D2's
alternative, option (a)) on 2026-12-14. No new compute is needed. S is linear in G, so the
average of S over the 400 v3 probe draws equals S at their pooled-mean G, which is Phase 1's
pooled readout (`results/stat/opening/readout.json`): S = 22.07, null mean −0.04 and sd
3.18 over 5000 scrambles, z = 6.96, p at the floor of 2 × 10⁻⁴; chain z-span 0.30. The
paper says that this is an average over unconverged draws and not a posterior average. The
near-best optimiser end points stay in F2 as a spread, unconverged and labelled as such;
they are not dropped.
**Not resolved, now moot:** whether GTOL = 1e-2 nat/dex is reachable at the 1e-5 to 5e-4 nat
lnL noise floor, and whether a Newton-decrement test should replace it. `G.json` still
reads `pass: false`: the lnL recompute differs by 1.5e-3 nat against a 1e-6 tolerance, which
was not relaxed. The unattended choices of 2026-12-13 (the warm start, keeping all 32
starts, exit clauses 2–3, common process off defined as pivot < −9, stopping early, and
clause 2's reference becoming the best live start) were not confirmed by the user. They do
not change the verdict, which clause 1 alone gives at the point the run stopped (≈ 3.8 of the
25 A100-h).
**Open, for the user before Phase 3:** what replaces θ̂ downstream. V3, tasks 3.2 and 3.4,
K3's fallback, K4, F1, F4, T1, B2 and task 4.2 all name a single fitted point (§9).
**Sections touched:** §4 (D2), §8 (K2), §9, §11 (2.1–2.5), §12

### 2026-12-13 — Phase 2 optimiser replaced; capped rerun with a committed exit rule

**Trigger:** the 32-start NG15 run (`results/stat/fit/ng15/`, 1225 iterations, ≈ 77 A100-h)
fired K2 provisionally: the common-process-off optimum (start single3, z = 3.26) sits within
1.2 nat of the best, against z 5.05–5.75 elsewhere. V1 at single3 and single4 confirms both
z values are the true derivative (`results/stat/fit/ng15_diag_it1225/v1_points.json`), but
single3 was still rising and none of the near-best starts had converged. The it-1225
diagnostic showed the logit-map L-BFGS trapping starts at bounds (dx/du → 0) and its
convergence test passing lnL drops and edge-crawling starts.
**Change:** the optimiser is a projected L-BFGS in x with a backtracking Armijo search along
the clipped path (`optimise.py`, solver `projected-lbfgs-1`). Convergence needs a rise over
25 iterations in [0, 1e-3) nat and projected |∂lnL/∂x| < 1e-2. The gradient is projected
only for parameters *on* a bound (was within 1 %), so "≥ 8 of 32 converge" is a stricter
count than before. A start whose line search fails 3 times running counts as converged only
if its projected gradient is below 1e-2; converged starts are re-tested at every check.
Task 2.1's check passes again under the new optimiser (`results/stat/fit/subset3_pqn/`:
same optima, worst same-basin span 0.095 nat, ≈ 3× less wall time). Task 2.2 reruns as
`results/stat/fit/ng15w/`, warm-started from the it-1225 points (Argus's own, so D3 holds),
all 32 starts kept. The rerun and its 25 A100-h cap are the user's decision (2026-12-13);
the warm start, keeping all 32 starts, the exit rule's second and third clauses and the
budget figure were decided unattended (night-manager), pending the user's confirmation.
Phase 2's budget rises from 45 to ≈ 103 A100-h (≈ 78 spent before the rerun). **Exit rule,
fixed before the rerun:** a start is *common-process-off* when its log10 pivot PSD is below
−9 (at it 1225 only single3, at −12.29; every other start lies in −6.7 to −4.4). At the
cap, K2 is taken as fired, and Phase 2 returns to the user to pivot to the draw-averaged
statistic (D2's alternative, option (a)), if fewer than 8 starts have converged, or any
common-process-off start is unconverged but within 3 nat of the best, or one converges
within 3 nat and the z-span across plausible optima exceeds 1. Otherwise θ̂ stands.
**Sections touched:** §5, §8 (K2 evaluation), §11 (2.1, 2.2), §12

### 2026-12-01 — The noise optimum is multimodal

**Trigger:** task 2.1's check failed. On B1855+09, J0030+0451 and J0613−0200, 8 of 8
starts converged onto five distinct optima spanning 1.92 nat
(`workflows/ng15_nb/results/stat/fit/subset3/optima.json`). The basins differ in which
component owns each pulsar's red signal: the common-process corner at log10 γa ≈ −10.9 or
≈ −7.7, and each pulsar's σp on (≈ −15) or at the −22 floor. Starts in the same basin agree
to < 1e-3 nat, and a rerun with line-search cap 4 reproduced the same lnL values, so the
basins are real, not optimiser noise (spec B4, §10). Only 1 of 8 starts found the best.
The fit costs ≈ 5 likelihood evaluations per step, not the 1 that §5 assumed.
**Change:** 2.1 now checks same-basin agreement (≤ 0.1 nat). 2.2 adds a global-search
guard: the best lnL must reach the highest stored lnL of the 400 probe draws. 8 of the 32
starts come from those draws, which D3 now allows (they are Argus's own). θ̂ is described as
the best basin found, not a certified global maximum. Phase 2's budget rises from 30 to
45 A100-h. K2 is unchanged: it already tests S across every optimum within 3 nat of the
best, which is the right test on a multimodal surface. Phase S is not affected.
**Sections touched:** §4 (D2, D3), §5, §11 (2.1, 2.2), §12

### 2026-11-26 — K1/K2 stability gate in z units; compute total confirmed

**Trigger:** starting Phases 2 and S. Phase 1 put every chain's p at the 5000-scramble floor
(z = 6.96), where a factor-of-10 p-span is counting noise, so K2 would test nothing.
**Change:** K1 and K2 now fire when the statistic spans more than 1 in
z = (S − null mean)/null sd across chains (K1) or plausible optima (K2); the p-span is
reported but does not gate. F2's caption names the z bound. The user confirmed the §5 compute
total of ≈ 230 A100-h. K1's Phase 1 verdict is unchanged under the new rule (chain z-span 0.30, `results/stat/opening/K1_2026-11-20.md`).
**Sections touched:** §6 (F2), §8 (K1, K2), §12

### 2026-11-20 — Phase 0's Touches and task 0.3's path made consistent

**Trigger:** starting Phase 0. Task 0.3 writes `results/stat/inputs.json`, which Phase 0's
**Touches** did not list, and the path was relative where Phase 1's **Touches** spells out
`workflows/ng15_nb/results/stat/`. Phase 0 also commits this spec file itself and annotates
the parent's §8 (K4) alongside its §11 and §12.
**Change:** Phase 0's **Touches** now lists `spec/spec.md` (§8, §11, §12),
`spec/detection-statistic.md` and `workflows/ng15_nb/results/stat/inputs.json`; task 0.3's
path is written in full. No change of scope.
**Sections touched:** §11
