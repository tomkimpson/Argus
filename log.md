# Research log

## 2026-12-13 — Phase 2 option (b): projected L-BFGS rerun; the exit rule fires

**Goal.** Detection-statistic spec Phase 2 (`spec/detection-statistic.md`): fix the best-fit optimiser and rerun the 67-pulsar NG15 fit under a 25 A100-h cap, to see whether the multimodal noise optimum (and K2) survives a better optimiser. Run unattended (night-manager), on branch `phase-2-best-fit-noise`. Note: this log had no entries between 2026-11-19 and now; Phases 0–1 of the detection-statistic spec (PRs #138, #139) happened in between and are recorded in the spec and git.

**What was tried.**
- Before running, wrote a §12 amendment fixing the exit rule: at the cap, K2 counts as fired if < 8/32 starts converge, or a common-process-off start (log10 pivot < −9) is unconverged within 3 nat of the best, or the near-top z-span exceeds 1. Phase 2 budget amended to ≈ 103 A100-h.
- Replaced the optimiser with projected L-BFGS + Armijo backtracking (`projected-lbfgs-1`). subset3 check (`results/stat/fit/subset3_pqn/`) passes: same optima, worst same-basin span 0.095 nat, ~3× faster.
- ng15w: warm-started all 32 starts from the old run's iteration 1225 (Argus's own points; D3 respected). 15-iteration pilot (0.79 A100-h), then a line scan + exact Hessian at the top starts (`stat/fit/line_scan.py`), then a bounded 2.5 h resume to iteration 61 to let single6 settle. The 24 h run was never submitted. Total ≈ 3.8 A100-h.

**What was learned.**
- Warm start is lossless (every lnL equals its iteration-1225 value).
- Final near-top set (ΔlnL, z): single4 0/5.06, probe_c1d27 0.61/5.43, single3 (pivot −12.29, common process off) 1.13/3.25, single6 1.82/4.36, probe_c2d98 2.14/5.75. z-span 2.50, and 1.40 without single3 — the spread is not only the GW-off basin.
- Only 4/32 converged, all 400–670 nat below the best. The reason: at 67 pulsars lnL has a noise floor of 1e-5–5e-4 nat and depends on batch shape (up to 1.5e-3 nat), so line searches stall and GTOL = 1e-2 nat/dex is unreachable. The gradient itself is correct (line-scan slope ratio 1.000 at t = 1e-5).
- single4 is at its optimum (Newton gain 0.006 nat). single3's local model offers 0.1 nat and its negative-curvature directions involve only per-pulsar σp/γp, not pivot or γa — local evidence only, not a proof that no path to the GW-on region exists.
- `fit_G.py` fails its own 1e-6 lnL-reproduction check (1.5e-3 nat diff) for the same noise reason; tolerance deliberately left unchanged, so `G.json` records `pass: false`.

**Decisions / dead ends.**
- Exit rule fires on clauses 1 and 2, evaluated early (~4 h of 25). More iterations looked unlikely to change it given the noise floor. Clause 2's reference was changed after the first readout from "best converged" to "best live" start (no start had converged); clause 1 fires regardless.
- Unattended choices awaiting the user: warm start + keep all 32, exit clauses 2–3, pivot < −9 as the GW-off definition, stopping early, the clause-2 reference.

**Open threads.**
- K2 → pivot to option (a), S averaged over the 400 v3 probe draws (recommended), is the user's call.
- Whether to replace GTOL with a Newton-decrement convergence test (would change what "≥ 8/32 converged" means).
- What to do about fit_G's 1e-6 tolerance given the lnL noise floor.

## 2026-11-19 — Lever A read out: the v3 probe fails, narrowly on two criteria and clearly on three

**Goal.** Read the two lever-A results submitted on 2026-11-13: the Discovery OU-14 v3 reference ladder and the Argus v3 probe (γa ≤ −7.0, 150 warmup + 100 samples, 4 × A100).

**What was tried.**
- Ladder job 20740623 (indices 21–25) finished in about 4 h 55 min per rung, the same as v2. It was read out with the frozen estimators in CPU job 20775741: `lnb_path_sampling.py --from-runs` and `reference/lnb_curn_vs_noise.py`. Both JSONs are in `workflows/ng15_nb/results/` (commit c9b97fd).
- Probe job 20741467 waited about 24 h on PartitionDown, then on Priority. It started on 2026-11-14 at 02:50 on gina11 and COMPLETED on 2026-11-18 at 19:19, after 4 d 16.5 h. Warmup ran at 1,280–1,660 s/it and sampling at 1,480–1,690 s/it. Tree depth did not grow relative to probe 2.
- `array/probe3_criteria.py` was run twice: once on the first checkpoint (50 draws per chain, preview only, not kept) and once on the final `results.nc` (100 draws per chain). The final run wrote `workflows/ng15_nb/results/array/probe3_v3_criteria.json`.

**What was learned.**
- **The reference barely moves.** On v3, lnB(HD/CURN) = 5.18 ± 0.05; on v2 it was 5.25 ± 0.05. The CURN/noise 95 % lower bound is 4.89 (v2: 4.68). The ε=0 γa quantiles (5/50/95 %) are −10.71/−8.20/−7.41 (v2: −10.74/−8.11/−7.43). Discovery's γa posterior already sat below −7, so lever A's ceiling is a negligible prior cut for the reference.
- **The final verdict is FAIL on all of A1–A5.**
  - A1: the γa chain spread is 0.306 dex against a 0.3 limit. Chain medians are −8.42, −8.33, −8.50 and −8.20; the pooled median is −8.36. No chain sits at the ceiling.
  - A2: J1713+0747 is on in 94/67/81/67 % of draws, below the 70 % limit in two chains by 3 points each. J0645+5158 is on in 61/47/45/54 %, failing in every chain.
  - A3: split r̂ is 1.032 for γa and 1.089 for the pivot, against a limit of 1.05.
  - A4: the worst γp r̂ is 1.148 (J1903+0327), worse than probe 2's 1.097. The worst σp r̂ is 1.180 (J1713+0747), better than probe 2's 1.246, and 5 σp sites are over 1.1 (probe 2: 7). B1855+09's σp r̂ is 1.82; it is reported but not gated.
  - A5: the minimum step size is 0.0156 (chain 0), below the 0.019 floor. Step size is fixed once warmup ends, so A5 could not recover with more draws.
- **The 50-draw preview was misleading.** It showed a 0.86 dex γa spread and J1713 on in only 44 % of chain 1's draws. The extra 50 draws closed most of that, so a first-checkpoint read overstates the failure.
- **What lever A achieved.** It removed the ceiling pile-up and mostly holds J1713's on state. It did not make the joint posterior mix: the pivot is not converged across chains, and J0645 still trades its red noise away.

**Decisions / dead ends.**
- The thresholds were not relaxed after the fact. The three narrow misses (A1, J1713 in A2, A4 γp) don't change the verdict, because the pivot r̂, J0645 and A5 fail clearly.
- The approved plan says a FAIL triggers lever B: a per-pulsar, optional flat-PSD term in the compressed likelihood, with v4 coming back for approval. The user chose to discuss next steps in a new session instead of starting lever B scoping now. Nothing has been started.

**Open threads.**
- Next step after a lever-A FAIL: lever B as planned, or something else. This is the user's call, for a new session.
- J0645+5158 fails A2 under v2 and v3 alike. Is 70 % the right test for it?
- B1855+09's σp split (r̂ 1.82) is still untargeted by any lever.
- The γa = −7.0 ceiling and the reference agree, so v3 is a safe base for any v4.
- The MDC2 noise-JSON broken symlink is still unfixed; that is the user's call.

## 2026-11-13 (later) — Levers approved; step 1 read (the excess has more than one shape); v3 probe submitted

**Goal.** Carry out the approved §12 2026-11-13 change, steps 1–4.

**What was done.**
- Spec: change marked approved; sub-tasks 5.2a–e; gates written into §12 before any run.
- Step 1 code: `run_discovery.py --free-white`. First built as a per-TOA EQUAD in the noise matrix: ≈ 1,400× slower per value+grad (J1713+0747, 28.6 s vs 0.021 s on CPU; timing job 20728968 hit 2 h). Rebuilt as a flat one-sided PSD 10^log10_wpsd added to the OU prior on the same 200 modes (same cost as baseline; covers ≤ 200/T only). First box [−16, −6] railed (J1730 0.84, J1012 0.68 at the ceiling; job 20734354, results moved aside); rerun on [−16, −2] with a ceiling-rail gate (job 20737971).
- `probe3_criteria.py`: A1–A5; reproduces the lever-A preview on probe 2 and FAILs it. A4 leaves B1855+09 out (probe-2 baselines without it: 1.097, 1.246, 7).
- Lever A: v3 check (6.57 s value+grad, 136 sites) and 1-GPU smoke (both segments, results saved) passed from worktree `Argus-ng15nb-p5c` @ `633e865`. Submitted the v3 Discovery OU-14 ladder (job 20740623, indices 21–25) and the 150 + 100 v3 probe (job 20741467, 4 × A100, interval 50).
- Discovery OU-14 v2 readouts now tracked in `results/`.

**Learned.**
- Step 1 FAILs its rule (5/14) because the excess is not one shape: flat with the OU switched off in J0437, J0645, J1705, J1730 (their baseline 1/T PSD, −1.6 to −4.0, was the f⁻² OU extrapolating the >30/T excess; drops 5–9 dex); flat plus a steep red OU in J1713+0747 (wpsd −8.15, γp −4.90 → −8.29); partial in J1600, J1012, J2145; not flat (OU f⁻² preferred) in J0613, J1643, J1745, J1802, J1903, J1946.
- So a lever-B term must be per-pulsar and optional; it suits the owner-trade pulsars.
- The low-frequency per-pulsar power under v2 is inflated by the OU shape in ≥ 4 pulsars, which matters for the GW band.
- J0645+5158 misses A2's 70 % even in the preview's best chains; flagged for the user.

**Open.**
- v3 probe (≈ 4.7 d) → `array/probe3_criteria.py <out_dir> --out results/array/probe3_v3_criteria.json`; v3 ladder → path-sampling readout as for v2.
- User: J0645 in A2; whether to start lever B scoping now.

## 2026-11-13 — Probe 2 re-read: γa's ceiling is an owner trade with J1713+0747, not two modes

**Goal.** Review Phase 5's state and decide what to do about probe 2's "split γa".

**What was tried.**
- Read the probe-2 segment-1 checkpoint directly with h5py (arviz on the login node times out) and wrote `workflows/ng15_nb/array/probe_gamma_a_diagnosis.py` → `results/array/probe2_v2_gamma_a_diagnosis.{json,md}`: trace shape, lnL against γa, per-chain coupling of γa to each pulsar's white-like red-noise state (σp > −16 and γp > −6), split r̂, and what the probe actually ran (ini + checkpoint mass matrix + SLURM log rates).
- Cancelled job 19908499 (user's call) 18 h before its 7-day limit; segment 2 was at 45/100 draws and would have been lost anyway.
- First pass pooled the conditionals over chains and named J1713, J0645 and J0509 as "drivers"; the advisor pass caught that pooling mixes chain identity with the effect. Redone per chain: J0509 drops out, J0645 is weak, J1713 is the one with a draw-level coupling.

**What was learned.**
- γa is a ceiling spike (57 % of draws within 0.5 dex of −6; per chain 0.80, 0.39, 0.27, 0.82) with a tail to the −11 floor; every chain visits both regions. The handoff's "two non-crossing modes" were medians of a one-sided heavy tail over 100 autocorrelated draws.
- lnL is flat in γa (bins agree to ≈ 2.5 nats, sd 6.5). The ceiling does not fit better; handoff next-step 1 is answered.
- In chains 1 and 2, γa tracks J1713+0747's own red-noise state draw by draw: J1713 on and flat (γp ≈ −5, σp ≈ −13.7) → γa ≈ −7.9, 6–7 % at ceiling; off → −6.1 to −6.5, 52–92 %; corr −0.70, −0.43. Chains 0 and 3 sit in the off state 84–94 % of the time and never test it; that occupancy is the mixing failure. J0645 weaker (chain 1, −0.41). B1855+09 is a separate 1-vs-3 split between two on states (σp −13.07 vs −15.1; r̂ 1.77).
- Units: integrated OU, residual PSD f⁻² below ω = γ, f⁻⁴ above; γ in s⁻¹. γa = −6 → corner at 73 d, i.e. f⁻² across the band, the shallowest allowed. So the excess has two owners (the pulsar's OU at γp ≈ −5, or the common process at its shallowest) and the data don't pick. When J1713 owns it, γa leaves the ceiling.
- Both probes already had max_tree_depth 8 and the dense (pivot, γa) block (v1 and v2 inis). Probe 1's 127 steps was a depth-7 tree under the cap; probe 2 saturated depth 8 (≈ 1,700 s/draw sampling-phase ≈ 255 steps at 6.6 s/step). Only target_accept 0.95 of K4 is untried.
- Cost like for like: segment 1 1,490–1,560 s/it (warmup-heavy), segment 2 ≈ 1,700 s/draw → 1000+1000 ≈ 37 d ≈ 3,500 A100-h (3.5 × budget); ESS 10/400 draws is 40 × short.
- Discovery OU-14 v2 reference γa at ε = 0: 5–95 % −10.74 to −7.43, max −6.45; mass above −7.0 is 0.1 % (above −7.5, 9.5 %).
- γa's density is spike + a J1713-on bump at ≈ −7.75 (chains 1, 2) + a dip in [−7, −6.5) + tail, not just spike + tail.
- Lever A previewed on the draws in hand (uniform γa prior ⇒ a lower ceiling restricts v2's posterior). At −7.0 (the dip): 153/400 kept (10, 59, 72, 12 per chain), γa medians ≈ −7.9 in chains 0–2; J1713 on 0/97/71/8 %; within chains holding both states the on-draws fit better by +9 to +11 nats, so J1713-off is not an equal-lnL owner below the ceiling, yet chains 0, 3 sit in it. −7.5 would cut through the bump. So lever A = ceiling −7.0, pass criteria benchmarked on the preview (cross-chain γa agreement, on-fraction ≥ 70 %, r̂), not "off the ceiling". B1855+09's split is between two on states and uncoupled from γa: no lever targets it.
- Checkpoint `num_steps` at the final iteration: 255, 127, 255, 255 (depth 8 saturated in 3 chains); mean acceptance 0.955/0.88/0.948/0.953 vs 0.9.
- EFAC = 1, EQUAD = 0 throughout: white noise really was fixed in this run.

**Decisions / dead ends.**
- Proposed §12 entry 2026-11-13 (awaiting approval): (1) Discovery single-pulsar check with a free white-like term (hours; necessary for lever B's shape, cannot test owner indifference); (2) lever A = v3 with γa ceiling −7.0, Discovery reference rerun on v3, 150+100 probe (≈ 400 A100-h); (3) lever B = sampled white-like term in the compressed likelihood only if A fails; (4) re-budget and evaluate K4 on the passing probe. γa floor left at −11 (prior-volume implications for evidence).
- Spec body lines in §5/§8/5.2 that defer K4 are tagged *proposed*; deferring a kill criterion is the user's call.
- Ruled out as first moves: target_accept 0.95 alone, γa reparam alone, a 66-psr probe without J1713.

**Open threads.**
- User approval of the proposed amendment; then step 1.
- Regenerate `probe2_v2_gamma_a_diagnosis.json` after the commit so `diagnosis_sha` names a HEAD that contains the script.
- Copy the Discovery v2 reference readouts into tracked `results/`; MDC2 noise-JSON symlink still unaddressed.

## 2026-10-25 to 2026-11-12 — Phase 5 probes: the −6 ceiling, the v2 box, and a split γa

**Goal.** Spec Phase 5 (branch `phase-5-array-pilot`): show that the 67-pulsar joint posterior samples under the production config, starting with task 5.2's 200+200 probe.

**What was tried.**
- Built the harness seam: `workflows/ng15_nb/array/sparse_filter.py` (`SparseArrayFilter`, the compressed array likelihood behind `get_likelihood(θ)`), `array/run_array.py`, `array/slurm/pilot.sh` (MODE check/smoke/probe/pilot, now VERSION v1/v2) and `array/pilot_readout.py`. Froze config v1 (`configs/frozen/ng15_nb_v1.ini`, γp [−12, −6]).
- The first launch failed on the resume fingerprint: the adapter lacked `hellings_downs_matrix`, `jax_data` and `timing_prior`. Smoke runs then needed ≥ 4 draws per segment for numpyro's split r̂.
- Probe 1 (job 19281055, v1, 5 d 6 h): 0 divergences and step sizes 0.042–0.051, but γa sat at its −6 ceiling (median −6.10) and 9 pulsars' γp sat at −6. r̂ 1.265 on J1738+0333 σp, a red-noise on/off split between chains. 843 s per draw at a full depth-7 tree (127 steps).
- Diagnosis with Discovery single-pulsar fits (`results/single_psr/discovery_m100`, `discovery_gp-4_m200`, `discovery_gp-4_sp-10_m200`): at 100 modes Discovery reproduces Argus's ceiling pile-up, which 30 modes hid.
- Amended the spec (§12, 2026-11-03), froze v2 (γp [−12, −4], σp [−22, −10], γa kept at −6 as the test), and reran the Discovery OU reference on the v2 box at 100 per-pulsar / 14 common modes (`reference/configs/ou_v2.ini`, ladder.sh indices 16–20).
- Probe 2 (job 19908499, v2): read from its segment-1 checkpoint at 100 draws per chain (`results/array/probe2_v2_partial_eps000.json`).

**What was learned.**
- The γp pile-up is a real white-like per-pulsar excess above 30/T, not a compression bug. Discovery uses NANOGrav's native white noise independently of Argus's ingest and agrees.
- With γp raised, the posteriors run onto any ceiling, so no finite box closes them. σp closes inside −10.
- Correction to a claim made mid-session: the 1/T PSD is invariant only between the two raised σp ceilings. Against the −6 box it moves > 0.3 dex in 5 of 13 pulsars (J1745 −0.77, J0437 −0.41, J1705 −0.37, J1802 −0.36, J1730 +0.49), though the mode count also changed.
- Discovery reference on v2: lnB(HD/CURN) = 5.25 ± 0.05, reliable (Phase 1: 5.49 ± 0.06). lnB(CURN/noise) is still only a bound (≥ 4.68). ~5 A100-h per rung.
- Probe 2: γa splits across chains (medians −6.14, −7.36, −7.66, −6.16; r̂ 1.24). The pivot PSD is stable at −5.96 (Discovery −5.86). γp/σp r̂ 1.33, step sizes halved to 0.019–0.033, 0 divergences, ~1,490 s per iteration.

**Decisions / dead ends.**
- Kept the γa box at −6 for probe 2 deliberately, so the probe would test whether the per-pulsar box alone frees the common process. It only half does: the γa posterior is now two-moded and the chains do not cross.
- Probe 2 will hit the 7-day limit before segment 2 ends. It is not resumed (the user's call, 2026-11-12): 100 draws already answer the probe's questions.
- A full 1000+1000 pilot as configured would not reach r̂ ≤ 1.01.

**Open threads.**
- The γa mode problem. Options: the K4 levers (dense GW block, target 0.95, depth 8), a γa reparameterisation, or a sampled white-noise term (option B; needs compression work). The proposed first step is cheap: compare lnL and per-pulsar γp between the two chain groups, to see whether the −6 mode fits better or is just hard to leave.
- Cost: a 1000+1000 rung is ~26 d and ~2,500 A100-h, about 2.5× §5's whole budget, before any ladder (corrected 2026-11-20: ~20 d priced warmup at the sampling rate).
- The MDC2 noise-JSON broken symlink (`project_mdc2_efac_sampled_broken_symlink`) is still unaddressed.

## 2026-10-13 to 2026-10-15 — MDC2 2b under the diffuse timing prior: clean sampling, no amplitude excess, lnB(HD/CURN) = −0.25

**Goal.** Carry the diffuse timing prior (default since PR #121) through MDC2 2b. Does 2b still sample, does the eps 0 pivot excess survive, and what is lnB(HD/CURN)?

**What was tried.**
- Branch `feat/2b-diffuse`. Five configs, `workflows/ng15_sgwb_demo/configs/mdc2_flat_diffuse_eps{000,025,050,075,100}.ini`. Each is `mdc2_flat_uprior_eps000.ini` (true-uniform red-noise prior, run under the informative timing prior) with three changes: the rung eps, `timing_prior = diffuse`, and output_id.
- Without comments, these configs match the 1b ladder `mdc2_d1_flat_diffuse_eps*` except for `data_path` and `output_id`. So 1b and 2b differ only by dataset.
- Script `slurm_scripts/mdc2_2b_diffuse.sh`, with the library pinned to worktree `Argus-diffuse` (fa65942), the same library as the 1b diffuse ladder. Between fa65942 and main the library changes only in the timing_prior default and the checkpoint fingerprint, so with diffuse set explicitly the likelihood is the same.
- eps 0 ran first (job 18496199) as a go/no-go. Its first checkpoint was checked per chain for freezing (step size, inverse mass, potential energy), not only for r̂. Rungs 1–4 followed (job 18516756), then the readout (job 18587581, `lnb_readout.sh`, `LADDER=mdc2_flat_diffuse`, 5.5 h on milan).

**What was learned.**
- **2b samples cleanly under diffuse.** All 5 rungs have 0 divergences, max r̂ ≤ 1.008, min bulk ESS ≥ 987 and min tail ESS ≥ 605. Every rung took ~6.5 h on 4×A100. No chain froze: on eps 0 the step sizes were 0.061–0.065 across chains, and the final potential energies span 9 nats.
- **The eps 0 pivot excess is gone.** `check_mdc2_truth.py` gives a one-sided pivot (1/5 yr) log10 PSD of −7.19 ± 1.35 (median ± sd; the mean is −7.60 because the posterior is skewed), 95% CI [−10.8, −5.9], against the injected −6.32: −0.64σ. Under the informative prior the same rung (`mdc2_flat_uprior_eps000`) gave −5.55 ± 0.34, +2.28σ. The median moved down 1.64 dex, so this is not just a wider posterior. The lower CI bound is set by the GW pivot prior (N(−9, 1.33), still Gaussian on the NUTS path), because the posterior sd ≈ the prior sd.
- The posterior now has an upper-limit shape on every rung. The one-sided 95th percentile is −6.06 to −6.21, 0.1–0.26 dex above the injection, which sits inside the upper tail. That mirrors Hazboun et al.'s 2b upper limit of 1.4e-15 against 1.3e-15 injected. Sidedness trap: the sampled `log10_pivot_psd` is the TWO-sided density, so its raw percentiles (−6.36 to −6.51) must be shifted up by log10 2 = 0.301 before comparing with the injection or `check_mdc2_truth`.
- **lnB(HD/CURN) = −0.252 ± 0.005 [reliable].** Integrands from eps 0 to 1: −0.300, −0.268, −0.243, −0.238, −0.211 (each ±0.01). The Romberg correction is −0.0009. The readout's suggested extra rungs (0.625, 0.875) were not run: the integrand is smooth and every diagnostic passes.
- Hazboun's 2b HD/CRN rows give ln(2.3/2.6) = −0.12 (fixed WN) and ln(1.8/2.6) = −0.37 (free WN), so −0.25 sits inside that range. Their rows are each GW+noise vs noise-only, so this is a rough cross-check.
- **GW+noise vs noise-only (after the PR #124 merge).** Savage-Dickey on a region, `workflows/ng15_sgwb_demo/scripts/lnb_gw_vs_noise.py` on the eps 0 and eps 1 rungs (CPU, ~1 min; `outputs/lnb_gw_vs_noise_mdc2_flat_diffuse.json`).
  - lnB(CURN/noise) = +0.70 ± 0.12 (B ≈ 2.0); lnB(HD/noise) = +0.57 ± 0.11 (B ≈ 1.8).
  - The plateau gate and the γa KS checks pass (p = 0.56, 0.78).
  - Hazboun Table 5 for 2b gives CRN 2.6, HD 2.3 (fixed WN) and HD 1.8 (free WN). We fix WN from truth, so the fixed-WN row is the like-for-like one: we sit ~0.25 nats lower, within ~2σ. The CRN > HD ordering matches, and everything is below their B = 3 threshold.
  - The difference HD/noise − CURN/noise = −0.13 ± 0.16 is consistent with the path-sampled −0.252.
  - Caveat: the estimator uses the Gaussian pivot prior's Φ(c), so it is tied to issue #125.

**Decisions / dead ends.**
- Switching the timing prior to diffuse removes the residual 2b excess, the same lever as the 1b GW-vs-noise deficit (2026-10-09). This is a one-variable change against `mdc2_flat_uprior_eps000`.
  - OU-vs-power-law red-noise misspecification is therefore not needed to explain the 2b excess. That revises the 2026-09-29 attribution and the "+0.77 dex" excess after the uniform-prior fix (PR #120, 2026-10-06).
  - It does NOT rule out a smaller misspecification bias. At a posterior width of 1.35 dex, a 0.3–0.5 dex shift like the self-gen leakage would be invisible. OU adequacy can still matter on real NG15.
- The earlier 2b ladder value of +0.175 ± 0.017 (empirical priors, informative timing prior) is superseded.
- With diffuse, both MDC2 datasets now behave like the published analysis:
  - 1b: +0.69, about 1σ against scrambled geometries.
  - 2b: −0.25, with a correct upper limit.

**Open threads.**
- A 2b scramble ensemble is now cheap, via the eps 0 gradient trick on the `mdc2_flat_diffuse_eps000` draws. `slurm_scripts/scramble_ensemble_eps0.sh` hard-codes the 1b data path and ensemble name. Check that the pulsar ordering matches before reusing `mdc2_d1_scrambles_ens1000.npz`. It is low priority, since 2b is a non-detection.
- Housekeeping done on 2026-10-15. Removed the worktrees `Argus-diffuse-default`, `Argus-uprior` and `Argus-fix-psym`; kept `Argus-diffuse` and `Argus-controls-diffuse`. Filed issue #125 for the remaining Gaussian-not-uniform NUTS priors (GW pivot/γa/ha, EFAC/EQUAD, CW/chi). On 2b the lower edge of the GW interval is set by that Gaussian prior. Fixing the pivot prior also means updating `lnb_gw_vs_noise.py`.
- Noted arXiv:2610.08906 (Moreschi et al., t-process GWB spectrum plus per-frequency optimal statistic) as a possible future GW-model extension (memory `reference_tprocess_moreschi2026`).

## 2026-10-12 to 2026-10-13 — 1000-scramble ensemble: the 1b HD/CURN evidence is ~1σ against random geometries

**Goal.** Decide whether the MDC2 1b diffuse-prior lnB(HD/CURN) = +0.693 is special relative to random sky geometries. One scramble had given +0.346, and N=1 cannot say.

**What was tried.**
- Reading `lnb_path_sampling.py` and `jax_kalman_filter.py` showed the eps 0 integrand is exactly linear in the ORF. C(eps) = (1−eps)I + eps·Γ, and C(0) = I for every Γ, so d lnL/d eps|₀ = Σ_ij G_ij (Γ − I)_ij with G = ∂lnL/∂C at C = I. One reverse-mode gradient per draw with respect to the full matrix (called with `orf_epsilon=None`, input = I) scores ANY number of scrambles by dot product. The 100-scramble proxy in the previous handoff became a 1000-scramble one at the same cost.
- New `workflows/ng15_sgwb_demo/scripts/scramble_ensemble_eps0.py` and `slurm_scripts/scramble_ensemble_eps0.sh`. Job 18474671, milan CPU, ~1 h. Library = `Argus-diffuse` (fa65942), the one that read out the flat_diffuse ladder. Draws = `outputs/mdc2_d1_flat_diffuse_eps000` (4000).
- Ensemble: `data/scrambles/mdc2_d1_scrambles_ens1000.npz` (seed 0, threshold 0.2, 1000/1000 accepted, mean match 0.034, max 0.18). Index 0 equals the old single scramble to 7e-16. Not committed: 5 MB, regenerable from seed 0.

**What was learned.**
- Validation passed at machine precision: on 100 draws the contraction matches the stock estimator's scalar d lnL/d eps per draw to ~1e-15, for both the true ORF and the old scramble 0. Over all draws it reproduces the stored 0.9930 and 0.4266.
- **The true ORF's eps 0 integrand (0.993 ± 0.007) sits at the 88th percentile of 1000 scrambles: one-sided p = 0.12, z = 1.2.**
- The scrambles have mean +0.03, std 0.78, 5–95% range [−1.09, +1.46], max 2.83. Per-scramble MC error is ~0.006, so the spread is geometric scatter, not noise.
- The old single scramble (0.43) is near the ensemble median: it was never anomalous.
- Conclusion: on 1b, lnB(HD/CURN) = +0.69 is a correct number but is not distinguishable from a random array geometry. That fits Hazboun's implied ~+0.6.
- Per-draw G is saved in `outputs/scramble_ensemble_eps0_mdc2_d1_flat_diffuse.npz`, so new ensembles can be rescored for free.

**Decisions / dead ends.**
- The pre-registered scramble-null bar ("clearly negative") was wrong in general. Scrambles centre on zero, and their signs scatter both ways. This corrects the 2026-09-07 claim that a scramble on signal-bearing data must come out negative.
- This is an eps 0-slope proxy p-value, not an lnB p-value: lnB is not linear in Γ.
- Full ladders for random scrambles would waste GPU. If the proxy is ever confirmed at lnB level, run ladders only for the ~95th/99th-percentile scrambles (~60 GPU-h).
- Corrected the misleading "eps000 integrand must reproduce the signal's" comments in `configs/mdc2_d1_null_rung.ini.template`, `slurm_scripts/mdc2_d1_controls_diffuse.sh` and `slurm_scripts/mdc2_d1_null_ladder.sh`. The five `mdc2_d1_null_diffuse_eps*.ini` run configs were left byte-identical, because `provenance.json` records their sha256.

**Open threads.**
- 2b under the diffuse prior: the eps 0 pivot excess, and whether it still samples. To be done on a fresh branch from main.
- Optional lnB-level confirmation of the proxy, as above.

## 2026-10-11 to 2026-10-12 — 1b controls rerun under the diffuse timing prior: no-injection passes, scramble null comes out positive

**Goal.** Re-validate the two MDC2 1b controls (sky-scramble null, no-injection control) under the diffuse timing prior, now the default (PR #121), against the diffuse signal ladder's lnB(HD/CURN) = 0.693 ± 0.003.

**What was tried.**
- New SLURM script `workflows/ng15_sgwb_demo/slurm_scripts/mdc2_d1_controls_diffuse.sh` (`KIND=null|nogwb`, 5-rung array). It builds each config from `configs/mdc2_d1_{null,nogwb}_rung.ini.template` with one inserted line, `timing_prior = diffuse`, plus output id `mdc2_d1_<KIND>_diffuse_eps<TAG>`. Diffed against the old `_psym` configs before submitting: only those two lines change.
- Library pinned to a new worktree, `/fred/oz022/tkimpson/Argus-controls-diffuse` at 66e060a. With timing_prior explicit, its likelihood is the same as fa65942 (the flat_diffuse ladder's library); only the #121 guards differ.
- Jobs 18420976 (null, through `run_scrambled.py`) and 18420981 (nogwb). Each rung took ~5.5–6 h on 4×A100. Readouts: 18438184 (`lnb_scrambled_readout.sh`) and 18439205 (`lnb_readout.sh`), ~4 h each on CPU.

**What was learned.**
- All 10 rungs sampled cleanly: r̂ ≤ 1.010, 0 divergences.
- **No-injection control: lnB = −0.071 ± 0.001, reliable.** PASSES the pre-registered |lnB| < 1 (informative era: −0.013).
- **Scramble null: lnB = +0.346 ± 0.001, reliable.** FAILS its pre-registered bar ("clearly negative, well below +0.693"); informative era was −0.766. The ±0.001 is path-sampling MC precision only; scramble-to-scramble scatter is unknown from one scramble.
- The scramble did reach both stages: the sampling log and the readout log (`outputs/logfiles/lnb_scr_readout_18438184.out`) both print the `[SCRAMBLE]` override with match 0.0025, and the integrands differ from the signal's on identical posteriors (eps 0: null 0.427 vs signal 0.993; eps 1: 0.284 vs 0.472).
- The null and signal amplitude posteriors (`log10_ha` ≈ −13.31 ± 0.32) are identical at EVERY rung, not just eps 0. Under informative the null was ~3× wider at eps 0.75. So under diffuse the ORF carries little amplitude information, and the 0.69 vs 0.35 gap comes entirely from the integrand (signal ≈ 2× null at each rung). That fits weak but real cross-correlation evidence (Hazboun's implied HD/CURN is also ~+0.6), but it is a hypothesis, not a test result.

**Decisions / dead ends.**
- **Correction to the config comments (and to what was said this session):** "null eps000 integrand must reproduce the signal's eps000" is wrong. The eps 0 *posterior* is ORF-independent (it matches), but the eps 0 *integrand* is E[d lnL/dε] with dC/dε = Γ − I, which depends on the ORF. That check proves nothing; the `[SCRAMBLE]` log lines and the differing integrands are the real evidence that the override landed.
- **Correction to 2026-10-0x memory (`project_null_scramble_result`):** "a scramble on signal-bearing data must be negative" held when the HD evidence was strong (3.04, Gaussian-"flat"/informative era). At 0.69 it is not a safe expectation from one scramble.

**Open threads.**
- The +0.693 HD/CURN is not certified until a scramble ensemble places the true ORF in the tail. Cheap route: generate N scrambles (`scripts/sky_scrambles.py`; the current npz holds 1), then evaluate the eps 0 integrand for each on the existing `mdc2_d1_flat_diffuse_eps000` draws (CPU only, valid because the eps 0 posterior is ORF-independent). See where 0.993 falls.
- Still pending from the 2026-10-10 handoff: 2b under diffuse, worktree cleanup, the Gaussian-not-uniform priors issue.

## 2026-10-08 to 2026-10-10 — 1b GW-vs-noise deficit traced to the informative timing prior; diffuse is now the default

**Goal.** Explain why Argus got lnB(GW+noise / noise-only) ≈ 0 on MDC2 1b (CURN −0.47, HD +0.14) where Hazboun et al. get +3.1 / +3.7, and fix it.

**What was tried.**
- **Red-noise prior volume** (`scripts/diag_spectral_prior_volume.py`). For each pulsar it computes lnB(GW at truth / noise) on a grid over the red-noise prior, under the OU prior and under enterprise's power law (30 Fourier modes). It uses both the real residuals (timing model G-projected out) and the Asimov expectation. Implementation details:
  - one eigendecomposition per spectral shape gives every amplitude in O(n);
  - the OU covariance uses the closed form for an integrated OU process, so there is no PSD truncation.
- **The GW model** (`scripts/diag_curn_static_lnb.py`). This integrates the GW parameters too, giving a static-Gaussian CURN lnB for each GW model × red-noise prior.
  - GW models: power law with γ = 13/3, power law with free γ, OU uniform, and OU under the Gaussian prior NUTS actually uses.
  - It runs with 33 workers, about 4 minutes; a finer grid took about 30 minutes.
- **The likelihood itself** (`scripts/diag_kalman_vs_static.py`). At 24 stored posterior draws it compares the Kalman dlogL(GW pivot) sweep with the static Gaussian sweep at identical parameters. There is a `--timing-prior` override.
- **Confirmation runs.** A 1b rerun with `timing_prior = diffuse`:
  - `configs/mdc2_d1_flat_diffuse_eps*.ini`, which change only that key from `flat_uprior`;
  - the library pinned to worktree `Argus-diffuse` at fa65942;
  - all five rungs, then the path-sampling readout.

**What was learned.**
- **The red-noise prior is not the cause.** B(power law) − B(OU) is +0.17 over the 4 paying pulsars and +0.51 over all 33; the hypothesis needed about +3. The OU prior's GW-like mass is only 1.5–2× the power law's, and the per-pulsar likelihoods are too broad for that to matter. The earlier hypothesis (2026-10-07) is refuted.
- **The GW model is not the cause.** Every GW-model × red-noise-prior pair gives static lnB(CURN / noise) of +4.5 to +5.5. Argus's exact model and priors give +4.59, the same on the finer grid, and the GW posterior peaks at the truth.
- **The Kalman likelihood was the culprit.** Under the default informative timing prior, the Kalman and static dlogL curves differ by 17–120 nats (max |difference| per draw), in both directions:
  - with red noise on, the GW is penalised much harder;
  - with red noise off, it is rewarded much more (+40 to +106 against +8 to +27).

  With `timing_prior = diffuse` the two agree to 1–3 nats at all 24 draws. The informative GLS prior (MᵀN⁻¹M)⁻¹ is built from the white noise alone, so it leaves low-frequency power visible that a fitted timing model would absorb. That sharpens the GW-versus-red-noise discrimination artificially and creates the spurious low-amplitude mode.
- **Diffuse rerun, GW versus noise.** Both endpoint rungs are unimodal at pivot −6.97 / −7.01 (truth −7.21), with r̂ ≤ 1.007 and 0 divergences. Only 1 (CURN) and 3 (HD) of 4000 draws fall below −8.9 (minimum −9.71), against 27.9% (CURN) and 17.7% (HD) below −10 under informative; the middle rung eps025 has a 0.3% tail below −10 (minimum −11.4), not a mode. `lnb_gw_vs_noise.py` refuses because the signal is too strong; its 95% lower bound is lnB ≥ +5.2 (CURN) and ≥ +4.8 (HD). *Corrected at PR #122 review (2026-10-11): the first quote, ≳ +6 / +5.7, was a hand rule of three on the raw 4000 draws; the bound now comes from the script and uses the pivot's tail ESS (1823 / 1422).*
- **Diffuse rerun, HD versus CURN.** lnB(HD/CURN) = 0.693 ± 0.003, flagged reliable, against 0.41 ± 0.03 under informative. Hazboun's implied value is about +0.6.

**Decisions / dead ends.**
- **PR #121 merged (7d1bb94).** `timing_prior` now defaults to diffuse, in both `JaxKalmanFilter` and the config fallback.
  - Only the tests that genuinely need informative are pinned to it: the golden value, the sequential backend, zero-epoch pulsars, and α→∞ convergence.
  - One /check-PR pass found three silent likelihood-mixing hazards, all fixed: the checkpoint fingerprint now includes timing_prior and prior_scale; the `lnb_path_sampling --evaluate` replay refuses a config without an explicit timing_prior; and prior_scale ≠ 1 under diffuse now raises.
  - The pull_request.yml black job fails on pre-existing workflow scripts, as it did on #120; the test job passes.
- **Not done: a certified lnB(CURN / noise) for diffuse 1b** (shifted-amplitude ladder or path sampling). It is a clear detection, and the exact number would not change any decision.
- **Corrected from 2026-10-07.** The "modes balance on Occam" picture was real, but it was an artefact of the informative prior, not a property of the model.

**Open threads.**
- **Older results are now suspect.** Every informative-prior noise-only result needs re-examining: the 2b excess, the NG15 runs, and the scramble null and no-injection control.
- **Old configs change meaning.** About 50 tracked configs don't set `timing_prior`, so they now run diffuse. Reproducing old results needs `timing_prior = informative`.
- **Static-vs-sampled gap (mostly closed).** Static lnB(CURN / noise) is +4.6 and the ESS-corrected sampled lower bound is ≥ +5.2, a ~0.6-nat gap. The Kalman diffuse filter sits 0.7–3 nats above static at matched points, which covers it.

## 2026-10-07 — 1b Occam budget: the red-noise mode pays for its better fit in amplitude, not γp width

**Goal.** Test the leading hypothesis from 2026-10-06: the per-pulsar OU red-noise prior makes the "red noise instead of GW" explanation cheap on MDC2 1b, and that is why Argus gets lnB(model/noise) ≈ 0 where Hazboun gets +3.

**What was tried.** Added `workflows/ng15_sgwb_demo/scripts/diag_occam_budget.py`. It only post-processes the existing `outputs/mdc2_d1_flat_uprior_eps{000,100}` draws and runs in about 6 s on CPU.
- **Part A: Occam budget.** For each pivot mode (low s < −10, high s > −8), it uses the exact identity ln Z_M = ⟨lnL⟩_M − KL(post‖prior|M) + ln π(M). The mode fractions and the stored per-draw logL give the total ΔKL with no approximation. That total is then split over prior blocks: each pulsar's (σp, γp), each pulsar's white noise, and the GW pair.
- **Entropy estimates.** Block entropies come two ways: a Gaussian (Laplace) estimate, and a Kozachenko–Leonenko kNN estimate whose neighbours are searched only in the *other* chains. Searching the same chain biases kNN low, because neighbouring MCMC draws sit together. Thinning by the worst autocorrelation time (×30) left about 45 draws per mode, which was useless.
- **Part B: narrower priors.** Restricting the prior to a region R gives exactly ΔlnB = ln P(R|d) − ln P(R|d, noise). P(R|d, noise) is read from the draws in the noise-only region. This was scanned over γp and σp cuts on the top pulsars, the top three, the top six and all pulsars.
- **Tests.** Two analytic toys were added to `test/test_lnb_estimators.py` (38/38 pass).

**What was learned.**
- **The modes balance on Occam.** The red-noise mode fits +5.72 ± 0.42 nats better (CURN; HD +7.65) and pays ΔKL = +5.90 ± 0.43 (HD +8.82 ± 0.47) more. The red-noise blocks cost +9.2 (HD +12.2), while the GW pair returns 1.6 (2.0) as it relaxes to its prior. The block sum agrees with the exact total to within about 1.5 nats of between-block correlation. The Gaussian and kNN estimates agree to about 0.3 nats.
- **Most of the cost is amplitude.** The 1-D marginals give σp +4.4 (HD +6.0) and γp +1.9 (+2.2). The remaining ~3 nats is the within-pulsar σp–γp correlation.
- **The paying pulsars are not the ones named on 2026-10-06.** By Occam cost they are J1909−3744 (idx 23), J1939+2134 (25), J1600−3053 (14), J1713+0747 (19), then J1024, J0437 and J2129. Correction to 2026-10-06: ranking by median σp shift (which put J0437 on top) is not ranking by evidence cost. J0437 shifts the most but costs only about 0.5 nats.
- **No γp restriction helps.** No γp restriction on any pulsar or group moves lnB(model/noise) by more than about +0.2. Several lower it, by up to −0.4.
- **Only σp caps help.** Capping σp of J1909 or J1939 below about −16 would lift lnB by roughly 2–6 nats. This is indicative only: almost no noise-region draws fall in R, so the script refuses it. It is also close to a tautology, since forbidding GW-sized red noise favours the GW.

**Decisions / dead ends.**
- **Ruled out: 1(b) of the old handoff** (rerunning 1b with narrower γp). The Occam cost is not in γp width, and the exact reweighting shows γp cuts don't move lnB.
- **The hypothesis "the OU γp prior is too wide" is refuted.** The weaker hypothesis "the balance is Occam" is confirmed.
- **White noise is fixed at MDC2 truth in these runs**, so it carries no prior volume. The script skips constant blocks.

**Open threads.**
- New, untested hypothesis for the gap to Hazboun: almost every OU prior draw is a red spectrum, so red noise imitating the GW is cheap. Enterprise's power-law red noise with γ ∈ U[0,7] spends most of its prior volume on flatter spectra, which would make that imitation expensive. A test would compare the prior predictive fraction of "GW-like" spectra under the two priors, or add power-law red noise.
- Part B cannot quantify σp caps without more noise-region draws.

## 2026-10-06 (later) — 1b GW-vs-noise-only: Argus does not detect it; the gap to Hazboun is Occam, not the estimator

**Goal.** Compute the MDC2 1b GW+noise vs noise-only Bayes factor, which is the comparison Hazboun et al. (arXiv:1912.12939) report as a strong detection (CRN B = 23, HD B = 40), and explain any disagreement.

**What was tried.** The planned design was a new path (scale the GW process noise by λ), but a read-only look at the existing true-Uniform rungs showed a much cheaper exact route. In ridge mode the pivot log-PSD has a Gaussian prior, and noise-only is the limit s → −∞. Wherever the likelihood is flat in s, p(s|d)/π(s) = Z_noise/Z_model. That is Savage-Dickey on a region, which is the same estimator Hazboun used (lowest log-A bins). It is implemented in `workflows/ng15_sgwb_demo/scripts/lnb_gw_vs_noise.py`, with three safeguards:
- a plateau gate across thresholds;
- a KS check that γa is prior-like inside the region;
- an HD−CURN cross-check against path sampling.

Four analytic toys were added to `test/test_lnb_estimators.py`: flat-tail recovery, a non-flat tail, a strong signal, and a non-prior-like nuisance. All pass (36/36 in that file). Three diagnostics followed:
- `diag_gw_amplitude_profile.py` (GPU job 18116982) profiles logL along s at stored draws.
- `diag_gw_noise_tradeoff.py` compares red noise between GW modes.
- `diag_ou_powerlaw_capture.py` (CPU job 18117045) computes, by time-domain KL after timing-model projection on the real TOAs, how much of the injected power law's expected ΔlnL a common OU can recover.

**What was learned.**
- lnB(CURN/noise) = **−0.47 ± 0.13**. This is provisional: the curve drifts from −0.17 to −0.64 with depth, and the tail ESS is small.
- lnB(HD/noise) = **+0.14 ± 0.14**.
- HD−CURN = 0.61 ± 0.19, consistent with path sampling's 0.41 ± 0.03 (1.1σ).
- Hazboun get +3.1 (CRN) and +3.7 (HD).
- The pivot posterior is bimodal and genuinely so: chains hop between modes 70–120 times. The low-amplitude mode switches on per-pulsar OU red noise in J1939+2134, J1909−3744 and J0437−4715 (indices 25, 23 and 3).
- Those are the only pulsars with detectable GWB auto-power. The expected ΔlnL is 31, 3.6 and 4.8 of the 40.25 total; every other pulsar is ≈ 0.
- The stored per-draw logL is ~6–8 nats *higher* in the red-noise mode than in the GW mode, for CURN and for HD alike. Cross-correlation information is weak at this amplitude, and the mode balance is set by prior volume.
- D1's "+98 nats for HD" is measured against each high-mode draw's own red-noise-off baseline, so it is not a fair comparison.
- The spectral shape is fine: the best common OU captures ≈100% of the power law's expected ΔlnL, at pivot −7.1 against an injected −7.21 (two-sided). The integrated OU is ∝ f⁻⁴ above its corner, not f⁻² as first assumed.

**Decisions / dead ends.**
- The λ-scaling path needs no new library code. If a certified number is ever needed, the amplitude-shift ladder is config-only: shift `log10_pivot_psd_min/max` by u, and the integrand is E_u[prime]/σ. It was not run, because the region estimator is reliable for a weak signal like this one.
- Ruled out as causes of the gap: the estimator (same as Hazboun's), the OU-vs-power-law shape, sampling, and the GW amplitude prior (its density at the truth is similar to a log-uniform prior).

**Open threads.**
- Leading hypothesis, not yet tested: the per-pulsar OU red-noise prior (σp U[−20,−12], γp U[−12,−6]) makes the red-noise explanation cheap. In that mode γp spreads over ~3.5 dex. Compare this with enterprise's power-law red-noise priors.
- The CURN plateau drift needs more tail samples to settle.

## 2026-10-06 — The "flat" red-noise prior was a pinned Gaussian; making it uniform collapses 1b lnB 3.04 → 0.41

**Goal.** Fix the red-noise prior bug found in the PR #119 review and find out which MDC2 conclusions survive it.

**What was tried.** The bug was confirmed in `parameter_sampling.sample_reparameterized_parameters`. With `red_noise_prior = flat`, it sampled `Normal(0, 1/sqrt N)` and mapped that affinely onto the box. The effective prior was therefore an unbounded N(mid, (hi−lo)/(6√N)), which at 33 psr is log10γp ~ N(−9, 0.17) and log10σp ~ N(−16, 0.23). The same Gaussian-not-uniform pattern, minus the 1/√N, affects every other NUTS "Uniform": GW pivot-PSD/γa/log10_ha, EFAC/EQUAD and the CW scalars. The user chose to fix red noise only. The fix is on branch `fix/flat-red-noise-prior` (commit 18579c4). `sample_uniform_parameters` now draws plain numpyro `Uniform` sites, numpyro adds the logit transform and Jacobian, and the `*_standardized` latents are gone. Tests now check the prior's moments, that it doesn't depend on N, and that the support is bounded. Note that numpyro's `Uniform.log_prob` does not return −inf outside the support, so the bound is enforced by `biject_to(support)`. Full suite: 424 pass, 1 fail, the known `test_epsilon_gradient_integrates_to_the_likelihood_difference`. The likelihood golden tests pass.

Reruns: `slurm_scripts/mdc2_uprior_rerun.sh` (array job 18034278). It uses the library from a worktree pinned to 18579c4 (`/fred/oz022/tkimpson/Argus-uprior`). It ran the 1b ladder (`mdc2_d1_flat_uprior_eps*`) and the 2b ε=0 rung (`mdc2_flat_uprior_eps000`). The 1b readout was job 18101855 → `outputs/lnb_path_sampling_mdc2_d1_flat_uprior.json`.

**What was learned.**

| | pinned "flat" prior | true Uniform |
|---|---|---|
| 1b lnB(HD/CURN) | 3.043 ± 0.011 | **0.407 ± 0.034** (reliable, min integrand ESS 94) |
| 1b pivot PSD at 1/5 yr, ε=0 rung (truth −6.91) | −6.24 ± 0.71 | −8.73 ± 1.63 (−1.1σ, covered; gate FAIL on R̂ 1.025) |
| 2b pivot excess at 1/5 yr (truth −6.32) | +1.84 dex (+29σ) | **+0.77 dex** (+2.3σ, covered at 95%) |

- The 1b +3.04 was an artefact of near-fixed red noise. 0.41 is consistent with the ~0.55 implied by Hazboun et al.'s HD/CRN ratio, which resolves that long-open tension.
- About 60% of the 2b bias was the prior, not OU-vs-power-law misspecification. That revises the attribution accepted on 2026-09-29.
- With red noise free, NUTS is about 4–7× slower in wall time: 9.1–10.5 h per rung on 4×A100, against 1.5–2.6 h before. There were 0 divergences, but R̂ on the GW and σp parameters is ≈ 1.03 on 4 of the 5 1b rungs, with GW ESS 104–198. So 0.41 is provisional.
- The ε=0.25 integrand (0.24) dips below its neighbours (0.48 at ε=0, 0.67 at ε=0.5). The readout suggests adding rungs at ε = 0.125 and 0.375.

**Decisions / dead ends.**
- The 1b validation chain (+3.04 / scramble −0.76 / no-injection −0.013) is superseded. Don't quote it.
- HD-vs-CURN on 1b was never expected to be strong. The literature's strong 1b detection (B = 23–40) is GW+noise vs noise-only, so that is the next test.
- `check_mdc2_truth.py` overwrites `outputs/mdc2_truth_gate.{json,png}` on every run. It now holds only the two 2b verdicts; the 1b numbers above come from `check_mdc2_truth.py --log10-a -15.18045606445813 --run mdc2_d1_flat_uprior_eps000 --run mdc2_d1_flat_psym_eps000`.

**Open threads.**
- Compute the GW-vs-noise-only Bayes factor on 1b.
- Run longer chains to get R̂ below 1.01.
- Rerun the scramble null and no-injection control under the true prior.
- Open an issue for the remaining Gaussian-not-uniform NUTS priors.
- Decide whether the remaining +0.77 dex on 2b is misspecification.

## 2026-10-02 — 1b holds on the symmetrised Joseph filter; the stack lands as one PR

**Goal.** Check whether the MDC2 1b evidence results, all computed on the unsymmetrised Joseph update, survive the `P = 0.5*(P+P.T)` fix from 2026-09-29.

**What was tried.** Between 2026-09-29 and 2026-10-01, all three 1b path-sampling ladders were rerun on the fix library (`/fred/oz022/tkimpson/Argus-fix-psym/python`, prepended to `PYTHONPATH`). The templates, data and scramble were the same as before. Only the library and the output ids (`mdc2_d1_{flat,null,nogwb}_psym_eps*`) changed. Scripts: `slurm_scripts/mdc2_d1_flat_psym_ladder.sh` (flat) and `slurm_scripts/mdc2_d1_controls_psym.sh` (`KIND=null|nogwb`). Each ladder was then read out on CPU with the same library: `lnb_readout.sh` for flat and nogwb, and the new `lnb_scrambled_readout.sh` for the null.

**What was learned.** Nothing moved:

| 1b ladder | old filter | symmetrised filter |
|---|---|---|
| flat (HD vs CURN) | 3.0431 | 3.0432 ± 0.011 |
| sky-scramble null | −0.766 | −0.759 ± 0.009 |
| no-injection control | −0.0131 | −0.0131 ± 0.0002 |

All 15 rung logs print `symmetrised: True`, and all three readouts report `library: .../Argus-fix-psym/python` and `reliable: True`. So on 1b the covariance drift never mattered at the level of the evidence. The −∞ holes were a 2b/self-gen problem (loud low-corner red noise), and the 1b validation chain (detection, scramble null, no-injection control) now stands on the fixed filter.

Readout cost: the first flat readout (job 17657822) hit its 4 h limit. `lnb_readout.sh` now allows 8 h, documents the real 3.5–4.5 h / ~36 GB cost, and accepts a `REPO_PY` override so a ladder can be read out on a non-main library. A scrambled ladder must never go through `lnb_readout.sh`, because its `--evaluate` would use the TRUE ORF. That is why `lnb_scrambled_readout.sh` exists.

Caveat: `provenance.json` in these 15 outputs records `git_sha` 36e5a6a, the main checkout's HEAD, not the library that ran. This is the known `stamp_provenance.py` gotcha. The rung logs are the authoritative record of the library.

**Decisions / dead ends.** Step 1 of the 2026-09-29 plan is closed. The 7-branch stack (`feat/orf-path-evidence` → … → `fix/kalman-covariance-symmetry`) lands as ONE PR rather than as ordered PRs, since the fix's tests depend on the `mdc2` fixture from the masked-marginal branch anyway.

**Open threads.**
- The per-pulsar red-noise model design session for M3 (an OU mixture vs the joint reformulation in issue #115) is next.
- Still open from 2026-09-29: our 1b lnB of 3.04 vs the ~0.55 implied by Hazboun's table; ha reading about 1σ low across 6 seeds; 2b ε>0 rungs not rerun on the fixed filter; the pre-existing `test_epsilon_gradient_integrates_to_the_likelihood_difference` tolerance failure; the ignored `slogdet(Λ)` sign on the informative marginal path.

## 2026-09-29 — The −∞ holes were an unsymmetrised Joseph update; fixed, and 2b's amplitude bias is real

**Goal.** Find the likelihood-numerics fault that froze NUTS chains on MDC2 2b and on the OU self-gen spike, fix it, and then see what the spike's question looks like once every chain moves.

**What was tried.**
- Wrote `workflows/ng15_sgwb_demo/scripts/diag_filter_trace.py`. It replays `_run_kalman_filter_marginal` epoch by epoch at checkpointed frozen positions and logs S's eigenvalues, cond(S), jitter/min-diag, the slogdet sign, P's min eigenvalue and P's asymmetry, plus an eigenvector attribution at the first bad epoch.
- Tested a single hypothesis in the replay only (`--symmetrise`): re-symmetrise P after each update.
- Applied `P = 0.5*(P+P.T)` in `_update` and `_update_marginal` (`python/argus/jax_kalman_filter.py`) on branch `fix/kalman-covariance-symmetry`, in worktree `/fred/oz022/tkimpson/Argus-fix-psym`, stacked on the spike branch because main lacks the masked filter and the ORF path. Wrote failing tests first (`test/test_covariance_symmetry.py`, frozen points in `test/data/frozen_nuts_points.json`).
- Reran ε=0 on 2b and self-gen on the fixed filter (`slurm_scripts/rerun_eps0_psym.sh`). Checked the truth pivot definition, ran a GW-only control (`data/mdc2_inject_ou`), then a 6-seed GW-only calibration (`slurm_scripts/mdc2_ou_calib.sh`, seeds 1–5).

**What was learned.**
- Mechanism: the Joseph product was never re-symmetrised. Asymmetry grew ~×1.3 per epoch (1e-19 → 1e-10). At late epochs (150–176) the variance of one pulsar's measured combination φ/f₀ − r went to ~−1e-11 (J1939 on 2b ch1; J0437 and J1744 on self-gen). S inherited a ~−1e-12 eigenvalue, the slogdet sign flipped and logL became −∞.
- The jitter/PD-guard suspicion from 2026-09-26 was wrong. The jitter is ~1e-6 of min diag(S), and the guard only reports the problem.
- The drift also corrupted FINITE likelihoods: up to 9.3 nats on GPU, and marginal-vs-sequential gaps of 2.8 and 6.6 nats. After the fix every frozen point is finite and gradients are finite. The marginal golden is unchanged to 4 dp (63618.7970); the sequential golden moves 0.63 nats toward it. A100 value+grad cost is ~0.7% (164.3 → 165.5 ms). A residual 0.1–0.3 nat backend gap exists at healthy points too; it is a pre-existing floor of the sequential filter on real data, and the test tolerance (atol 0.5) was set above it only after measuring it.
- Reruns: 2b ε=0 gives 4/4 chains at pivot −4.776 ± 0.064, r̂ 1.005, 0 divergences, 1.8 h (was 13.5 h). Self-gen gives 0 divergences, r̂ 1.009, 2.2 h. Checkpoints confirm chain 1 was frozen at EVERY 2b rung (one unique value, step ~1e-15), including the ε=0.75 chain previously called "moving freely". The one exception is ε=1.0 chain 0: it moves but sits at −5.55.
- The truth pivot definition matches the sampler's exactly (−6.3194 at 1/5 yr).
- 6-seed GW-only calibration: seed 0 was an outlier (pivot z +2.0, γa z +3.7). Pooled: pivot −0.15 dex (seed scatter 0.24, p = 0.19), γa calibrated (KS p 0.80), ha ~1 posterior sd low (p ≈ 0.03, marginal). So 2b's +1.54 dex is ≈6× the realisation scatter: a real effect of its power-law red noise, not a method bias. Model-shaped OU red noise (self-gen, one seed) adds only ~+0.3 dex.

**Decisions / dead ends.**
- Correction to the 2026-09-10 and 2026-09-26 entries: 2b was never bimodal, and the spike's decision rule is moot. `notes/RESULTS_2b_flat_priors.md` is annotated in place with a correction section; `notes/SPIKE_noise_model_misspecification.md` has an outcome section.
- Accepted: 2b's excess is power-law-vs-OU misspecification (~0.3 dex of it leakage). No multi-seed leakage run.
- `test_correlation_path.py::test_epsilon_gradient_integrates_to_the_likelihood_difference` fails identically with and without the fix (7.5e-5 rel vs rtol 1e-5). It is pre-existing and was left alone.
- `stamp_provenance.py` records the main checkout's HEAD, not the library actually used. The eight `outputs/*_psym/provenance.json` files were patched by hand with `library_git_sha` e83e4d6.

**Open threads.**
- All 1b results (lnB +3.04, scramble −0.77, no-injection −0.013) were computed on the unsymmetrised filter and need re-validation.
- The fix sits atop 7 unmerged branches (25 commits) with no open PRs.
- M3 needs a red-noise model that can represent a power law, or the #115 joint reformulation.
- On the informative marginal path, the sign of slogdet(Λ) is not checked (it went −1 in one unsymmetrised replay).
- ha reads ~1σ low across seeds, which is worth watching.

## 2026-09-26 — The noise-model spike ran and cleared neither hypothesis; the 2b "bimodality" is a stuck chain in −∞ likelihood holes

**Goal.** Run the pre-registered spike (`workflows/ng15_sgwb_demo/notes/SPIKE_noise_model_misspecification.md`) to decide whether the MDC2 2b flat-prior failure is caused by misspecification (OU vs power-law per-pulsar red noise) or by the GW↔red-noise degeneracy.

**What was tried.** On branch `spike/noise-misspecification` (cut from `feat/no-injection-control`):
- Re-verified that the pulsar ordering is the same in the feathers and the noise JSON.
- Independently recomputed the 33 pivot-matched σ_p values (they agree with the doc to <5e-5 dex).
- Generated `data/mdc2_ou_selfgen` (`slurm_scripts/mdc2_ou_selfgen_generate.sh`). The recipe in the doc failed at first because argparse reads a comma-list that starts with `-` as a flag. It needs `--log10-sigma-p=...`, and the doc is now fixed. After projecting out the timing model, the quiet pulsars match the existing OU-only injection exactly. The loud pulsars are comparable to 2b, with J1643 about 2× louder.
- Ran one ε=0 rung (job 17416541, `slurm_scripts/mdc2_ou_selfgen_rung.sh`, template = 2b flat template with only data_path and output_id changed). It ran 5–15× slower than the 2b rungs and TIMED OUT at 16 h with 500/1000 draws saved.
- Wrote `scripts/diag_warmup_collapse.py` (driven by `slurm_scripts/diag_warmup_collapse.sh`, CPU). It rebuilds each run's exact model. It reports potential energy and gradient at the chains' seed-42 init points and at their checkpointed final points, the adapted mass matrix, and the one-leapfrog energy error dH for eps from 1 to 1e-14.

**What was learned.**
- The spike rung is ENTIRELY FROZEN in all four chains: every parameter has zero within-chain sd, 56% of transitions diverge, ESS is 4, and the adapted step size is about 1e-14. The pre-registered decision table assumed moving chains and cannot be applied.
- **Correction to the 2026-09-10 entry and `notes/RESULTS_2b_flat_priors.md`:** 2b was never bimodal. In every 2b rung chain 1 is frozen: a single unique value (e.g. pivot −6.1196 for all 1000 draws at ε=0.75), step size 2–8e-15, and inverse mass exactly 9.9e-6. That value is numpyro's regulariser for a window with zero variance. Its potential energy is 1,100–1,700 nats worse. Chains 0/2/3 have step size ≈0.35, 0–1 divergences, and agree on pivot ≈ −4.75. The claim that chain 1 "moves freely" was wrong.
- Mechanism: at the collapsed positions the potential energy is +inf (log-likelihood −inf) while the gradient stays finite. Within 1e-12–1e-4 of those points, PE jumps to ±inf or NaN at scattered step sizes, even for self-gen chains sitting in the best-PE region near truth. Healthy chains show |dH| ~1e-4 (the roundoff floor) all the way down to eps 1e-14, i.e. a smooth surface. 2b chain 1's checkpointed point scored finite on the GPU during the run (−64,636) but is inf on CPU, so it sits on a numerical knife edge.
- At init, self-gen gradients reach 1e4–8e6 (PE as high as +3.6e6), versus ~4e2 on 1b and 2b.
- Suspect: `jax_kalman_filter._log_likelihood`, i.e. `jnp.where(sign > 0, ll, -inf)` plus a jitter of `1e-9 * mean(diag)`, when loud low-corner red noise makes the innovation covariance ill-conditioned. NOT yet confirmed at the per-epoch level.

**Decisions / dead ends.** The misspecification-vs-degeneracy framing is set aside. The blocker is likelihood numerics, so no new red-noise kernel or prior remedy until that is fixed. The spike rung was not resumed, since its remaining draws are worthless.

**Open threads.**
- Per-epoch filter trace at the frozen points: condition number of S, the slogdet sign, jitter relative to min diag, and the first epoch that goes −∞.
- A fix in `_log_likelihood`, gated by the goldens plus a benchmark.
- Once all chains sample, rerun the spike.
- Look at 2b's amplitude bias: the healthy chains give pivot −4.75 against an injected −6.32 on a published non-detection. This may be where misspecification actually shows.

## 2026-09-10 — The estimator is validated; the noise model is not

**Goal.** Run the next task in `openspec/changes/sgwb-detection-route`. The user's memory was
that tasks 4.3-4.7 (the scramble ensemble) had been dropped on cost; checking, they had not
been decided at all — 4.5 is the task that makes that decision, and `design.md` carried a live,
unexecuted clause requiring a re-cost if the bake-off forced estimator B, which it did.

**What was tried.** Two ladders in parallel plus the cheap decision items. Task 1.9 (the
no-injection control) turned out to be far cheaper than the notes claimed:
`inject_powerlaw_gwb.py` is not 6-pulsar NG15 machinery needing a port — it is geometry-agnostic
(`EXPECTED_NPSR = 6` is used only in a `print`) and had already run at 33 pulsars in August to
build the kernel-systematic pair. It replaces the residual column outright rather than adding to
it, so a signal-free set at the 1b geometry is CPU minutes: `--log10-A-gw -30`, white noise only.
That last choice is not a shortcut — the upstream IPTA README's dataset table lists `g1.d1a(b)`
as WN and `g1.d2a(b)` as WN,RN, so white-noise-only IS 1b's noise model. Measured residual RMS
came out 0.87-1.09x the white-noise prediction across the 33 pulsars.

The second ladder was the 2b generalisation test the last two sessions had flagged as the next
substantive run: 1b is the one dataset where flat per-pulsar priors are the true model, so
everything the project rests on had been validated where it could not fail. Before spending A100
time, `data/mdc2_all` — a symlink into a stale treehouse worktree outside /fred — was re-ingested
into a real directory and all 33 feathers verified byte-identical to the symlink target.

Alongside, task 1.10 froze the evidence procedure and 4.5 recorded the ensemble decision.

**What was learned.** **The no-injection control passes: `lnB = -0.0131 +/- 0.0002`,
`reliable: true`,** against a `|lnB| < 1` band written into the config and job headers and
committed (d4065eb) before the readout ran. All five rungs r_hat 1.010, 0 divergences, ~1h25m
each. The GW pivot log-PSD sits at -9.69 flat across the whole eps path (0.04 dex from eps=0 to
eps=1), a mild upper limit against the Normal(-9, 1.333) prior rather than the prior handed back.

That completes `sgwb/model-selection`, and the three cases separate by the SIZE of the integrand
rather than by a threshold on the final number:

    injected signal, true ORF      +4.695 -> +1.558    lnB +3.043
    same data, scrambled ORF       -0.386 -> -1.130    lnB -0.766
    no injected signal, true ORF   -0.015 -> -0.012    lnB -0.013

Each is the right *kind* of answer. The control's integrand is ~100x smaller in magnitude than
the scramble's, so the estimator is not emitting a number of fixed scale with a varying sign.

**The 2b ladder failed, and that is the session's real finding.** Flat joint priors do not sample
on the one MDC2 dataset with injected per-pulsar red noise. Two rungs, identical behaviour:
r_hat 1.59/1.58 (ArviZ, on sampled sites), min ess_bulk 7, 372 and 833 divergences, one chain
frozen with exactly zero within-chain variance in both, 13h28m and 7h33m against 1.5-2.4 h on 1b.
The three live chains land at -4.77 in BOTH rungs — turning on a quarter of the HD correlation
moves them not at all — against an injected pivot log-PSD of -6.3194, so +1.5 dex high and
confidently so. At eps=0.25 the frozen chain sits within 0.01 dex of truth, consistent with at
least two modes the sampler cannot move between. The empirical-prior 2b ladder converged on
byte-identical feathers, so the noise priors are the only variable.

**Two corrections to earlier write-ups.** (1) The ridge pivot prior is not a uniform box.
`prior_models._reparam` sets `mean = (min+max)/2`, `std = (max-min)/6` and
`parameter_sampling` samples `prime ~ Normal(0,1)`, so `[-13,-5]` declares
**Normal(-9, 1.333)** with the declared range as its +/-3 sigma interval. Nothing rails against
a hard edge; `prime` IS the value in prior sigmas. (2) Two r_hat conventions are in play and
they disagree by an order of magnitude when a chain is frozen — the job log carries numpyro's
`print_summary` (27.5 for the 2b rung), while `numpyro_diagnostics/mcmc_diagnostics.txt` and
ArviZ give 1.59. The repo's stored diagnostics are ArviZ, so ArviZ is what should be quoted.

**Decisions / dead ends.** **The scramble ensemble is deferred** (task 4.5,
`notes/null_ensemble_cost_decision.md`). The bake-off froze estimator B at 5 runs per
realisation, ~40 A100-h, so p < 0.1 costs ~400 A100-h and p < 0.01 ~4000. On MDC2 the answer is
already known, so an ensemble here buys a rehearsal rather than a claim, and 6.7/7.6 already
provide for a degraded null on real data. The bound stays p < 1 and no result may quote a
false-alarm probability until an ensemble exists. Tasks 4.3, 4.4, 4.6, 4.7 are annotated
deferred, not deleted; 4.3 is a cost lever, not a correctness gate, and is unnecessary for a
cold ensemble.

**`sgwb/array-analysis-procedure` was rewritten.** Its "Noise is constrained in two stages"
requirement mandated the empirical-prior procedure that was measured to absorb the background,
so the spec required something no reported result does. Replaced by joint sampling under priors
not derived from single-pulsar fits of the same data, plus a new scenario requiring the
noise-prior choice be exercised on data containing red noise before it is frozen — which fails
on its first application.

**A guard of mine misfired and was fixed properly rather than loosened.** `lnb_readout.sh`
grepped whole configs for "scramble" and matched the header comment explaining why a scramble
does not close task 1.9. Investigating the honest fix showed there is no cheap way to prove a
ladder was unscrambled from its artefacts: the ORF reaches the filter through the data dict, not
a config key; the checkpoint stores only a composite fingerprint hash; the `.nc` attrs carry no
ORF provenance; and at eps=0 the scrambled and true runs are genuinely identical. The guard is
now labelled a naming tripwire and the header says so.

**Open threads.** The next step is NOT the task list. The user's hypothesis, which the data
support, is that the 2b failure is **model misspecification rather than prior width**: MDC2 (like
all PTA simulations) injects per-pulsar red noise as a power law, while Argus fits an OU process
whose residual PSD bends from f^-2 to f^-4 across the band. A power law has one constant slope,
so an OU cannot be one over MDC2's ~2 decades at any parameter value. Checking the truth refines
the mechanism: only 3/33 pulsars are steeper than f^-4, so "OU can't be steep enough" is not the
story; only 4/33 have red noise above their white floor at 1/5 yr, and all four are SHALLOW
(gamma 2.3-2.7) but loud (J1939+2134 at +2.0 dex over white, J1643-1224 at +1.7). 1b has no
per-pulsar red noise at all, which is why it works there.

A spike is designed, approved and **fully written up** in
`workflows/ng15_sgwb_demo/notes/SPIKE_noise_model_misspecification.md`, but not run: synthesise
one dataset at the 2b geometry drawn entirely from Argus's own generative model (OU per-pulsar
red noise band-matched to each pulsar's injected power, OU GW at 2b's band-referenced amplitude,
same white noise and epochs) and run a single eps=0 rung with the identical failing config,
~8 A100-h. Clean sampling confirms misspecification; identical failure exonerates it and points
at the GW<->red-noise degeneracy. This also generalises the kernel systematic (tasks 5.x), which
had been framed as being only about the GW kernel.

All 33 OU red-noise amplitudes are derived in that file so nothing is left to work out. They are
**pivot-matched** at f = 1/5 yr with the corner at log10_gamma_p = -9.0, following 5.1's
convention, rather than matched on in-band variance: with the corner below the band the OU is
f^-4, so its variance integral is dominated by f_lo, and matching variance to a gamma ~ 2.5 power
law would pile the injected power where the marginalised timing model absorbs it — loud data that
constrains nothing. The variance-matched list is recorded too, but is not the one to use. Pulsar
ordering was verified identical between the feather glob and the noise JSON; a silent permutation
there would give every pulsar the wrong amplitude with no error raised.

**Ladder completed after the above was written.** All five 2b rungs failed (r_hat 1.58-2.21,
ess_bulk 5-7, 372-938 divergences, 7-13.5 h each), and finishing it changed the characterisation:
the failure is **bimodality, not a stuck chain**. At eps=0.75 chain 1 moves freely but stays in a
low mode near truth; a frozen chain is just the degenerate case of a chain that cannot leave its
mode. The high mode sits at -4.73 to -4.78 across the entire eps path, wholly indifferent to the
correlation structure, while the low mode tracks the injected -6.3194. At eps=1 the split becomes
2-2 rather than 1-3 and r_hat worsens to 2.21 because two chains now disagree with two, which may
hint that the HD correlation does favour the true amplitude and the sampler cannot exploit it
while it cannot mix — one rung and a change of one chain, so recorded as something to test rather
than to believe. Any remedy has to address two non-mixing modes.

Still unresolved from earlier sessions: our lnB 3.04 against the ~0.55 implied by ratioing
Hazboun's HD(40)/CRN(23) rows for g1.d1.

## 2026-09-07 — The sky-scramble null passes: the flat-prior lnB tracks correlation, not prior width

**Goal.** Run the null half of `sgwb/model-selection`, which had never been run despite the
branch being named for it. Yesterday's flat-prior ladder gave lnB(HD/CURN) = 3.043 on MDC2 1b;
that number does not separate "we detect the Hellings-Downs correlation" from "flat red-noise
priors let the GW claim any common power going." The way to tell is to destroy the correlation
pattern and change nothing else.

**What was tried.** `scripts/sky_scrambles.py` and the `[WarmStart]` machinery already existed
and were unit-tested, but nothing connected either to a run: no scramble artefacts anywhere, and
no driver. Exhaustive grep confirmed there is no config key for the ORF at all — it reaches the
filter through the data dict (`data["hd_correlation"]`), which is exactly why `run_curn.py`
swaps in the identity by monkeypatching `get_processed_residuals` rather than editing the
library. The null driver is that file with the identity replaced by an accepted scramble.

Two traps were identified before spending queue time and both mattered. First,
`lnb_path_sampling.py --evaluate` does not read the integrand out of the rung files; it
recomputes it, rebuilding data and filter via `workflow.setup_data_and_kalman_filter`. That
reload picks up the TRUE ORF even when every rung was sampled under a scrambled one, and would
have returned a well-formed, `reliable: true`, entirely meaningless number — the ORF fingerprint
in `bayesian_inference` guards *resume*, not the estimator. Second, that file must not be edited
at all: `sgwb/model-selection` freezes the production evidence procedure, so a scramble flag on
it would have marked the 3.043 stale. Both are solved by `scripts/lnb_scrambled.py`, which
installs the same override and delegates, leaving the estimator byte-identical.

One accepted scramble (seed 0, match 0.0025 against the true ORF, threshold 0.2), cold with full
warmup, full 5-rung ladder, `configs/mdc2_d1_null_rung.ini.template` differing from the flat
template by exactly one line (`output_id`), verified by diff.

**What was learned.** **The null passes.**

    ln B(HD/CURN)   null -0.7656 +/- 0.0097     flat +3.0431 +/- 0.0148
    integrand       -0.386 -> -1.130            +4.695 -> +1.558

Both `reliable: true`, all gates clear with room. The integrand flips sign completely and is
monotonic at every rung, so the null integral is not small values cancelling. Flat priors do not
manufacture Hellings-Downs evidence; the amplitude recovery and the 3.043 both stand.

**The null is negative, not zero, and that is the correct answer.** -0.766 sits 79 sigma from
zero in the estimator's own uncertainty. Imposing a *wrong* correlation pattern on data that
contains a real one fits actively worse than assuming no correlation at all, so a scramble on
signal-bearing data must land below zero; a near-zero result would have been the surprise. The
sign of the penalty is itself evidence that the estimator responds to geometry rather than to
prior width. Supporting this, at eps=0.75 the amplitude posterior is 3.3x wider under the
scramble (sd 0.972 vs 0.292) at essentially the same centre — expected, since scrambling
preserves the ORF diagonal, so each pulsar's auto-power and hence the common signal is untouched
and only cross-correlation information is lost.

A correctness check came for free. At eps=0 the ORF is the identity for any geometry, so
`mdc2_d1_null_eps000` and `mdc2_d1_flat_eps000` sample the same target — and they agree
**bitwise**, all 13 posterior variables over 4000 draws, max absolute difference exactly 0,
across genuinely distinct files written three days apart on different nodes, with the null run's
log confirming the scramble was installed. Pre-flight separately confirmed on the real data that
patched and unpatched loads differ in `hd_correlation` and nothing else. All five rungs: 0
divergences.

**Decisions / dead ends.** **A sky scramble is not the no-injection control, and the spec was
reworded to stop conflating them.** "lnB consistent with zero" is the criterion for a dataset
with no correlated signal to mis-describe; MDC2 group1 has no such dataset
(`group1_gw_parameters.json` holds dataset1 and dataset2 as GWB and dataset3 as a CW source), so
task 1.9 still needs a synthesised signal-free set at the 1b geometry or an explicit decision to
drop it. `sgwb/model-selection` now carries a separate "Falsification by sky scramble" scenario,
and its injected-signal scenario was re-pointed from 2b to **1b** — 2b is a published
non-detection, so lnB >= 3 was never reachable on it and the old gate tested the dataset rather
than the estimator.

**Warm starts were deliberately not used**, though they exist and would have halved the cost:
`checkpointing.py` requires validating them against full-warmup runs first, and a gate result
should not depend on tuning borrowed from the signal run. This cold ladder is that baseline.

**N=1 gives no false-alarm probability.** The honest bound is `p < 1`; the +/- 0.0097 is
numerical precision, not scramble-to-scramble scatter. Deliberately not slipped into this run.

**Open threads.** The ensemble that would turn lnB into a significance costs ~40 A100-hours per
realisation, so ~4000 for 100 — almost certainly unaffordable, and the null-calibration spec
requires scaling the claim to what compute allows rather than quoting a resolution the ensemble
cannot support. Unchanged from yesterday and still the bigger risks: 1b has no injected
per-pulsar red noise so flat priors were the true model there, making the 2b flat ladder the next
substantive test; the OU-vs-power-law kernel systematic (tasks 5.2-5.5) is barely started and is
the largest remaining scientific exposure for a real-data claim; and our lnB 3.04 against the
~0.55 implied by ratioing Hazboun's HD/CRN rows is still unresolved.

**Operational.** Run the path-sampling readout as a SLURM CPU job, not on the login node. This
one took 6h33m (~85 min/rung) holding 36 GB resident against the ~30 min recorded for the flat
ladder, purely because the login node was cgroup-limited to 1 core at load average 17.5. It
survived, but a multi-hour 36 GB login-node process can be reaped at any moment.

## 2026-09-06 — The removal test confirms it: flat red-noise priors recover the GWB on 1b

**Goal.** Prove or refute the 2026-09-04 diagnosis — that the two-stage empirical-prior noise
procedure absorbs the GWB — by removing the empirical priors and nothing else.

**What was tried.** `configs/mdc2_d1_flat_rung.ini.template` is
`mdc2_d1_ladder_rung.ini.template` with exactly one change, verified by diff: the two
empirical lines out, `red_noise_prior = flat` in, plus the `output_id`. Ridge basis,
EFAC/EQUAD fixed from truth, `orf_path = fixed`, NUTS settings and every prior range held
identical, so the comparison isolates the noise priors and nothing else.

Two things were checked before spending queue time, both of which mattered. First,
`empirical_priors_path` takes **precedence** over `red_noise_prior` in
`get_pulsar_noise_priors` (`prior_models.py:264`) — the empirical branch returns before the
flat branch is reached, so setting `flat` alone would have silently produced a duplicate of
the run it was meant to control against. The path had to be *removed*. Both job scripts now
hard-fail if it reappears. Second, a CPU dry run confirmed both configs build 33-element
flat Uniforms with `empirical_specs = None`, i.e. the same 68 sampled sites as the empirical
runs (`parameter_sampling.py:394-410`).

Ran the two endpoints first (`mdc2_d1_flat_ladder.sh`, eps = 0 and 1) as a pure amplitude
diagnostic, then infilled eps = 0.25, 0.5, 0.75 (`mdc2_d1_flat_infill.sh`) to complete the
frozen 5-point grid and get a Bayes factor.

**What was learned.** **The diagnosis is confirmed and the fix works.**

    pivot log-PSD, eps=1:  empirical -9.507 (sd/prior_sd 0.99)  ->  flat -6.466 (sd/prior_sd 0.21)
    ln B(HD/CURN):         empirical 0.0527 +/- 0.0039          ->  flat 3.043 +/- 0.0148
    injected truth: -6.908

A 3-dex move onto the injected value. The posterior stopped being the prior: sd falls from
99% of prior width to 21% at full Hellings-Downs. All four gates on the path-sampling
estimator pass — Romberg residual 0.0015 against a 0.1 ceiling, min integrand ESS 921
against a floor of 50, endpoints covered, `reliable: true`.

The obvious worry — that flat priors merely leave the per-pulsar red noise unconstrained so
the GW hoovers up all the common power by default — does **not** hold. Per-pulsar posterior
sd is 0.218, i.e. 9.4% of the Uniform(-20,-12) prior sd, with 0/33 railing and the 33
medians spanning only -16.23 to -15.31. The red noise is pinned by the data; the GW wins the
degeneracy on evidence. That the median (-16.08) sits near the prior midpoint (-16) is
coincidence.

Sampling was a non-issue. Every rung converged with 0% divergences and r_hat <= 1.003, in
1.5-2.5 h on 4 A100s. The fear that wide priors would blow up the tree depth was unfounded,
and 68-D joint noise+GW sampling is evidently not the obstacle issue #115 assumed at 33
pulsars.

**Two corrections to yesterday's write-up.** (1) The mechanism in
`notes/PROBLEM_empirical_priors_absorb_gwb.md` predicted the right outcome but is not the
right story. Under flat priors *both* the GW (-6.5) and the red noise (-16.08) end up higher
than under empirical (-9.5, -17.79) — not a clean see-saw. The empirical Stage C posterior
also drifted 1.25 dex *below* its own prior centre (-16.54 implied by the Stage A locs),
which the x2 inflation made an unremarkable ~0.6 sigma excursion. Don't restate "Stage A
inflates the red noise, Stage C inherits it" without re-deriving it. (2) I predicted the
path-sampling integrand would *rise* with eps once the fix was in. It falls monotonically,
4.69 -> 1.56. That is fine — the integrand is d lnZ/d eps, so what matters is that it is
positive and large throughout, meaning evidence accumulates all the way to Hellings-Downs.
The empirical ladder's failure signature was its *magnitude* (~0.05, i.e. near zero), not
its slope.

**Decisions / dead ends.** **The two-stage empirical-prior noise treatment is dead.** Not
worth further tuning: larger inflation was already predicted to fail because the centres are
wrong rather than the widths, and the removal test shows the whole scheme is unnecessary at
this scale. Flat per-pulsar priors sampled jointly — the field standard — simply work.

**The MDC2 1b amplitude sits 1.57 sigma high** at eps=1 (median -6.466 vs -6.908, +0.44 dex),
with the truth near the lower edge of the 95% CI [-7.03, -5.94]. It formally passes, but only
just. The OU-vs-power-law kernel mismatch independently accounts for ~0.2 dex of that, not
obviously all of it. Folding this into M2's gamma=13/3 work rather than chasing it separately.

**A queue casualty, not a code fault.** Array task `16212052_1` (eps=0.5) was `CANCELLED by 0`
after 2m09s as `milan-gpu` came back from a partition-down window; no log file was ever
written and no output dir created. Resubmitted alone with `sbatch --array=1` so the two
surviving tasks were undisturbed. Worth remembering that a cancelled array task on this
cluster can leave literally no trace in `outputs/logfiles/`.

**Open threads.** The headline number is not yet defensible, for two distinct reasons.

1. **No null has ever been run.** `openspec/changes/sgwb-detection-route/.../model-selection/spec.md`
   requires both an injected-signal case (now passing) *and* a null case returning lnB
   consistent with zero. `scripts/sky_scrambles.py` exists but has never been executed — no
   scramble artefacts in `data/` or `outputs/`, despite the branch being named
   `feat/sgwb-null-calibration`. Until a scramble returns ~0, lnB = 3.04 does not separate
   "we detect the signal" from "flat priors manufacture HD evidence."
2. **1b is the dataset where flat priors are the true model** — it has no injected per-pulsar
   red noise. Generalisation to data that does (2b) is untested. Expect lnB ~ 0 there but an
   *informative* amplitude upper limit near Hazboun's <1.4e-15, rather than a return of the
   prior. That is what would make flat priors defensible rather than validated on the easy case.

Also unresolved: our lnB(HD/CURN) = 3.04 against the ~0.55 implied by ratioing Hazboun's
HD(40)/CRN(23) rows for g1.d1 — a factor ~12 in odds. The ratio is rough (their rows may
differ in white-noise treatment, and their headline B is GW-vs-noise-only), so this is not
necessarily a discrepancy, but it must be resolved before claiming agreement with the
literature. And 3.043 clears the lnB >= 3 gate by 0.043, which invites the question of
whether the gate was tuned to the answer; the amplitude recovery is the stronger evidence
and should lead any write-up.

The gate spec itself still needs re-pointing from 2b to 1b, with a positive control made a
standing requirement.

## 2026-09-04 — Positive control on MDC2 1b FAILS: the two-stage noise procedure absorbs the GWB

**Goal.** Decide whether the low MDC2 Bayes factor (lnB = 0.175 on dataset 2b) was the data or
our pipeline, and act on the answer.

**What was tried.** Three diagnostics were queued, cheapest first, on the reasoning that a
published benchmark on a public dataset beats standing up a reference implementation.

The **literature check** came first and answered the original question outright. Hazboun et al.
(arXiv:1912.12939) report MDC2 open dataset 2b — identified exactly against our local truth
JSON on amplitude, spectral index, pulsar count, baseline, cadence and the b variant — as a
**non-detection under every search method they tried**: Bayes factors 1.1-2.6 against their own
declared threshold of 3, and an amplitude *upper limit* of <1.4e-15 against the 1.3e-15
injection. Their B is HD-vs-noise-only where ours is HD-vs-CURN; ratioing their HD and CRN rows
gives B(HD/CURN) ~ 0.88, lnB ~ -0.13, against our +0.175. Both indistinguishable from zero.

That exonerated the pipeline on 2b and, more usefully, pointed at a better test. Their dataset
1b has a *smaller* injected amplitude (0.66e-15 vs 1.3e-15) but **no per-pulsar red noise**, and
was strongly detected: B = 40 (free WN) to infinity (fixed WN), with a real amplitude
measurement 0.7 +0.4/-0.3 e-15 against 0.66 injected. Red noise is covariant with a common red
background, and that — not amplitude — is what makes 2b undetectable for everyone.

So 1b became the **positive control**: a dataset where a working pipeline must return a decisive
answer, carrying an independent published number to check against. Ingested `dataset_1b` to
feathers, staged 33 per-pulsar directories, ran the full frozen procedure — Stage A (33 jobs,
all PASS, no railing), empirical-prior extraction, then the 5-rung path-sampling ladder.

**What was learned.** **The control failed, and the failure is ours.**

    ln B(HD/CURN) = 0.0527 +/- 0.0039   [reliable, every gate passes]
    integrand flat at ~0.05 across the whole eps path (0.044, 0.051, 0.045, 0.057, 0.065)

The decisive evidence is not the Bayes factor — that comparison needs care, since their headline
B is a different and easier question. It is the **amplitude**. The prior on the pivot log-PSD is
N(-9.0, 1.333); the injected truth is -6.908, i.e. +1.57 prior-sigma from the centre. At all five
rungs the posterior sd is **95-99% of the prior sd** and the centre is shifted less than half a
prior-sigma, *away* from truth. The posterior is the prior. The published analysis measures this
amplitude; we recover no information about it at all.

**The mechanism.** Stage A fits each pulsar alone with the GW fixed at log10_ha = -20, so by
design its red-noise posterior absorbs the *total* per-pulsar red power — the config header says
exactly this. Stage C then uses those posteriors as PRIORS on per-pulsar red noise. The joint fit
therefore begins from a state where all the common power is already explained as 33 independent
noise processes; adding GW amplitude would over-explain the data, so the GW drifts back to its
prior. We subtract the signal, then look for it in the residual.
`empirical_prior_inflation = 2.0` was the intended safeguard, but it widens the priors without
moving their *centres*, and the centres are what is wrong.

The mechanism predicts the effect is worst where the GWB is a larger fraction of the red power
Stage A absorbs, and that prediction holds: 1b (GWB is all of it) gives 0.053, 2b (diluted by
real injected red noise) gives 0.175 — three times larger on the *dirtier* dataset. Stage A's own
numbers corroborate the dilution: median log10_sigma_p = -16.70 on 1b against -16.01 on 2b, with
2b higher in 24 of 33 pulsars.

**Decisions / dead ends.** **The 2b result no longer validates anything.** Its agreement with the
literature is plausibly coincidental — both near zero, for different reasons — so it cannot be
cited as evidence the pipeline works. **M1's "Stage C truth gate PASS at -0.35 sigma" is
reinterpreted as passing by being uninformative**: a +/-1.8 dex posterior covers the truth
because it covers everything. Breadth was read as success when it was the symptom. And M1 never
had a positive control; that omission is what hid this for two months.

Deliberately bounded what is *not* implicated: the likelihood (goldens bit-identical, masked and
marginal paths agree to 6e-12), the estimators (validated analytically, mutually consistent at
0.73 sigma), the sampler and ridge geometry (44 of 44 SLURM runs converged, 0% divergences,
r_hat <= 1.02), and the OU kernel mismatch (~0.2 dex, not a factor of 100). The defect is
confined to the noise-modelling procedure between the data and the likelihood.

The **prior-inflation sweep and louder-injection test, planned as the next experiments, were both
superseded** — the first because the literature said the 2b confusion was intrinsic, the second
because 1b is strictly better than a synthetic injection (it carries a published reference value).
Running the cheap literature check first saved both.

**Open threads.** The mechanism is strongly indicated but **not yet proven by removal**. The
decisive test is one configuration change: run 1b at eps=0 and eps=1 with
`red_noise_prior = flat`, dropping the empirical priors (~9 h GPU). Same 68 dimensions as the
runs that just sampled cleanly, so the sampling risk is low. If the amplitude moves from -9.5
toward -6.9, diagnosis and fix are confirmed together.

If confirmed, the noise treatment must be replaced: flat/weak per-pulsar priors sampled jointly
(the field standard — NANOGrav fixes white noise only and samples red noise jointly via PTMCMC),
or a hierarchical population prior learned from the array itself rather than pre-committed from
single-pulsar fits. Both return issue #115 (joint noise+GW formulation) to the critical path.

Worth re-testing rather than assuming: the T3.5 verdict that joint sampling is *unsamplable*
predates the ridge parameterization that fixed one of its two named pathologies, was at ~142-D
rather than 68-D, and — the part that matters most — **wide priors cost nothing in dimension**.
Flat and empirical per-pulsar priors sample the same 68 parameters at 33 pulsars; the empirical
scheme narrows priors, it does not reduce dimensionality.

The acceptance gate in `sgwb/model-selection` also needs re-pointing: from 2b (a published
non-detection, unreachable by anyone) to 1b, with a positive control made a standing requirement,
since the gate as written can be passed by an uninformative posterior.

## 2026-09-01 — Correlation-path evidence machinery; MDC2 HD-vs-CURN lnB = 0.175 (gate FAILS)

**Goal.** Replan the route to an SGWB detection (#111) into an executable plan, then execute
its critical path: replace the learned harmonic mean with an evidence estimator that
survives at array scale, and get a calibrated HD-vs-CURN Bayes factor on MDC2 dataset 2b.

**What was tried.** Planning first: the roadmap was re-cut as the OpenSpec change
`openspec/changes/sgwb-detection-route`, on the judgement that #111's flow was overtaken by
its own results — LHM was known broken at 68-D, M2's core question was already half-answered
by T2.4, and M1->M3 was a single leap from 33 mock to 68 real pulsars. The change adds an
estimator bake-off, an empirical null calibration, an intermediate NG15 subset stage, and
demotes M2 from blocking gate to parallel systematic.

Execution then took the whole critical path. Both hypotheses were embedded in one model by
interpolating the ORF, `C(eps) = (1-eps)*I + eps*C_HD`
(`gravitational_waves.correlation_path`, config `orf_path` in `[PriorModel]`), so CURN and HD
became two points of a single posterior. Two estimators were built over it: generalised
Savage-Dickey on the endpoint density ratio (one run) and path sampling over a fixed-eps
ladder (five runs). Both were validated against a shared analytic problem
(`ln Z = a*eps^3`, so lnB = a exactly) before touching real data, and both were given
reliability gates that refuse rather than report.

Supporting work that the campaign needed: masks ported into the marginalized Kalman filter
(the union-grid fallback to the sequential path was silently costing 5.4x on exactly the runs
that matter); NUTS checkpoint/resume; the sky-scramble null generator and warm starts; and
the matched power-law/OU injection pair at the MDC2 geometry for the kernel systematic.

Six A100 runs on MDC2 Stage C: five ladder rungs at eps = 0, 0.25, 0.5, 0.75, 1.0 (~5h40m
each) and one eps-sampled run (9h47m).

**What was learned.** **lnB(HD/CURN) = 0.1754 +/- 0.0171**, reliable on every diagnostic
(Romberg residual 0.0000 against a 0.1 ceiling, min integrand ESS 279). Odds 1.19:1. That
**fails the change's own lnB >= 3 MDC2 gate**, which per `sgwb/array-analysis-procedure`
blocks M3 until diagnosed.

The diagnosis is that the amplitude itself is only marginally detected: at the pure-HD rung
the pivot log-PSD is -6.714 with 16-84% [-9.837, -6.083], and **27% of the posterior lies
below -9, i.e. GW-negligible**. Amplitude lives in common auto-power that CURN reproduces
exactly; HD-vs-CURN rests only on the weaker cross-correlations. So 0.175 is arithmetically
right given the posterior, and the estimators are not at fault. This also reframes M1's
"truth gate PASS at -0.35 sigma" as a weak statement — coverage with a +/-1.76 dex error bar.

Sampling was excellent throughout: **0% divergences in all six runs**, max r_hat 1.02, all
four chains tracking together. The ridge basis plus the correlation path sample cleanly at
69-D, in sharp contrast to the direct-basis Stage B/C runs (r_hat 1.5-2.3, one chain parked
at high amplitude in every case).

Estimator A failed in a way that was not predicted. The design expected eps to pile against 1
on a signal-bearing dataset, emptying the CURN endpoint and tripping `endpoint_occupancy`.
Instead the **eps posterior came out essentially uniform** (mean 0.512, both endpoints
populated at ~5%), and A failed on fold agreement — it cannot resolve a quantity of size 0.1
to better than ~0.3. The near-uniform eps posterior is the finding in its most direct form:
the array carries almost no information about how HD-like the correlation is.

Four defects surfaced, three of them mine and one pre-existing and serious:

1. **The masked likelihood was wrong**, in the sequential mask path from PR #113. Absent
   observations get a unit-variance placeholder, but the PD jitter was scaled as
   `1e-9 * trace(S)/n` — so the placeholders, not the data, set the jitter, inflating it
   ~1e12x against ~1e-12 innovation variances. MDC2 at 41.6% occupancy: marginal-vs-sequential
   agreement went 7e-4 -> 2.3e-6; the offset from masking one pulsar out went -65.50 ->
   -11.0273, which is exactly the predicted -0.5*n*ln(2pi). Unmasked results and both goldens
   bit-for-bit unchanged.
2. Savage-Dickey at Silverman's bandwidth is biased low by ~0.16 nats (over-smoothing flattens
   the endpoint ratio); h->0 extrapolation cuts it ~4x.
3. My first discretisation diagnostic for path sampling was **vacuous**: on a uniform grid
   Simpson *is* the Richardson extrapolation of the trapezoid rule, so their difference is
   identically zero. Replaced with a genuine Romberg estimate.
4. `evaluate_integrand` vmapped every draw at once, so peak memory scaled with run length —
   200 draws worked, 400 was OOM-killed, and the 4000-draw posteriors would never have fitted.

**Decisions / dead ends.** **Path sampling frozen as the production estimator**; Savage-Dickey
kept as a cheap one-run first look. Worth recording that the pre-committed bake-off rule ("if
A and B agree within combined uncertainties, freeze A with B as audit") was **underspecified
and did not decide this case**: it assumed both estimators would be reliable and never
anticipated A agreeing on the value (0.105 +/- 0.095, 0.73 sigma from B) while refusing to
certify it. Freezing A would have adopted an estimator that declines to report in exactly the
regime the project is in, so B was frozen on the rule's intent rather than its letter.

**Product-space / hypermodel sampling was rejected**, despite being the shortlisted
PTA-favourite and the name in M1's task M1.6. The classic Carlin-Chib construction samples a
discrete model index, which NUTS cannot do, and its pseudo-priors need per-parameter tuning at
68-D — the exact regime where LHM already failed. Do not revisit it.

**LHM is not merely broken at high-D, it is biased high.** Its uncalibrated matched-shrinkage
range on this same Stage C pair was 1.8 to 8.6 against a calibrated 0.175 — an order of
magnitude, in the direction of a spurious detection. It now refuses with named diagnostics
instead of returning `nan`. The 6-psr NG15 lnB = +2.1 from T3.4 (2026-07-12) was 18-D and
passed its diagnostics, but has never been cross-checked against path sampling; it should be
re-derived on the correlation path before being quoted.

A guard I had invented — rejecting all-zero-mask pulsars outright — was removed as
contradicting the spec, and survives scoped to `diffuse` mode only, where Lambda = A really is
singular. The OU corner for the injection pair was moved from 10^-8.5 to 10^-9.0: over a 15 yr
baseline the former sits only ~4x below the lowest sampled frequency, leaving a 0.024 dex
imprint of the corner placement on a measurement meant to isolate spectral shape.

**Open threads.** The question blocking M3: **is the marginal amplitude intrinsic to MDC2 2b
at 33 pulsars, or is the two-stage empirical-prior noise treatment absorbing the common signal
into per-pulsar red noise?** Single-pulsar posteriors are known to be overconfident for exactly
this reason, which is why `empirical_prior_inflation = 2.0` exists — and whether 2.0 is enough
has never been tested. Three diagnostics, cheapest first: (1) a literature check for published
MDC2 detection statistics, since MDC2 is a public challenge and a quoted number would settle
"is it us or the data" for the cost of a reading session; (2) an inflation sweep at 1/2/4 on
the eps = 0 and 1 rungs; (3) a louder-injection scaling test using the pair built for task 5.1.

If all three say "machinery fine, data quiet", the remaining decision is a scope one: whether
M3's claim rests on amplitude plus a scramble-calibrated significance rather than a decisive
Bayes factor, which would mean rewriting the acceptance gate in `sgwb/model-selection`.

Also untested at scale: the masked marginal filter (the 68-pulsar benchmark needs M3's
feathers), the scramble generator, and the whole null-calibration campaign.

## 2026-07-18 — T3.5: full-68 NUTS ruled unsamplable; strategic pivot (full-array SGWB is a stepping stone)

**Goal.** Fire the final full-68 convergence lever — keep the dense GW block, raise
`target_accept_prob` 0.95→0.99 to suppress the 39% divergences from the previous run — and, per a
pre-committed decision rule, either launch production if it converged or stop the full-array grind
if it didn't. Framed by a pulse-check at the top of the session: the user reaffirmed that the
full-array SGWB detection is a *stepping stone*, not the destination.

**What was tried.** Edited `configs/ng15_config_full_qlblock.ini` (`target_accept_prob = 0.99`,
dense block retained), submitted job 14360470 (4×A100, 500+500, `max_tree_depth=7`). It ran clean
to COMPLETED in 22.5 h (94% of the 24 h walltime — brushed the cap as predicted but finished).
Iteration speed stayed in the depth-7 band (55–78 s/it), so the depth-10 trajectory-stall risk did
not recur. On completion read `numpyro_diagnostics/mcmc_diagnostics.txt` and computed per-chain
stats directly from the `.nc`.

**What was learned.** The 0.99 lever traded one pathology for a worse one. Divergences fell
**39% → 1.8%** — but the chains **froze**: every parameter's within-chain sd = 0 (e.g. `log10_ha`
per-chain means [−13.09, −12.84, −13.13, −12.65] with sd = [0,0,0,0]), r̂ ≈ **5.9e15**, ESS ≈ **4**
uniformly across all 352 params. Diagnosis: pushing `target_accept` to 0.99 on this ill-conditioned
geometry drove NUTS's dual-averaging step size toward zero, so nearly every proposal was a no-op —
the sampler stopped moving, which trivially suppresses divergences (a frozen chain can't diverge).
This is step-size collapse, not "needs more samples."

**Decisions / dead ends.** **Full-joint NUTS is now ruled UNSAMPLABLE on the 68-pulsar geometry.**
Three levers triangulate it: diagonal mass → ridge (r̂≈18); dense block @0.95 → 39% divergences
(curvature overshoot); dense block @0.99 → frozen chains (step-size collapse). Low accept →
divergences; high accept → no mixing; **no `target_accept` threads the needle** at ~142-D with the
h_a↔γ_a ridge + short-baseline hierarchical funnel. Fixing it would need a *different formulation*
(marginalize per-pulsar red noise à la enterprise, or a different sampler) — real research work.
Per the stepping-stone framing, that is not worth it: the 6-psr amplitude (T3.3) + 6-psr HD-vs-CURN
lnB=+2.1 (T3.4) already validate that Argus recovers the signal, and this also drops the
evidence-at-scale problem (Savage-Dickey/product-space) off the critical path.

**Open threads.** One decision deferred to the user: (a) run a converged long-baseline subset
(~30–40 psr ≥8 yr, ~1 day) as a stronger validation before pivoting, vs. (b) declare validation
done now on the 6-psr results. Either way the next real direction is the *differentiator* — joint
CW+SGWB, non-stationarity, or online/real-time inference — where the state-space formulation is the
actual nugget. Session closed by writing up the branch for a PR (honest framing: validated pipeline
+ two real-data results + a documented full-array sampling limitation).

## 2026-07-16 — T3.5: dense-mass GW block vs the h_a↔γ_a ridge (PARTIAL — linear fix works, curvature/funnel remains)

**Goal.** Fix the full-array (68-pulsar) NG15 SGWB convergence failure — the quick-look run's
`log10_ha↔log10_gamma_a` ridge left r̂≈18.6, min ESS≈4 — *before* committing ~3 days of 4×A100,
by decorrelating the GW corner with a per-block dense mass matrix (the notes' "try first" lever).

**What was tried.**
1. Wrote `scripts/diagnose_gw_ridge.py` (read-only) on the existing quick-look `.nc`: confirmed one
   outlier chain (chain 1 at `log10_ha` −12.65 vs −13.41), a **clean linear ridge** (corr +0.75),
   and that every high-r̂ `log10_σp` followed that same chain (fraction 1.00) → one problem.
2. Added a `dense_mass_blocks` config key parsed in `bayesian_inference.setup_nuts_kernel`
   (list-of-tuples → NumPyro per-block dense mass; boolean `dense_mass` still works). 7 tests pass
   incl. golden likelihood 63618.93 intact. A tiny CPU probe confirmed NumPyro accepts
   `dense_mass=[('log10_ha_prime','log10_gamma_a_prime')]` end-to-end on the real model.
3. Ran the convergence check (job 14302678, `ng15_full_qlblock`, 4×A100, 500+500, 18.7 h).

**What was learned.** The dense block did exactly its job on the *linear* problem: corr **+0.75 →
+0.14**, `log10_ha` r̂ **9.8 → 1.9**, ESS **4 → 44**, max r̂ **18.6 → 2.3**. **But divergences
EXPLODED 3% → 39%** (777/2000), concentrated in **one stuck chain (chain 1: 482/500 = 96%
divergent**; others 67/43/185). Divergence-location analysis (`scratchpad/divloc.py`) showed the
residual tracks **curvature + a mild hierarchical funnel** (weak signatures in `log10_ratio_std`
low-end / `log10_gamma_p_std` high-end), NOT linear correlation. Whitening the ridge let NUTS take
bigger steps that overshoot the *curved* OU band-amplitude/shape degeneracy → the divergence blow-up.

**Decisions / dead ends.** **A hand-rolled linear rotation reparam is now RULED OUT** — it is
mathematically equivalent to the dense block just run, so it would reproduce the same 39%
divergences. The linear fix is exhausted; the remainder is genuinely nonlinear/curvature + funnel.

**Open threads.** Next lever (not started): cheapest = keep the block + raise `target_accept_prob`
0.95 → 0.99 (config-only, attacks curvature/funnel divergences directly). Principled = a *nonlinear*
GW reparam to (band-amplitude, shape) coords in `sample_gw_parameters`. Pragmatic hedge =
long-baseline subset (~30–40 psr ≥8 yr) — the funnel/stuck chain likely lives in the short-baseline
pulsars; smaller nx, ~1 day. All code changes uncommitted on `t3.5-full-array` (worktree).

## 2026-07-12 — T3.4: HD-vs-CURN Bayes factor (PASS — lnB=+2.1, method-proving, not a detection)

**Goal.** Execute Stage-3 T3.4: get the Bayes factor between HD (Hellings-Downs
correlated SGWB) and CURN (common uncorrelated red noise, identity ORF) on the real
6-pulsar NG15 subset, by reusing the NUTS posteriors (nested sampling stays parked).

**What was tried.** Built a self-contained learned-harmonic-mean (LHM) logZ estimator
(`scripts/logz_lhm.py`, CPU-only, arviz/numpy/scipy — deliberately no `harmonic`
dependency to avoid the pinned-jax 0.4.38 fragility). A pre-planning Explore + Plan pass
surfaced the enabling discovery: the `.nc` files already store the per-draw
`log_likelihood` group *and* the unit-Gaussian latent sites (`*_prime`/`*_raw`), and NUTS
shares the same `numpyro_model` as the blackjax NS engine — so logZ is pure post-processing
in the latent space and directly comparable to the NS anchor, with no Kalman re-eval.
Target φ = shrunk full-covariance Gaussian on a train fold, estimate on a disjoint test
fold, shrinkage sweep + 2-fold swap as reliability probes. For the CURN run, `run_curn.py`
monkeypatches the data loader to replace `data["hd_correlation"]` with the identity at
runtime (no library edit; verified HD diagonal = 1, so identity is the correct CURN).
Launched CURN as a 4×A100 SLURM job cloned from the T3.3 production script.

**What was learned.**
- **Both validation gates passed.** GATE: LHM reproduced the trusted 2-D MDC2 NS anchor
  63780.97±0.16 → got 63781.09±0.02 (Δ+0.11, within 3σ), flat shrinkage plateau. Route-B
  correctness check (needed because the 2-D anchor can't exercise the 18-D extraction):
  reconstructed `log_density` matched `logprior+loglik` to <5e-7 across all 4 chains.
- **Result: HD favoured, lnB = +2.1 ± 0.1** (odds ≈8:1, Kass–Raftery "positive", NOT
  decisive). At the posterior median HD also fits +4.3 nat better than CURN. CURN converged
  cleanly (r_hat 1.002, 0.03% div) and recovers log10_ha=-13.99±0.74 — broader/lower than
  HD's -13.40±0.20, sensible since without cross-correlations more power goes to per-pulsar
  noise.
- **The matched-shrinkage trick is what makes lnB trustworthy.** Per-model 18-D LHM has low
  importance-sampling ESS (~4%, vs ~90% at 2-D — the dimensionality curse showing up early).
  But 16 of 18 dims (red-noise + hierarchical) are shared between HD and CURN, so at *matched*
  shrinkage the difficulty cancels: lnB is stable across s=0.6–0.9 (2.16, 2.24, 2.10, 1.92)
  and ~2.5× tighter than either absolute logZ. Upgraded `logz_lhm.py --compare-to` to report
  lnB from the matched-shrinkage plateau and auto-exclude degenerate low-shrink values.

**Decisions / dead ends.** Scope fixed to HD-vs-CURN only (CURN-vs-noise deferred). The TI
fallback was not needed (gate passed). Confirmed the "identity ORF" is physically the correct
CURN (not just a convenient stand-in) because the HD self-correlation is exactly 1. An early
dry-likelihood check misleadingly showed HD==CURN — that was because the test noise params sat
in a GW-negligible regime (LL≈-1340); at the real posterior median (LL≈+6490) the ORF matters
(+4.3 nat), confirming the override is live.

**Open threads.** The evidence estimator will not survive the jump to the full array (~150-D):
LHM's shrunk-Gaussian target can't contain that posterior (ESS already cratering 2D→18D).
Tom flagged Savage-Dickey as the PTA-recommended route; discussed that SD sidesteps the
evidence integral (high-D-friendly) but needs *nested* models — HD-vs-CURN would need a
reparameterized ORF (Γ=(1-ε)I+εΓ_HD, SD at ε=0), while CURN-vs-noise is a free SD from the
existing posterior. Product-space / hypermodel sampling is the non-nested alternative. To be
worked out in detail as its own task before/alongside T3.5.

## 2026-07-11 — T3.3: real-data NG15 SGWB subset run (PASS — amplitude recovered, not a detection)

**Goal.** Execute Stage-3 T3.3: run the committed production config on the REAL epoch-aligned
NG15 6-pulsar subset and verify convergence + amplitude recovery against the published SGWB.

**What was tried.** T3.3 was pure execution — T3.1 (config) and T3.2 (SLURM script) were already
committed. Pre-flight (6 aligned feathers present, milan-gpu up, `sbatch --test-only` schedules),
then submitted `slurm_scripts/ng15_production_run.sh` (job 14108726, 4×A100). Queued ~behind a
higher-priority 6-node job; ran on gina14 once a slot backfilled. Monitored via a persistent
squeue/log monitor; env pre-flight confirmed the load-bearing bits — `argus.model` resolves to
the worktree checkout and the q11 fix is live (`uses γ**2: True`), 4 CUDA devices. While it ran,
built the verification tooling: extended `scripts/compare_ou_recovery.py` with a `--published`
mode (the real run has no injection-truth sidecar, so it band-references the recovered OU
amplitude against the published NG15 power law instead — computes T_span from the feathers,
reports bias/σ + HDI overlap at f=1/(5yr) and 1/yr vs BOTH refs: fixed γ=13/3 log10_A=-14.6 and
free-γ 3.2 log10_A=-14.19).

**What was learned.** Run completed in 70m49s (GPU 85.6% avg). Convergence was *better* than the
T2.4 hi-res confirm: max r_hat 1.003, log10_ha ESS 2434, only **4 divergences/8000 (0.05%)** vs
~50 at confirm — target_accept=0.95 did its job. Recovered `log10_ha = -13.40 ± 0.20`, tight,
off both prior edges (2.4 dex clear of the -11 top); log10_gamma_a = -7.73, not railed. Band
amplitude is consistent with the fixed-γ=13/3 published SGWB to <1σ at both pivots (-0.09σ at
1/yr — essentially exact; -0.86σ at 1/(5yr)); log10_ha brackets the T2.4-mapped published -13.5
to ~0.5σ. Bonus consistency check: the fixed-γ=13/3 published PSD at 1/(5yr) (-5.747) equals the
Stage-2 injection's `log10_psd_injected` — the injection was at the same SMBHB amplitude, so the
comparison sits on validated footing. Corner plot rendered fine (the old low-dim
`utils.corner_plot` "range not valid" bug did not bite this run).

**Decisions / dead ends.** Framed the result honestly (via scientific-critical-thinking): this is
**amplitude recovery / end-to-end method validation on real data, NOT a detection.** The run
*fixed* HD in the model rather than testing it, computed no HD-vs-CURN or signal-vs-noise Bayes
factor, and 6 pulsars (15 pairs) is far short of NANOGrav's 67 (2211 pairs). A well-constrained
off-rails amplitude posterior under an assumed HD model ≠ evidence for the quadrupolar
correlation. The strict 94%-HDI-overlap flag reads False at 1/(5yr) only because the log-PSD core
is tight (published value 0.055 dex outside a narrow HDI) — a sub-σ miss, reported as such.

**Open threads.** T3.4 (HD-vs-CURN contrast) is the actual detection test — rerun with
`data["hd_correlation"]` overridden to identity (diagnostic-script override, no library edit),
Bayes factor via NUTS + posterior-reuse (learned harmonic mean first, validated against the MDC2
anchor logZ=63780; NS parked). Honesty flag stands: a decisive HD factor likely needs the full
array (T3.5); on 6 pulsars expect a weak factor / upper limit. Picking up T3.4 next session.

## 2026-07-10 — T2.6: blackjax nested-sampling GWB evidence engine (PASS)

**Goal.** Build the kill-gated T2.6 spike — a JAX-native nested sampler behind the
`run_nested_sampling` GWB stub — to get Bayesian evidence (logZ) and decide whether it can
unlock the HD-vs-CURN Bayes factor (T3.4). Was NUTS-only ⇒ no evidence ⇒ "RISK B" ceiling.

**What was tried.** Resolved deps first: `blackjax.nss` (nested slice sampling, Yallup et al.
2026) is absent from the PyPI wheels (1.4/1.5) but present in blackjax-devs `main`. Installed
`blackjax 1.6.dev --no-deps` into the `Argus` env, keeping jax pinned at 0.4.38 — the `jax>=0.9`
requirement is only for other blackjax modules; the NS code uses long-stable APIs. One shim needed
(`jax.shard_map = jax.experimental.shard_map.shard_map`) because the blackjax package `__init__`
(via `eca.py`) imports the top-level `jax.shard_map` promoted only in jax≥0.5. Argus imports
blackjax nowhere else ⇒ zero blast radius. Implemented `run_blackjax_nested_sampling` +
`_blackjax_ns_evidence` + `_import_blackjax_ns` in `bayesian_inference.py`, dispatched via
`sampler=blackjax` in `workflow.py`. Key simplification: every free `numpyro.sample` site in the
GWB model is `Normal(0,1)` (physical params are `deterministic` transforms), so the NS prior is an
isotropic unit Gaussian — Jacobian-free — and the likelihood is `numpyro.log_density(model) −
unit_normal_logprior`, reusing the model with no transform re-implementation. Validated in three
gates: analytic Gaussian logZ (d=2,5,15); then the GWB likelihood on GPU (A100) — the venue, since
the joint 32-pulsar Kalman likelihood is ~5 s/eval on CPU but 0.075 s on GPU.

**What was learned.** All three gates pass. On MDC2 dataset_2b (noise fixed → 2 free GW params,
which has a NUTS baseline) the NS posterior reproduces NUTS *exactly* — log10_ha −12.880±0.050 vs
−12.881±0.046, log10_gamma_a −8.106±0.131 vs −8.081±0.125 — and returns logZ=63781±0.2 (NUTS gives
none). Three real issues surfaced only by running it: (1) a numerical pathology — free slice
exploration reaches a latent-tail region where the Kalman innovation covariance is near-singular,
giving a spurious ~2.2e6 log-likelihood that a 33×33 grid probe localised to |z|=6.5 (outside a 6σ
box); fixed with a bounded 6σ latent prior (evidence unchanged, ~2e-9/dim mass loss) + non-finite
guard. (2) The termination guard `i > n_live` forced ≥500 steps under batch deletion (bug); fixed
to `i > 1`. (3) Posterior extraction OOM'd the 80 GB A100 (~106 GB) because `to_physical` traces
the full model (runs the likelihood) and `jax.vmap` over thousands of draws materialised all
intermediates; fixed with sequential `jax.lax.map`. Confirmed from source that `blackjax.nss` is
vectorised — the inner slice kernel is `jax.vmap`-ed over `num_delete` particles
(`blackjax/ns/from_mcmc.py:108`), so the GPU-batch width *is* `num_delete`: `num_delete=1` ran
serial (>2 h, unfinished), `num_delete=25` hit 95% GPU util.

**Decisions / dead ends.** Env: installed into the shared `Argus` env in-place (user's call) but
`--no-deps` so nothing cascaded; the feared jax 0.10 upgrade was avoided entirely. Validation
target: had to substitute MDC2 for the task's preferred OU-injected synthetic — the OU feathers are
gitignored and unrecoverable (no raw feathers anywhere; the ingest step needs `enterprise` and
isn't a committed workflow script). MDC2 gives an exact NUTS cross-check, so the substitution is
sound. The 2-D MDC2 problem is *not* representative of cost on the real ~15–20-D hierarchical model.

**Open threads.** (1) NS cost scaling with dimension D, N_pulsars, and (num_live, num_delete,
num_inner_steps) — flagged by Tom as required before committing NS to T3.4; slice-NS scales worse
with D than gradient NUTS. (2) `utils.corner_plot` errors on 2-param GWB posteriors ("range not
valid") — the workflow's built-in per-run corner plot failed, worked around by plotting from the
saved `.nc`. (3) Timing: NS ~23 min sampling / ~27 min total vs NUTS ~5/~13 on the 2-D MDC2 problem
at num_delete=25 (not cost-tuned) — widening num_delete is the lever.

## 2026-07-08 — SGWB injector (T2.1), a get_Q_block bug, and MDC2 GPU re-validation (T0.1)

**Goal.** Build the Stage-2 GWB injector (`workflows/ng15_sgwb_demo`, T2.1): inject a
synthetic HD-correlated SGWB into the epoch-aligned NG15 feathers to de-risk the central
question — can Argus's single-corner OU recovery absorb a true power-law GWB without biasing
the amplitude?

**What was tried.** Designed `scripts/inject_powerlaw_gwb.py` (CPU, numpy-only) with two
modes: `powerlaw` (true `f^-13/3` via a frequency-domain Fourier-sum GP, enterprise PSD
convention) and `ou` (forward-sim of Argus's own OU generative model as the self-consistent
control). Both replace residuals with pure-synthetic signal on the real geometry, keep all
other feather fields, add fixed-value white noise, and record injected truth (PSD at the
Fourier freqs + pivot amplitudes) for a shape-agnostic comparison. Framing agreed with the
user first: neither power-law nor OU is "the truth"; a PTA only constrains ~1 decade of
frequency, so the robust observable is the band-referenced amplitude, not the spectral index.

Building the OU control exposed a bug: its residuals came out ~500× larger than the
power-law injection (75–294 µs vs 200–520 ns). Traced to `python/argus/model.py`
`get_Q_block`: the integrated-OU **position** process-noise `q11` was divided by `γ**3`
instead of `γ**2`, inflating it by exactly `1/γ` (~1e9 at PTA `γ~1e-9`). Confirmed against the
exact integral `∫₀^dt[(1-e^{-γτ})/γ]²dτ` three ways (series, quadrature, `dt³/3` limit);
`q12`/`q22` were correct. Fixed on an isolated branch `fix-qblock-q11-normalization` (PR #101
to `main`), merged into `ng15-sgwb-demo`; added regression tests and bumped the MDC2 golden
log-likelihood (55963.86→63618.93). With the corrected `q_block`, the OU control naturally
matched the power-law RMS at the default `log10_ha=-14.35`.

Then re-validated on GPU (T0.1): a lite MDC2 GWB+HD+NUTS run (only `log10_ha`/`log10_gamma_a`
sampled; red+white noise fixed). Took four SLURM submissions to get a valid run.

**What was learned.** The fix is confirmed on GPU: likelihood 63618.81, 0 divergences,
`r_hat` 1.00–1.01, robust interior posterior `log10_ha≈-12.88`, `log10_gamma_a≈-8.08` (narrow
and widened priors agree → genuine mode, not a runaway). Crucially, the recovered amplitude
shifted from the buggy run's −15.5 to −12.88 because the fix changes the `ha`→residual-amplitude
scaling: r-noise is now `∝ ha²·γa` (was `∝ ha²`, `γa` cancelled). This is exactly the
`(ha,γa)`↔physical-amplitude mapping the PLAN said Stage 2 must establish — the bug had been
corrupting it. Consequence: all Stage-2/3 `log10_ha` priors must re-centre to ~−12…−13.

**Decisions / dead ends.** (1) First SLURM job failed instantly (0% resource, 63 s) — `set -e`
aborts on the benign non-zero return from `~/.bashrc`/conda-init before any output; removed it
(existing example scripts omit it too). (2) `milan-gpu` briefly flapped `PartitionDown`; a
`--partition=milan-c` override was silently ignored (site GPU-routing forces `milan-gpu`), but
it came back up. (3) The first "COMPLETED" run was a FALSE PASS: it printed the *old* likelihood
55963.87 because `argus` is pip-installed **editable** pointing at the main checkout
`/fred/oz022/tkimpson/Argus` (no fix), and `run_analysis.py` only `sys.path.append`s the repo
`python/` dir — the append loses to the editable install. So GPU runs silently ignore
treehouse-worktree edits. Worked around with `export PYTHONPATH=<worktree>/python` (prepends) +
a log line proving `argus.model.__file__` and the q11 divisor. This contradicts PLAN §3's
"Argus is not pip-installed" claim (to be corrected). The clean long-term fix is merging PR #101
so the editable target serves the fix.

**Open threads.** PR #101 awaiting merge. Next task T2.2 (lite injection-recovery config →
`data/inject_powerlaw`/`data/inject_ou`) needs the re-centred `log10_ha` prior and, until #101
merges, the PYTHONPATH hack in its SLURM script. Then T2.3/T2.4 are the actual OU-vs-power-law
decision gate. The injector's red-noise mode is built but off by default (needs per-pulsar
γp/σp, not in `ng15_psr_noise.json`).

## 2026-06-09 — /simplify pass on the CW inference PR (quality only, behavior-preserving)

**Goal.** Reduce duplication/complexity in the continuous-waves branch's CW additions
(~2.5k lines across `python/argus/`) without changing numerical results, inference, or speed.

**What was tried.** Ran a 4-angle review (reuse / simplification / efficiency / altitude) over
`git diff main...HEAD`, verified every finding against the live source, then applied only the
safe, behavior-preserving ones. Built a strict equivalence harness that captured 21 reference
arrays before any edit (both `compute_cw_signal_single_pulsar` variants × 3 branches, all
numpyro sample-site values from a seeded `Predictive` draw, and the jaxns CW prior-name order
obtained by manually driving the generator and intercepting `yield`ed `Prior.name`s).

Changes applied: (1) collapsed the CW scalar reparameterize-or-fix block — copy-pasted 3× in
`parameter_sampling.py` (numpyro `sample_cw_parameters`, jaxns `build_jaxns_cw_prior_model`,
and the key list in `count_free_parameters`) — into one module-level `CW_SCALAR_PARAMS` spec +
a `_sample_cw_scalar_numpyro` helper; removed a dead `import math`. (2) Extracted shared
`_cw_earth_term` from the two CW waveform functions in `gravitational_waves.py`. (3) Deleted the
dead SMC / replica-exchange diagnostics block in `workflow.py` (modules removed in c553794;
`smc_results`/`re_results` never assigned). (4) Minor: `KPC_TO_SECONDS` → module constant,
hoisted two in-`@jax.jit`-body imports, deduped `is_cw` in `utils.py`.

**What was learned.** Equivalence held exactly (21/21 arrays at rtol=1e-12, atol=0); full test
suite 227 passed (CW subset 62). Warm-jit A/B microbenchmark of the waveform functions:
before 259.8/255.3 µs, after 259.3/264.0 µs per call — within ±2-3% run-to-run noise, i.e. no
hot-path cost (jit inlines the helper to the same XLA graph).

**Decisions / dead ends.** Deliberately shipped **none** of the efficiency-agent's hot-path
rewrites. Precomputing polarization tensors is a no-op (XLA LICM already hoists the
loop-invariant out of the antenna vmap). Precomputing `n_hat`/`geometric_factors` at init is
impossible — they depend on `alpha_gw`/`delta_gw`, which are *sampled*, so they change every
likelihood call (the efficiency agent's premise was wrong). `R_scalars` masking and
`pulsar_direction` precompute are immeasurable against the per-pulsar Kalman core that
dominates `_cw_likelihood`. Doing nothing there is what guarantees "as fast or faster." Larger
altitude ideas (a `KalmanFilter`/`Likelihood` base class, a `PriorSpecification` dataclass)
were left out as out-of-scope architecture.

**Open threads.** Pre-existing working-tree edits to `test/conftest.py` and
`test/test_data_loader.py` were present at session start and are unrelated to this pass. PR on
`continuous-waves` not yet merged to main.

## 2026-06-02 — Validated the Argus CW likelihood; f_gw grid recovers the injection

**Goal.** Settle whether the Argus Kalman-filter CW likelihood agrees with the standard
PTA tool (enterprise) on IPTA MDC2 dataset_3b, then attack the pulsar-term f_gw
multimodality with a fixed-f_gw grid search — as a step toward running on real data.

**What was tried.**
1. Built a "Level-1" agreement gate (`workflows/cw_shared/level1_likelihood_agreement.py`):
   sweep each of the 7 CW params through the injection in both codes (Argus earth-term vs a
   local fixed-noise earth-term enterprise PTA) and compare normalized 1-D profile shapes.
2. The gate appeared to show Argus failing (shallow profiles, peaks off injection) while
   enterprise peaked at injection. Treated as a bug and ran systematic debugging.
3. Ruled out hypotheses one at a time: (a) my flat default noise — refuted, the existing
   Level-3 NUTS posterior misses the injection identically and fit sigma_p->~1e-18;
   (b) red-noise modelling — refuted by `diag_noise_hypothesis.py`: enterprise with red
   noise OFF still recovers the injection; (c) waveform amplitude — verified correct
   (Argus CW signal RMS ~0.45us, matches analytic h0/(2*Omega) x antenna patterns).
4. Looked at scales: data residual RMS ~10us, white noise ~4.6us, CW signal ~0.45us ->
   matched-filter SNR ~7. Argus profile depth (~30) matched that; my enterprise profiling
   depth (~7000) was ~100x too confident. Checked the official Level-2 PTMCMC posteriors:
   BOTH Argus and enterprise detect, nail log10_f_gw, and land on the SAME biased sky mode
   (~alpha=1.46), missing the injection together.
5. Wrote a controlled injection test (`workflows/cw_shared/controlled_injection_test.py`):
   inject a loud known CW (SNR~50) into clean white-noise residuals on the real geometry,
   same residuals to both codes, check peak recovery + detection statistic vs SNR^2/2.
6. Built and ran the f_gw grid (`workflows/cw_level4b_fgw_grid/`): 40 fixed-f_gw,
   pulsar-term, phase-reparam NUTS runs on A100s (SLURM array 12746776), then aggregated
   into a max-logL profile + detection statistics.

**What was learned.**
- **Argus's CW likelihood is correct and correctly normalized.** In the controlled test it
  recovers all 7 params essentially exactly and gives a detection statistic = 0.95 x the
  theoretical SNR^2/2 (the 5% is timing-model marginalization). The Kalman-filter likelihood
  is sound.
- The MDC2 "failure" is **real-data hardness, not a bug**: marginal SNR (~7) + injected
  power-law red noise + genuine multimodality of single-source CW sky/incl/psi localization.
  Both official codes agree with each other and miss the injection together.
- **The f_gw grid works**: the max-logL profile shows a sharp clean peak at the injection
  (peak at log10_f=-8.28 vs injection -8.215), ~80-120 logL above a flat baseline, with
  divergences lowest at the peak and high off-peak (sampler thrashes at wrong f).

**Decisions / dead ends.**
- The Level-1 1-D-profile gate is the WRONG validation for a multimodal likelihood: sweeping
  through the injection only tests whether the injection is a *local* mode, missing deeper
  modes. Superseded by the controlled injection test as the validation of record.
- My enterprise comparison harness (fixed-noise white-only PTA + overriding `psr._residuals`)
  is UNRELIABLE — in the controlled test it gave a *negative* detection statistic
  (impossible), because overriding residuals leaves enterprise's internal caching/design
  matrix inconsistent. Do not trust it; the trustworthy enterprise reference is the official
  Level-2 PTMCMC run on real data.
- The per-point Savage-Dickey BF in the grid aggregator is confounded by pulsar-term chi-phase
  overfitting (reads inf at low f). Use the max-logL profile as the detection signal.
- Grid index 15 (-8.231, the exact-injection point) timed out twice (slowest geometry) but is
  bracketed by 14 and 16, so the peak is fully resolved; not worth backfilling.
- Path gotcha: grid configs live in runs/ (one level deeper than level4a's config), so the
  template's `../data` relative path failed; `generate_configs.py` now absolutises data paths.

**Open threads.**
- The sky/inclination/polarization multimodality is still unaddressed (inherent to single
  source at this SNR; the grid fixes frequency only). Would need restarts or a tempered
  angular kernel for full recovery.
- Real-data pivot (the actual goal): target NANOGrav 15yr. Prerequisites surfaced —
  ECORR/jitter (Argus white noise = (efac*err)^2 + equad^2, no jitter term), noise
  marginalization (OU process can't fit steep power-law red noise -> fix noise from
  single-pulsar runs), and the detected GWB foreground (must be modelled or it biases the CW
  search). Recommended first step: single-pulsar NANOGrav 15yr ingestion test to check the
  loader handles real ECORR/DMX before a full search.
