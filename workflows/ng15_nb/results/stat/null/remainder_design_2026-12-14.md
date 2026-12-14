# Task 3.2 design: how a simulation redraws the remainder (spec §9), 2026-12-14

Status: **decided 2026-12-14: option A** (spec §12 (d)). The simulator is in PR #142.
Evidence: `design_remainder.json`, from `stat/sim/remainder_check.py`.

## What the remainder is

`compress.compress_pulsar` whitens each cell's TOAs and projects out four things: the cell's
DMX columns, the ŝ direction and the v̂ direction. What is left is the β-only remainder
r = P⊥ z̃. The filter sees r only through A₀ = RᵀR, b₀ = Rᵀr and c₀ = rᵀr, with R = P⊥M̃.

- **c₀ cannot move G or any parameter gradient.** It enters `_marginalize_timing` only
  additively, as −½c.
- **b₀ does matter.** It meets the scalars' b in bᵀΛ⁻¹b. The compression's basis makes the
  total timing information (remainder plus scalars) the identity, and on that scale 60 of
  the 67 pulsars have a top A₀ eigenvalue above 0.1. For J0509, J0557, J1312 and J1853 it
  is at most 1e-9, so their remainders carry no timing information.
- **A₀ and the per-pulsar remainder count depend only on the design.** The remainder
  count is n_rem = n_TOA − DMX columns − scalars; it is 652,428 over the array.

## Facts checked (exact, under the compression's own model: a state linear in each cell, A1)

1. **The remainder does not see the state.** A random a_c + b_c(t − t_w) per cell was added
   to the residuals (a_c only for epoch cells), and the pulsar was recompressed. b₀ changed
   by ≤ 2.6e-15 relative and c₀ by ≤ 1.3e-16, while ŝ and v̂ shifted by a_c and b_c to
   ≤ 1.8e-9 of their noise σ.
   Checked on J1022+1001 and B1855+09 (window cells) and J1705−1903 (epoch cells).
2. **lnL does not see the timing model.** Adding Mβ (all timing and DMX columns, at about
   10× the residual rms) changed `compressed_dense_loglike` by ≤ 4.7e-11 nat. A simulation
   may therefore set β = 0.
3. **The closed forms hold.** On 1000 white-noise raw-TOA simulations per pulsar,
   recompressed with `compress_pulsar` unchanged (J1022+1001, J0406+3039, J1705−1903):
   - b₀ ~ N(0, A₀): its whitened components have mean 0, variance 0.98–1.00 (sampling
     sd 0.045), and off-diagonal terms ≤ 0.10;
   - c₀ ~ χ²_{n_rem}: mean z = −1.0, −0.3 and −0.1;
   - ŝ and v̂ have noise variance σ² (ratio 0.993–1.007);
   - b₀ and c₀ are uncorrelated with the scalars (max |corr| 0.128, 0.103 and 0.125,
     against an expected maximum over all pairs of 0.123, 0.107 and 0.141).

## Options

**A. Redraw from the design (recommended).** Simulate at θ (one probe draw) and Γ_sim
(I for CURN, Γ_HD for HD). The simulated path reads only the design arrays: obs `dt`,
`psr`, `h`, `err`, A₀ and n_rem.
1. x₀ ~ N(0, P₀), with P₀ from the library's `_initialize_dynamic_kalman_filter` at
   σa² = (h²/12)γa Γ_sim.
2. At each observation in filter order with dt > 0: x ← F(dt)x + w, w ~ N(0, Q(dt)).
   F has per-block [[1, f], [0, e]]. Q is σa² ⊗ `get_Q_block`(γa, dt) for the GW block,
   plus σp,n² `get_Q_block`(γp,n, dt) per spin block. When dt = 0 the state is held.
3. y = h·x[pulsar's 4 states] + err·ξ, with β = 0.
4. For each pulsar, A₀ = V diag(w) Vᵀ:
   - ξ_K ~ N(0, I_K);
   - b₀ = V √w ξ_K;
   - c₀ = |ξ_K|² + χ²_{n_rem − K}.
5. Score with the real filter on `inp` with `obs.y`, b₀ and c₀ replaced; `const` is
   design-only.

This is the exact density the filter computes, so 3.2's checks (i) and (ii) are
well-posed. Cost is about 1 s of CPU per simulation, against 224 s for G at 400 draws.

What A does not do: re-test A1. Within-cell curvature of the state is absent from the
simulated data by construction. A1 is covered by the parent's C1 checks, not here.

**B. Simulate raw TOAs and recompress.** Simulate the OU states and white noise plus ECORR
at all 674,683 TOAs, with the GW block jointly correlated over the union of TOA times, and
recompress all 67 pulsars. Compression takes 6.4–9.4 s per simulation, so cost does not
decide between A and B.
- B puts the compression error (A1) into the simulated data, as real data have it.
- But the filter's likelihood is then only approximately the simulated data's density. The
  mean score is zero only up to the compression error, so check (i) is no longer a clean
  test of the simulator.
- B needs a new joint OU/HD simulator at TOA level, with more code to validate.
- B could be added later as a robustness check on a handful of simulations.

## Second point: task 3.2's check (i) as written fails most of the time even for a correct simulator

Check (i) tests 136 parameters at each of 3 draws, 408 t-tests in all, each at 3 Monte Carlo
standard errors from 50 simulations. With n = 50, P(|t₄₉| > 3) ≈ 0.0042, so a correct
simulator is expected to show about 1.7 exceedances. It passes all 408 tests only about
18 % of the time (about 33 % even under Gaussian tails).

Options:
- (a) Keep the check as written, and treat a failure as a reserved block.
- (b) A family-wise threshold: |t| ≤ t₄₉ at a two-sided 1 %/408, about 4.7 SE.
- (c) Keep 3 SE, but pass if the number of exceedances is consistent with 408 × 0.0042
  (for example ≤ 5, P ≈ 0.99), and rerun any parameter that fails, with 200 simulations.

Recommendation: (b). Changing a tolerance is the user's call.
