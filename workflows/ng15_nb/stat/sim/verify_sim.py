#!/usr/bin/env python
"""Task 3.2's verify clauses for the simulator on the 67-pulsar filter (one A100).

    python workflows/ng15_nb/stat/sim/verify_sim.py

At each of 3 v3 probe draws (Phase 1's V2 draws):
(i)   50 CURN data sets simulated at that θ; the mean of ∂lnL/∂p (136 parameters, the
      filter at C = I, i.e. the model the data came from) is zero: |t| ≤ 4.7 in every
      parameter, t = mean / (sd/√50) (spec 3.2 as amended 2026-12-14: the two-sided 1 %
      family-wise bound over 408 tests). The count with |t| > 3 is reported.
(ii)  the normalised innovations of the same data sets under the filter (timing model
      removed; β = 0 in the simulation) have variance 1 within 2 %: Σ ỹ²/n_obs averaged
      over the 50. Reported also for 10 HD data sets per draw (filter at Γ_HD).
(iii) no real-data array is read: `design()` keeps only obs dt/psr/h/err and A₀, and one
      simulation from a filter whose y, b₀, c₀ are NaN is bit-identical (also tested on
      the 3-pulsar subset, `test_simulate.py`).
Writes `results/stat/null/sim_verify.json`.
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import orf_gradient as og  # noqa: E402
import simulate as sm  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

OUT = og.WF / "results/stat/null/sim_verify.json"
DRAWS = [(0, 0), (1, 50), (3, 99)]
N_SIM, N_HD, BATCH = 50, 10, 10
T_MAX, VAR_TOL = 4.7, 0.02
SEED = 20261214


def diagnostics(kf, fns, p, Y, B0, C0, worst, hd, scr0, worst_mean, n_rep=5):
    """Reported, not gated (added after check (i) failed on flat γp directions, 2026-12-14).

    - the ε-score S(θ; Γ) = Σ G (Γ − I) at the simulating θ on the CURN data sets: its
      mean is zero in exact arithmetic for Γ_HD and for a scramble (the quantity F3 uses);
    - the worst parameter's gradient under mathematically identical evaluations of lnL on
      the first `n_rep` data sets: another checkpoint segment/chunk (64/4 for 128/8), and
      the timing-model shift y → y + mβ, b₀ → b₀ + A₀β, c₀ → c₀ + 2βᵀb₀ + βᵀA₀β (lnL is
      invariant under the diffuse prior), β ~ N(0, I) in the compression's unit basis.
      If these move the gradient by about the observed mean, the offset is the filter's
      floating-point floor in that direction, not the simulator.
    """
    import union

    G = np.concatenate(
        [np.asarray(fns["G"](p[None], y, b, c)) for y, b, c in zip(Y, B0, C0)]
    )
    S = og.score(G, [hd, scr0])
    n = len(G)
    eps = {
        lab: {
            "mean": float(S[:, j].mean()),
            "sd": float(S[:, j].std(ddof=1)),
            "t": float(S[:, j].mean() / S[:, j].std(ddof=1) * np.sqrt(n)),
        }
        for j, lab in enumerate(("hd", "scramble"))
    }
    base = kf.inp
    A0 = base["accum0"][0]
    m = base["obs"]["m"]

    def lnl(q, y, b0, c0, seg, ch):
        return union.array_loglike_sparse(
            q, sm.sim_inputs(base, y, b0, c0), segment=seg, chunk=ch
        )

    g_ref = jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 128, 8)))
    g_seg = jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 64, 4)))
    v_ref = jax.jit(lambda q, y, b0, c0: lnl(q, y, b0, c0, 128, 8))
    rng = np.random.default_rng(5)
    reps = []
    for i in range(n_rep):
        y, b0, c0 = Y[i], B0[i], C0[i]
        beta = jnp.asarray(rng.standard_normal((A0.shape[0], 1)))
        y2 = y + (m @ beta)[:, 0]
        b2 = b0 + A0 @ beta
        c2 = c0 + 2.0 * (beta.T @ b0)[0, 0] + (beta.T @ A0 @ beta)[0, 0]
        a, s_, t_ = (
            float(g_ref(p, y, b0, c0)[worst]),
            float(g_seg(p, y, b0, c0)[worst]),
            float(g_ref(p, y2, b2, c2)[worst]),
        )
        reps.append(
            {
                "grad": a,
                "seg64_minus_ref": s_ - a,
                "beta_shift_minus_ref": t_ - a,
                "lnL_beta_shift_minus_ref": float(
                    v_ref(p, y2, b2, c2) - v_ref(p, y, b0, c0)
                ),
            }
        )
    return {
        "eps_score_at_sim_theta": eps,
        "worst_param_observed_mean": float(worst_mean),
        "worst_param_identical_evaluations": reps,
    }


def main():
    import common

    kf = og.build_filter()
    n_rem = sm.n_remainder(kf.names, kf.epoch_cells, kf.n_obs)
    des = sm.design(kf, n_rem)
    fns = sm.make_sim_fns(kf, des)
    P, extras = og.load_draws()
    eye = np.eye(kf.Npsr)
    hd = np.asarray(kf.inp["orf"])

    # (iii) on the full filter: NaN-poisoned data give the identical simulation
    bad = copy.copy(kf)
    A0, b0, _ = kf.inp["accum0"]
    bad.inp = dict(
        kf.inp,
        obs=dict(kf.inp["obs"], y=jnp.full_like(kf.inp["obs"]["y"], jnp.nan)),
        accum0=(A0, jnp.full_like(b0, jnp.nan), jnp.float64(jnp.nan)),
    )
    des_bad = sm.design(bad, n_rem)
    k = jax.random.PRNGKey(SEED)
    a = fns["sim"](jnp.asarray(P[0, 0]), eye, k)
    b = sm.make_sim_fns(bad, des_bad)["sim"](jnp.asarray(P[0, 0]), eye, k)
    no_data = bool(
        all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(a, b))
        and all(np.all(np.isfinite(np.asarray(u))) for u in a)
    )

    scr0 = np.asarray(
        og.load_script("sky_scrambles").build_orf(
            *og.load_script("sky_scrambles").random_sky_positions(
                kf.Npsr, np.random.default_rng(1)
            )
        )
    )
    rows = []
    for c, d in DRAWS:
        p = jnp.asarray(P[c, d])
        keys = jax.random.split(jax.random.PRNGKey(SEED + 1000 * c + d), N_SIM + N_HD)
        t0 = time.perf_counter()
        sims = [fns["sim"](p, eye, keys[i]) for i in range(N_SIM)]
        jax.block_until_ready(sims[-1])
        t_sim = (time.perf_counter() - t0) / N_SIM
        Y = jnp.stack([s[0] for s in sims])
        B0 = jnp.stack([s[1] for s in sims])
        C0 = jnp.stack([s[2] for s in sims])
        t0 = time.perf_counter()
        g = np.concatenate(
            [
                np.asarray(
                    fns["pgrad"](
                        p, Y[i : i + BATCH], B0[i : i + BATCH], C0[i : i + BATCH]
                    )
                )
                for i in range(0, N_SIM, BATCH)
            ]
        )
        t_grad = time.perf_counter() - t0
        mean, sd = g.mean(0), g.std(0, ddof=1)
        t = np.where(sd > 0, mean / np.where(sd > 0, sd, 1.0) * np.sqrt(N_SIM), 0.0)
        var = np.array([float(fns["innov_c"](p, eye, y)) for y in Y]) / kf.n_obs
        var_hd = (
            np.array(
                [
                    float(fns["innov_c"](p, hd, fns["sim"](p, hd, keys[N_SIM + i])[0]))
                    for i in range(N_HD)
                ]
            )
            / kf.n_obs
        )
        worst = int(np.argmax(np.abs(t)))
        diag = diagnostics(kf, fns, p, Y, B0, C0, worst, hd, scr0, mean[worst])
        rows.append(
            {
                "draw": [c, d],
                "n_sim": N_SIM,
                "all_finite": bool(np.all(np.isfinite(g))),
                "max_abs_t": float(np.abs(t).max()),
                "worst_param_index": worst,
                "n_abs_t_gt_3": int(np.sum(np.abs(t) > 3)),
                "n_sd_zero": int(np.sum(sd == 0)),
                "pass_i": bool(np.all(np.isfinite(g)) and np.abs(t).max() <= T_MAX),
                "innov_var_curn": float(var.mean()),
                "innov_var_curn_sd_over_sims": float(var.std(ddof=1)),
                "pass_ii": bool(abs(var.mean() - 1.0) <= VAR_TOL),
                "innov_var_hd_reported": float(var_hd.mean()),
                "sim_s": t_sim,
                "pgrad_s_per_sim": t_grad / N_SIM,
                "diagnostics_reported_only": diag,
                "t": t.tolist(),
                "grad_mean": mean.tolist(),
                "grad_sd": sd.tolist(),
            }
        )
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "t"}), flush=True)

    out = {
        "spec": "spec/detection-statistic.md task 3.2",
        "git_sha": common.git_sha(og.REPO_ROOT),
        "device": str(jax.devices()[0]),
        "draws_nc": {k: extras[k] for k in ("path", "sha256")},
        "n_obs": int(kf.n_obs),
        "n_remainder": n_rem,
        "t_max": T_MAX,
        "var_tol": VAR_TOL,
        "seed": SEED,
        "iii_no_real_data_read": {
            "design_keys": sorted(k for k in des if k not in ("n_rem", "Npsr")),
            "nan_poisoned_identical": no_data,
        },
        "draws": rows,
    }
    out["pass"] = bool(no_data and all(r["pass_i"] and r["pass_ii"] for r in rows))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "draws"}, indent=2))
    if not out["pass"]:
        raise SystemExit("STOP: task 3.2's verify clauses fail")


if __name__ == "__main__":
    main()
