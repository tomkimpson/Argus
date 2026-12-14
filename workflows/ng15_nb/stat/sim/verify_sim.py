#!/usr/bin/env python
"""Task 3.2's verify clauses for the simulator on the 67-pulsar filter (one A100).

    python workflows/ng15_nb/stat/sim/verify_sim.py

At each of 3 v3 probe draws (Phase 1's V2 draws):
(i)   50 CURN data sets simulated at that θ; the mean of ∂lnL/∂p (136 parameters, the
      filter at C = I, i.e. the model the data came from) is zero: |t| ≤ 4.7 in every
      parameter, t = mean / (sd/√50) (spec 3.2 as amended 2026-12-14: the two-sided 1 %
      family-wise bound over 408 tests), or |mean| ≤ that coordinate's arithmetic floor
      (`arithmetic_floor`; amended 2026-12-14 after (i) failed on γp·T ≪ 1 coordinates,
      `results/stat/null/check_i_2026-12-14.md`). The count with |t| > 3 is reported.
(ii)  the normalised innovations of the same data sets under the filter (timing model
      removed; β = 0 in the simulation) have variance 1 within 2 %: Σ ỹ²/n_obs averaged
      over the 50. Reported also for 10 HD data sets per draw (filter at Γ_HD).
(iii) no real-data array is read: `design()` keeps only obs dt/psr/h/err and A₀, and one
      simulation from a filter whose y, b₀, c₀ are NaN is bit-identical (also tested on
      the 3-pulsar subset, `test_simulate.py`).
(iv)  the ε-score S(θ; Γ) at the simulating θ has mean zero, |t| ≤ 4.7, for Γ_HD and one
      scramble (`eps_score`; added 2026-12-14).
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


def eps_score(fns, p, Y, B0, C0, hd, scr0):
    """Check (iv): S(θ; Γ) = Σ G (Γ − I) at the simulating θ on the CURN data sets.

    Its mean is zero in exact arithmetic for Γ_HD and for a scramble (the quantity F3
    uses); gate |t| ≤ 4.7 for both (spec 3.2, added 2026-12-14).
    """
    G = np.concatenate(
        [np.asarray(fns["G"](p[None], y, b, c)) for y, b, c in zip(Y, B0, C0)]
    )
    S = og.score(G, [hd, scr0])
    n = len(G)
    out = {}
    for j, lab in enumerate(("hd", "scramble")):
        t = float(S[:, j].mean() / S[:, j].std(ddof=1) * np.sqrt(n))
        out[lab] = {
            "mean": float(S[:, j].mean()),
            "sd": float(S[:, j].std(ddof=1)),
            "t": t,
            "pass": bool(abs(t) <= T_MAX),
        }
    return out


def arithmetic_floor(kf, p, Y, B0, C0, g_batched):
    """Check (i)'s per-coordinate arithmetic floor (spec 3.2, amended 2026-12-14).

    For every data set, the gradient is evaluated three mathematically identical ways:
    batched (`g_batched`, vmap over 10 data sets, segment/chunk 128/8), unbatched at
    128/8, and unbatched at 64/4. The floor of a coordinate is the largest difference
    between any two of these over all data sets.
    """
    import union

    base = kf.inp
    eye = jnp.eye(kf.Npsr, dtype=jnp.float64)  # C = I, as `fns["pgrad"]` evaluates

    def lnl(q, y, b0, c0, seg, ch):
        inp = dict(sm.sim_inputs(base, y, b0, c0), orf=eye)
        return union.array_loglike_sparse(q, inp, segment=seg, chunk=ch)

    g_ref = jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 128, 8)))
    g_seg = jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 64, 4)))
    floor = np.zeros(g_batched.shape[1])
    for i in range(len(Y)):
        u = np.asarray(g_ref(p, Y[i], B0[i], C0[i]))
        v = np.asarray(g_seg(p, Y[i], B0[i], C0[i]))
        w = g_batched[i]
        floor = np.maximum.reduce([floor, np.abs(u - w), np.abs(v - w), np.abs(u - v)])
    return floor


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
        eps = eps_score(fns, p, Y, B0, C0, hd, scr0)
        floor = arithmetic_floor(kf, p, Y, B0, C0, g)
        ok_i = (np.abs(t) <= T_MAX) | (np.abs(mean) <= floor)
        pass_iv = all(v["pass"] for v in eps.values())
        rows.append(
            {
                "draw": [c, d],
                "n_sim": N_SIM,
                "all_finite": bool(np.all(np.isfinite(g))),
                "max_abs_t": float(np.abs(t).max()),
                "worst_param_index": worst,
                "n_abs_t_gt_3": int(np.sum(np.abs(t) > 3)),
                "n_sd_zero": int(np.sum(sd == 0)),
                "pass_i": bool(np.all(np.isfinite(g)) and np.all(ok_i)),
                "n_abs_t_gt_t_max": int(np.sum(np.abs(t) > T_MAX)),
                "n_passing_by_floor_only": int(
                    np.sum((np.abs(t) > T_MAX) & (np.abs(mean) <= floor))
                ),
                "floor_passes": [
                    {
                        "param": int(k),
                        "t": float(t[k]),
                        "mean": float(mean[k]),
                        "floor": float(floor[k]),
                    }
                    for k in np.nonzero(np.abs(t) > T_MAX)[0]
                ],
                "pass_iv": pass_iv,
                "eps_score_at_sim_theta": eps,
                "innov_var_curn": float(var.mean()),
                "innov_var_curn_sd_over_sims": float(var.std(ddof=1)),
                "pass_ii": bool(abs(var.mean() - 1.0) <= VAR_TOL),
                "innov_var_hd_reported": float(var_hd.mean()),
                "sim_s": t_sim,
                "pgrad_s_per_sim": t_grad / N_SIM,
                "t": t.tolist(),
                "grad_mean": mean.tolist(),
                "grad_sd": sd.tolist(),
                "arithmetic_floor": floor.tolist(),
            }
        )
        print(
            json.dumps(
                {
                    k: v
                    for k, v in rows[-1].items()
                    if k not in ("t", "grad_mean", "grad_sd", "arithmetic_floor")
                }
            ),
            flush=True,
        )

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
    out["pass"] = bool(
        no_data and all(r["pass_i"] and r["pass_ii"] and r["pass_iv"] for r in rows)
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "draws"}, indent=2))
    if not out["pass"]:
        raise SystemExit("STOP: task 3.2's verify clauses fail")


if __name__ == "__main__":
    main()
