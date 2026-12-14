#!/usr/bin/env python
"""Check (i) diagnosis at C = I: the mean score per evaluation route (spec 3.2).

    python workflows/ng15_nb/stat/sim/route_means.py

Regenerates verify_sim's 50 CURN data sets at draws (0,0) and (3,99) (same keys) and
evaluates ∂lnL/∂p three mathematically identical ways, all at C = I:
  w  batched (fns["pgrad"], vmap over BATCH data sets, segment/chunk 128/8),
  u  unbatched, segment/chunk 128/8,
  v  unbatched, segment/chunk 64/4.
For every coordinate it reports each route's mean, sd and t = mean/(sd/√50). If one route's
t is small where another's is large, the check (i) failure belongs to that route's
arithmetic, not to the simulator. Writes `results/stat/null/route_means_C_I.json`.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import orf_gradient as og  # noqa: E402
import simulate as sm  # noqa: E402
import verify_sim as vs  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

DRAWS = [(0, 0), (3, 99)]
WATCH = {77: "J0509+0856 γp", 80: "J0610-2100 γp", 110: "J1802-2124 γp"}


def stats(x):
    m, s = x.mean(0), x.std(0, ddof=1)
    t = np.where(s > 0, m / np.where(s > 0, s, 1.0) * np.sqrt(len(x)), 0.0)
    return m, s, t


def main():
    import common
    import union

    kf = og.build_filter()
    n_rem = sm.n_remainder(kf.names, kf.epoch_cells, kf.n_obs)
    des = sm.design(kf, n_rem)
    fns = sm.make_sim_fns(kf, des)
    P, _ = og.load_draws()
    eye = jnp.eye(kf.Npsr, dtype=jnp.float64)
    base = kf.inp

    def lnl(q, y, b0, c0, seg, ch):
        inp = dict(sm.sim_inputs(base, y, b0, c0), orf=eye)
        return union.array_loglike_sparse(q, inp, segment=seg, chunk=ch)

    g_ref = jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 128, 8)))
    g_seg = jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 64, 4)))

    out = {"git_sha": common.git_sha(), "device": str(jax.devices()[0]), "draws": []}
    for c, d in DRAWS:
        p = jnp.asarray(P[c, d])
        keys = jax.random.split(
            jax.random.PRNGKey(vs.SEED + 1000 * c + d), vs.N_SIM + vs.N_HD
        )
        sims = [fns["sim"](p, eye, keys[i]) for i in range(vs.N_SIM)]
        Y, B0, C0 = (jnp.stack([s[j] for s in sims]) for j in range(3))
        w = np.concatenate(
            [
                np.asarray(
                    fns["pgrad"](
                        p,
                        Y[i : i + vs.BATCH],
                        B0[i : i + vs.BATCH],
                        C0[i : i + vs.BATCH],
                    )
                )
                for i in range(0, vs.N_SIM, vs.BATCH)
            ]
        )
        u = np.stack(
            [np.asarray(g_ref(p, Y[i], B0[i], C0[i])) for i in range(vs.N_SIM)]
        )
        v = np.stack(
            [np.asarray(g_seg(p, Y[i], B0[i], C0[i])) for i in range(vs.N_SIM)]
        )
        row = {"draw": [c, d]}
        for lab, x in (
            ("batched_128_8", w),
            ("unbatched_128_8", u),
            ("unbatched_64_4", v),
        ):
            m, s, t = stats(x)
            row[lab] = {
                "max_abs_t": float(np.abs(t).max()),
                "n_abs_t_gt_4p7": int(np.sum(np.abs(t) > vs.T_MAX)),
                "coords_abs_t_gt_4p7": [
                    int(k) for k in np.nonzero(np.abs(t) > vs.T_MAX)[0]
                ],
                "watch": {
                    WATCH[k]: {"mean": float(m[k]), "sd": float(s[k]), "t": float(t[k])}
                    for k in WATCH
                },
                "t": t.tolist(),
            }
        row["max_abs_diff"] = {
            "u_minus_w": float(np.abs(u - w).max()),
            "v_minus_u": float(np.abs(v - u).max()),
        }
        out["draws"].append(row)
        print(
            json.dumps(
                {
                    "draw": row["draw"],
                    **{
                        k: {kk: vv for kk, vv in row[k].items() if kk != "t"}
                        for k in ("batched_128_8", "unbatched_128_8", "unbatched_64_4")
                    },
                    "max_abs_diff": row["max_abs_diff"],
                }
            ),
            flush=True,
        )
    path = og.WF / "results/stat/null/route_means_C_I.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
