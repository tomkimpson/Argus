#!/usr/bin/env python
"""Check (i) diagnosis: does the flat-γp score bias track how b₀ is drawn? (spec 3.2)

    python workflows/ng15_nb/stat/sim/b0_probe.py

At draws (0,0) and (3,99) this regenerates verify_sim's 50 CURN data sets (same keys, so
the same scalars y). It then takes ∂lnL/∂p at C = I, unbatched, at checkpoint
segment/chunk 128/8 and 64/4, for three versions of the remainder b₀. y is the same in all
three.
  eigen     the simulator's b₀ = V√w ξ from the full A₀ (as verify_sim and the array);
  recomp    every pulsar's b₀ from `compress.compress_pulsar` applied to fresh white+ECORR
            TOAs (the compression's own N), the arithmetic path real data take;
  proj      the eigen route per pulsar block, with A₀ directions below 1e-10 of that
            block's largest eigenvalue set to zero.
In exact arithmetic all three are N(0, A₀), up to a ≤ 1e-10-relative variance change for
proj. If the J1802 / J0610 γp mean moves to |t| ≤ 4.7 under recomp or proj, the check (i)
failure tracks the b₀ arithmetic. c₀ only adds a constant to lnL, so the gradient ignores
it. Writes `results/stat/null/b0_probe.json`. One A100.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import orf_gradient as og  # noqa: E402  (puts compression/ and single_psr/ on sys.path)
import simulate as sm  # noqa: E402
import verify_sim as vs  # noqa: E402

import compress  # noqa: E402
import ingest  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

DRAWS = [(0, 0), (3, 99)]
REL = 1e-10
WATCH = ("J0509+0856", "J0610-2100", "J1012+5307", "J1802-2124")


def stats(x):
    m, s = x.mean(0), x.std(0, ddof=1)
    t = np.where(s > 0, m / np.where(s > 0, s, 1.0) * np.sqrt(len(x)), 0.0)
    return m, s, t


def main():
    import common
    import union

    kf = og.build_filter()
    names, N = list(kf.names), kf.Npsr
    n_rem = sm.n_remainder(kf.names, kf.epoch_cells, kf.n_obs)
    des = sm.design(kf, n_rem)
    fns = sm.make_sim_fns(kf, des)
    P, _ = og.load_draws()
    eye = jnp.eye(N, dtype=jnp.float64)
    base = kf.inp
    A0 = np.asarray(base["accum0"][0])
    ec = set(kf.epoch_cells)

    # per-pulsar blocks of A₀ / b₀ (union stacks them in `names` order), white-noise
    # Cholesky factors per cell, and the projected square-root factor per block
    blocks, off = [], 0
    for name in names:
        cache = ingest.load(og.DEFAULT_INGEST / f"{name}.npz")
        pe = name in ec
        ref = compress.compress_pulsar(cache, per_epoch=pe)
        Ak = ref["accum0"][0]
        m = Ak.shape[0]
        assert np.array_equal(A0[off : off + m, off : off + m], Ak), name
        cells = [np.nonzero(ref["cell"] == k)[0] for k in np.unique(ref["cell"])]
        Ls = [
            compress._noise_cholesky(
                cache["white_var"][i], cache["ecorr_epoch"][i], cache["ecorr_var"]
            )
            for i in cells
        ]
        w, V = np.linalg.eigh(0.5 * (Ak + Ak.T))
        keep = w > REL * w.max()
        blocks.append(
            dict(
                name=name,
                sl=slice(off, off + m),
                cache=cache,
                pe=pe,
                cells=cells,
                Ls=Ls,
                S_proj=V[:, keep] * np.sqrt(w[keep]),
                n_dropped=int((~keep).sum()),
            )
        )
        off += m
    assert off == A0.shape[0]

    def lnl(q, y, b0, c0, seg, ch):
        inp = dict(sm.sim_inputs(base, y, b0, c0), orf=eye)
        return union.array_loglike_sparse(q, inp, segment=seg, chunk=ch)

    grads = {
        "128_8": jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 128, 8))),
        "64_4": jax.jit(jax.grad(lambda q, y, b0, c0: lnl(q, y, b0, c0, 64, 4))),
    }
    rng = np.random.default_rng(20261216)
    watch_idx = {n: 2 + N + names.index(n) for n in WATCH}

    out = {
        "git_sha": common.git_sha(),
        "device": str(jax.devices()[0]),
        "rel_cut": REL,
        "n_dropped_per_pulsar": {b["name"]: b["n_dropped"] for b in blocks},
        "draws": [],
    }
    for c, d in DRAWS:
        p = jnp.asarray(P[c, d])
        keys = jax.random.split(
            jax.random.PRNGKey(vs.SEED + 1000 * c + d), vs.N_SIM + vs.N_HD
        )
        g = {(v, s): [] for v in ("eigen", "recomp", "proj") for s in grads}
        for i in range(vs.N_SIM):
            y, b0, c0 = fns["sim"](p, eye, keys[i])
            b_rec = np.zeros_like(np.asarray(b0))
            b_proj = np.zeros_like(np.asarray(b0))
            for b in blocks:
                z = np.zeros(b["cache"]["toas"].size)
                for idx, L in zip(b["cells"], b["Ls"]):
                    z[idx] = L @ rng.standard_normal(idx.size)
                comp = compress.compress_pulsar(
                    dict(b["cache"], residuals=z), per_epoch=b["pe"]
                )
                b_rec[b["sl"]] = comp["accum0"][1]
                xi = rng.standard_normal((b["S_proj"].shape[1],) + b_rec.shape[1:])
                b_proj[b["sl"]] = b["S_proj"] @ xi
            for v, bb in (("eigen", b0), ("recomp", b_rec), ("proj", b_proj)):
                for s, fg in grads.items():
                    g[(v, s)].append(np.asarray(fg(p, y, jnp.asarray(bb), c0)))
        row = {"draw": [c, d], "variants": {}}
        for (v, s), x in g.items():
            m, sd, t = stats(np.array(x))
            row["variants"][f"{v}_{s}"] = {
                "max_abs_t": float(np.abs(t).max()),
                "coords_abs_t_gt_4p7": [
                    int(k) for k in np.nonzero(np.abs(t) > vs.T_MAX)[0]
                ],
                "watch_gamma_p": {
                    n: {"mean": float(m[k]), "sd": float(sd[k]), "t": float(t[k])}
                    for n, k in watch_idx.items()
                },
                "t": t.tolist(),
            }
        out["draws"].append(row)
        print(
            json.dumps(
                {
                    "draw": row["draw"],
                    **{
                        k: {kk: vv for kk, vv in r.items() if kk != "t"}
                        for k, r in row["variants"].items()
                    },
                }
            ),
            flush=True,
        )
    path = og.WF / "results/stat/null/b0_probe.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
