#!/usr/bin/env python
"""Tasks 3.3 / 3.4: simulated data sets scored with Ḡ over the 400 real-data draws.

    python workflows/ng15_nb/stat/sim/sim_job.py --kind curn --start 0 --count 10
    python workflows/ng15_nb/stat/sim/sim_job.py --kind hd --start 0 --count 1 --out-root <dir>

Simulation i of kind k (spec V3/V4, user decisions 2026-12-14):
- a probe draw chosen at random from the 400 with `numpy.random.default_rng([SEED, k, i])`,
  which also seeds the JAX key; the data are simulated at that draw's θ with the common
  process uncorrelated (curn, Γ_sim = I) or Hellings–Downs correlated at the same
  amplitude (hd, Γ_sim = Γ_HD) (`simulate.py`, option A);
- G = ∂lnL/∂C at C = I on the simulated data at every one of the 400 draws (no refit), in
  batches of 32 as in Phase 1; Ḡ is their mean and S̄ = Σ Ḡ (Γ_HD − I);
- S̄ is scored against Phase 1's 5000 scrambles (`opening_readout.significance`, the
  archive hash-checked) for the one-sided p and z.

Each simulation writes one `.npz` (the full 400 × 67 × 67 G in float64, ~14 MB, plus Ḡ,
per-draw S_HD and the score) to `<out-root>/<kind>/sim_<i>.npz` via a temporary file and a
rename, and is skipped if that file exists, so an array task can be resubmitted. Default
out-root: this checkout's gitignored `workflows/ng15_nb/outputs/stat/null/`.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import opening_readout  # noqa: E402
import orf_gradient as og  # noqa: E402
import simulate as sm  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

SEED = 20261215
KINDS = {"curn": 0, "hd": 1}
BATCH = 32
OUT_ROOT = og.WF / "outputs/stat/null"


def pick(kind, i, n_draws):
    rng = np.random.default_rng([SEED, KINDS[kind], i])
    flat = int(rng.integers(n_draws))
    key_seed = int(rng.integers(2**31 - 1))
    return flat, key_seed


def main():
    import common

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=tuple(KINDS), required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    out_dir = args.out_root / args.kind
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        i
        for i in range(args.start, args.start + args.count)
        if not (out_dir / f"sim_{i:03d}.npz").exists()
    ]
    print(f"{args.kind}: {len(todo)} of {args.count} to do: {todo}", flush=True)
    if not todo:
        return

    _, scr, _, _, orfs, hd_archive = opening_readout.load_inputs()
    kf = og.build_filter()
    hd = np.asarray(kf.inp["orf"])
    if np.max(np.abs(hd - hd_archive)) > 1e-12:
        raise SystemExit("filter ORF differs from the scramble archive's true ORF")
    n_rem = sm.n_remainder(kf.names, kf.epoch_cells, kf.n_obs)
    des = sm.design(kf, n_rem)
    fns = sm.make_sim_fns(kf, des)
    P, extras = og.load_draws()
    n_chain, n_draw, n_par = P.shape
    P_flat = P.reshape(-1, n_par)
    orf_sim = np.eye(kf.Npsr) if args.kind == "curn" else hd
    sha = common.git_sha(og.REPO_ROOT)

    for i in todo:
        t0 = time.perf_counter()
        flat, key_seed = pick(args.kind, i, len(P_flat))
        y, b0, c0 = jax.block_until_ready(
            fns["sim"](jnp.asarray(P_flat[flat]), orf_sim, jax.random.PRNGKey(key_seed))
        )
        t_sim = time.perf_counter() - t0
        G = np.concatenate(
            [
                np.asarray(
                    jax.block_until_ready(
                        fns["G"](jnp.asarray(P_flat[s : s + BATCH]), y, b0, c0)
                    )
                )
                for s in range(0, len(P_flat), BATCH)
            ]
        )
        if not np.all(np.isfinite(G)):
            raise SystemExit(f"sim {i}: non-finite G")
        G_bar = G.mean(axis=0)
        S_draw = og.score(G, [hd])[:, 0]
        r = opening_readout.significance(G_bar, hd, orfs)
        wall = time.perf_counter() - t0
        final = out_dir / f"sim_{i:03d}.npz"
        tmp = out_dir / f".sim_{i:03d}.{os.getpid()}.tmp.npz"
        np.savez(
            tmp,
            G=G,
            G_bar=G_bar,
            S_hd_draws=S_draw.reshape(n_chain, n_draw),
            sim_draw=np.array(divmod(flat, n_draw)),
            p_sim=P_flat[flat],
            key_seed=key_seed,
            meta=json.dumps(
                {
                    "kind": args.kind,
                    "index": i,
                    "seed": [SEED, KINDS[args.kind], i],
                    "git_sha": sha,
                    "draws_sha256": extras["sha256"],
                    "scrambles_sha256": scr["sha256"],
                    "n_remainder": n_rem,
                    "wall_s": wall,
                    "sim_s": t_sim,
                    "score": r,
                }
            ),
        )
        os.replace(tmp, final)
        print(
            f"sim {i} draw {divmod(flat, n_draw)}: S {r['S']:.3f} z {r['z']:.2f} "
            f"p {r['p']:.4g} ({wall:.0f} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
