#!/usr/bin/env python
"""G = ∂lnL/∂C at C = I at every optimum of a fit (detection-statistic spec, task 2.3; GPU).

    python workflows/ng15_nb/stat/fit/fit_G.py --tag ng15 [--batch 32]

Reads `results/stat/fit/<tag>/optima.json` (every start, whatever its status; the readout
selects), computes G with Phase 1's `orf_gradient.make_fns(kf)["grad_orf"]`, and checks
that lnL at C = I recomputed at each optimum equals the value the fit recorded (≤ 1e-6
nat: same code path, different batch shape). The G array goes to the gitignored
`outputs/stat/fit/<tag>/G_optima.npz`; its sha-256 and the check go to the tracked
`results/stat/fit/<tag>/G.json`.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import orf_gradient as og  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

RESULTS = og.WF / "results/stat/fit"
OUTPUTS = og.DEFAULT_INGEST.parent.parent / "outputs/stat/fit"
LNL_ATOL = 1e-6


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    fit = json.loads((RESULTS / args.tag / "optima.json").read_text())
    kf = og.build_filter(names=fit["names"])
    if kf.names != fit["names"]:
        raise SystemExit("filter pulsar order differs from the fit's")
    fns = og.make_fns(kf)
    P = np.array([o["p"] for o in fit["optima"]])
    recorded = np.array([o["lnL"] for o in fit["optima"]])
    # a start that failed (non-finite at its first point) has no optimum: G stays NaN
    live = np.array([o["status"] != "failed" for o in fit["optima"]]) & np.isfinite(
        recorded
    )
    t = time.perf_counter()
    G = np.full((len(P), kf.Npsr, kf.Npsr), np.nan)
    G[live] = og.batched_G(fns["grad_orf"], P[live], args.batch)
    wall = time.perf_counter() - t
    eye = jnp.eye(kf.Npsr)
    lnl = np.full(len(P), np.nan)
    lnl[live] = [float(fns["lnl_at"](eye, jnp.asarray(p))) for p in P[live]]
    diff = np.abs(lnl - recorded)
    ok = bool(np.all(np.isfinite(G[live])) and np.all(diff[live] <= LNL_ATOL))

    out_dir = OUTPUTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    g_path = out_dir / "G_optima.npz"
    np.savez_compressed(
        g_path,
        G=G,
        p=P,
        labels=np.array([o["label"] for o in fit["optima"]]),
        names=np.array(kf.names),
    )
    rec = {
        "task": "2.3 (G at the optima)",
        "device": str(jax.devices()[0]),
        "git_sha": __import__("common").git_sha(),
        "G_archive": {"path": str(g_path), "sha256": og.sha256(g_path)},
        "n_optima": len(P),
        "batch": args.batch,
        "wall_s": wall,
        "n_skipped_failed": int((~live).sum()),
        "all_finite": bool(np.all(np.isfinite(G[live]))),
        "lnL_recompute": {
            "atol": LNL_ATOL,
            "max_abs_diff": float(np.max(diff[live])) if live.any() else None,
            "pass": ok,
        },
    }
    (RESULTS / args.tag / "G.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2), flush=True)
    if not ok:
        raise SystemExit("STOP: non-finite G or lnL does not reproduce the fit's")


if __name__ == "__main__":
    main()
