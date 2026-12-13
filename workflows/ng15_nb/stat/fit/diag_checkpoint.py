#!/usr/bin/env python
"""PROVISIONAL diagnostic on a fit checkpoint: G, S, z and the leftover gradient (GPU).

    python workflows/ng15_nb/stat/fit/diag_checkpoint.py --tag ng15 [--out-tag ng15_diag_it1225]

Not the task 2.3 deliverable. It reads the optimiser checkpoint of an unfinished fit
(`outputs/stat/fit/<tag>/checkpoint.npz`), not `optima.json`, so the points are wherever
each start stood when the job stopped, converged or not. Read-only on the checkpoint.
Reads both checkpoint formats: the earlier optimiser's (logit u) and the projected
L-BFGS's (x and status). The projected gradient uses the earlier 1 % edge rule either way.

For every start that is finite at the checkpoint:
- lnL recomputed at C = I and compared with the fit's last recorded value (≤ 1e-6 nat);
- G = ∂lnL/∂C at C = I (Phase 1's `grad_orf`), then S, p and z against Phase 1's 5000
  scrambles with Phase 1's `opening_readout.significance`, unchanged; the same with the
  off-diagonal mean of every template removed (Phase 1's diagnostic, not gated);
- ∂lnL/∂x and the optimiser's projected gradient (`optimise.projected_gradient`, the
  convergence test's quantity, GTOL 1e-2), the parameters that carry it, how far each sits
  from its bound, and the sigmoid factor dx/du that scales the step the optimiser can take.

Outputs: tracked `results/stat/fit/<out-tag>/diag.json`; G to the gitignored
`outputs/stat/fit/<out-tag>/G_checkpoint.npz`.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import opening_readout as opr  # noqa: E402
import optimise as opt  # noqa: E402
import orf_gradient as og  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

LNL_ATOL = 1e-6
TOP = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    out_tag = args.out_tag or f"{args.tag}_diag"

    ckpt = opt.OUTPUTS / args.tag / "checkpoint.npz"
    ck_sha = og.sha256(ckpt)
    with np.load(ckpt) as a:
        it, H = int(a["it"]), a["hist"]
        if "x" in a.files:  # projected L-BFGS checkpoint (optimiser amended 2026-12-13)
            x_ck, u = a["x"], None
            failed, done = a["status"] == opt.FAILED, a["status"] == opt.CONVERGED
        else:  # the earlier optimiser's logit coordinates
            x_ck, u = None, a["u"]
            failed, done = a["failed"], a["done"]
    labels = json.loads((opt.RESULTS / args.tag / "starts.json").read_text())["labels"]

    kf = og.build_filter()
    names = kf.names
    n = kf.Npsr
    lo, hi, w = opt.read_box(n)
    x = x_ck if u is None else np.asarray(opt.u_to_x(jnp.asarray(u), lo, hi))
    sel = np.where(~failed)[0]
    P = np.array([np.asarray(opt.x_to_p(jnp.asarray(x[i]), w)) for i in sel])

    fns = og.make_fns(kf)
    eye = jnp.eye(n, dtype=jnp.float64)

    def lnl_x(xx):
        return fns["lnl_at"](eye, opt.x_to_p(xx, w))

    vg = jax.jit(jax.vmap(jax.value_and_grad(lnl_x)))

    t = time.perf_counter()
    V, GX = [], []
    for s in range(0, len(sel), args.batch):
        v, g = vg(jnp.asarray(x[sel[s : s + args.batch]]))
        V.append(np.asarray(v))
        GX.append(np.asarray(g))
    V, GX = np.concatenate(V), np.concatenate(GX)
    t_vg = time.perf_counter() - t

    t = time.perf_counter()
    G = og.batched_G(fns["grad_orf"], P, args.batch)
    t_G = time.perf_counter() - t

    scr = json.loads(
        (og.WF / "results/stat/opening/scrambles_summary.json").read_text()
    )
    if og.sha256(scr["path"]) != scr["sha256"]:
        raise SystemExit(f"hash mismatch: {scr['path']}")
    with np.load(scr["path"]) as a:
        orfs, hd = a["orfs"], a["true_orf"]
    hd_mr = opr.without_uniform(hd)
    orfs_mr = np.array([opr.without_uniform(o) for o in orfs])

    pnames = (
        ["log10_pivot_psd", "log10_gamma_a"]
        + [f"log10_sigma_p[{nm}]" for nm in names]
        + [f"log10_gamma_p[{nm}]" for nm in names]
    )
    width = hi - lo
    recorded = H[-1]
    best = float(np.max(recorded[sel]))
    rows = []
    for k, i in enumerate(sel):
        xi, gx = x[i], GX[k]
        pg = opt.projected_gradient(gx[None], xi[None], lo, hi)[0]
        if u is None:  # the optimiser works in x: no logit factor
            dxdu = np.ones_like(width)
        else:
            sig_u = 1.0 / (1.0 + np.exp(-u[i]))
            dxdu = width * sig_u * (1.0 - sig_u)
        frac = np.minimum(xi - lo, hi - xi) / width
        order = np.argsort(-np.abs(pg))[:TOP]
        sig = opr.significance(G[k], hd, orfs)
        sig_mr = opr.significance(G[k], hd_mr, orfs_mr)
        rows.append(
            {
                "label": labels[i],
                "converged_flag": bool(done[i]),
                "lnL_recorded": float(recorded[i]),
                "lnL_recomputed": float(V[k]),
                "lnL_abs_diff": float(abs(V[k] - recorded[i])),
                "dlnL_from_best": float(best - recorded[i]),
                "rise_last25": float(recorded[i] - H[-26, i]),
                "pivot": float(xi[0]),
                "log10_gamma_a": float(xi[1]),
                "n_sigma_p_on": int(np.sum(xi[2 : 2 + n] > -16.0)),
                "S": sig["S"],
                "z": sig["z"],
                "p": sig["p"],
                "n_ge": sig["n_ge"],
                "null_mean": sig["null_mean"],
                "null_sd": sig["null_sd"],
                "z_mean_removed": sig_mr["z"],
                "S_mean_removed": sig_mr["S"],
                "G_offdiag_abs_max": float(
                    np.max(np.abs(G[k][~np.eye(n, dtype=bool)]))
                ),
                "max_abs_projected_grad": float(np.max(np.abs(pg))),
                "n_params_projected_grad_gt_gtol": int(np.sum(np.abs(pg) > opt.GTOL)),
                "n_params_within_1pct_of_bound": int(np.sum(frac < opt.EDGE_FRAC)),
                "top_projected_grad": [
                    {
                        "param": pnames[j],
                        "x": float(xi[j]),
                        "dlnL_dx": float(gx[j]),
                        "projected": float(pg[j]),
                        "frac_of_width_from_bound": float(frac[j]),
                        "nearest_bound": (
                            "lo" if xi[j] - lo[j] < hi[j] - xi[j] else "hi"
                        ),
                        "dx_du": float(dxdu[j]),
                        "dlnL_du": float(gx[j] * dxdu[j]),
                    }
                    for j in order
                ],
            }
        )
    rows.sort(key=lambda r: r["dlnL_from_best"])

    lnl_ok = bool(max(r["lnL_abs_diff"] for r in rows) <= LNL_ATOL)
    out_dir = opt.OUTPUTS / out_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    g_path = out_dir / "G_checkpoint.npz"
    np.savez_compressed(g_path, G=G, p=P, labels=np.array([labels[i] for i in sel]))
    res = {
        "PROVISIONAL": "checkpoint diagnostic, not the task 2.3 readout; points need not be optima",
        "spec": "spec/detection-statistic.md Phase 2 (diagnostic before tasks 2.3-2.5)",
        "checkpoint": {"path": str(ckpt), "sha256": ck_sha, "iteration": it},
        "scrambles": {k: scr[k] for k in ("path", "sha256", "seed", "n_scrambles")},
        "G_archive": {"path": str(g_path), "sha256": og.sha256(g_path)},
        "device": str(jax.devices()[0]),
        "git_sha": __import__("common").git_sha(),
        "gtol": opt.GTOL,
        "edge_frac": opt.EDGE_FRAC,
        "lnL_recompute": {"atol": LNL_ATOL, "pass": lnl_ok},
        "wall_s": {"value_and_grad": t_vg, "G": t_G},
        "starts": rows,
    }
    res_dir = opt.RESULTS / out_tag
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "diag.json").write_text(json.dumps(res, indent=2) + "\n")

    print(
        f"checkpoint it {it}; lnL recompute pass {lnl_ok}; wall {t_vg:.0f}+{t_G:.0f} s"
    )
    print(
        f"{'label':12s} {'dlnL':>8s} {'pivot':>6s} {'γa':>6s} {'S':>9s} {'z':>6s} "
        f"{'p':>8s} {'z_mr':>6s} {'max|pg|':>8s} {'#>gtol':>6s} top param"
    )
    for r in rows:
        tp = r["top_projected_grad"][0]
        print(
            f"{r['label']:12s} {r['dlnL_from_best']:8.2f} {r['pivot']:6.2f} "
            f"{r['log10_gamma_a']:6.2f} {r['S']:9.3g} {r['z']:6.2f} {r['p']:8.2g} "
            f"{r['z_mean_removed']:6.2f} {r['max_abs_projected_grad']:8.3g} "
            f"{r['n_params_projected_grad_gt_gtol']:6d} {tp['param']} "
            f"(frac {tp['frac_of_width_from_bound']:.3g}, dx/du {tp['dx_du']:.2g})"
        )
    if not lnl_ok:
        raise SystemExit(
            "STOP: lnL at the checkpoint does not reproduce the fit's record"
        )


if __name__ == "__main__":
    main()
