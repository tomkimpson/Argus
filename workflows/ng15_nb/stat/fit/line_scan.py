#!/usr/bin/env python
"""Why does the projected L-BFGS stall on NG15? A line scan and the Hessian (diagnostic; GPU).

    python workflows/ng15_nb/stat/fit/line_scan.py --tag ng15w \
        --labels box12,single4,single3 --hessian single3,single4

At each named start of the fit's checkpoint, along the unit free ascent direction
d = g_free / |g_free| (coordinates on a bound with the gradient pointing out are held), it
evaluates ΔlnL(t) = lnL(x + t d) − lnL(x) for t = ±1e-7 … 1e-2 dex (clipped to the box)
and compares it with the linear prediction t |g_free|. Three readings (advisor, 2026-12-13):

1. the slope disagrees at small t → ∂lnL/∂x is wrong at 67 pulsars;
2. the slope agrees but the scatter is ≳ 1e-4 nat or the best gain is < 1e-3 nat → GTOL
   cannot be resolved on this likelihood;
3. a clean gain exists at a step the search never tried → a solver fault.

With --hessian, it also forms the exact Hessian of lnL in x at those starts (forward over
reverse, in batches of tangents), restricted to the free coordinates, and reports its
eigenvalues and the Newton step's predicted gain ½ gᵀ(−H)⁻¹g (when −H is positive
definite). Writes `results/stat/fit/<tag>/line_scan.json`.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import optimise as opt  # noqa: E402

og = opt.og
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

TS = np.concatenate([-np.logspace(-7, -3, 5)[::-1], np.logspace(-7, -2, 16)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--hessian", default="")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    fit = json.loads((opt.RESULTS / args.tag / "optima.json").read_text())
    names = fit["names"]
    kf = og.build_filter(names=names)
    if kf.names != names:
        raise SystemExit("pulsar order differs from the fit's")
    n = kf.Npsr
    lo, hi, w = opt.read_box(n)
    pieces = opt.build(kf, lo, hi, w, max_ls=1)
    lnl_x = pieces["lnl_x"]
    lnl_b = jax.jit(jax.vmap(lnl_x))
    vg = jax.jit(jax.value_and_grad(lnl_x))
    ck = np.load(opt.OUTPUTS / args.tag / "checkpoint.npz")
    X = ck["x"]
    labels = [o["label"] for o in fit["optima"]]
    pn = (
        ["log10_pivot_psd", "log10_gamma_a"]
        + [f"log10_sigma_p[{s}]" for s in names]
        + [f"log10_gamma_p[{s}]" for s in names]
    )
    width = hi - lo

    def free_grad(x):
        v, g = vg(jnp.asarray(x))
        v, g = float(v), np.asarray(g)
        on_lo = (x - lo) <= opt.BOUND_TOL * width
        on_hi = (hi - x) <= opt.BOUND_TOL * width
        fixed = (on_lo & (g < 0)) | (on_hi & (g > 0))  # ascent: pushing out of the box
        return v, g, np.where(fixed, 0.0, g), fixed

    def batched(xs):
        out = []
        for i in range(0, len(xs), args.batch):
            c = xs[i : i + args.batch]
            k = len(c)
            c = np.concatenate([c, np.repeat(c[:1], args.batch - k, 0)])
            out.append(np.asarray(lnl_b(jnp.asarray(c)))[:k])
        return np.concatenate(out)

    rec = {"tag": args.tag, "git_sha": __import__("common").git_sha(), "scans": {}}
    for lab in args.labels.split(","):
        t0 = time.perf_counter()
        x = X[labels.index(lab)]
        v, g, gf, fixed = free_grad(x)
        gn = float(np.linalg.norm(gf))
        d = gf / gn
        xs = np.clip(x[None, :] + TS[:, None] * d[None, :], lo, hi)
        dl = batched(xs) - v
        pred = TS * gn
        top = np.argsort(-np.abs(gf))[:6]
        rec["scans"][lab] = {
            "lnL": v,
            "free_grad_norm": gn,
            "free_grad_max": float(np.abs(gf).max()),
            "n_fixed": int(fixed.sum()),
            "top_free_grad": {pn[j]: [float(x[j]), float(gf[j])] for j in top},
            "t": TS.tolist(),
            "dlnL": dl.tolist(),
            "linear_pred": pred.tolist(),
            "wall_s": time.perf_counter() - t0,
        }
        print(f"== {lab}: lnL {v:.4f} |g_free| {gn:.4f} max {np.abs(gf).max():.4f}")
        for t, a, b in zip(TS, dl, pred):
            print(f"   t {t:+.1e}  dlnL {a:+.6e}  linear {b:+.6e}  ratio {a / b:+.4f}")

    if args.hessian:
        grad = jax.grad(lnl_x)
        hvp = jax.jit(
            jax.vmap(lambda x, v: jax.jvp(grad, (x,), (v,))[1], in_axes=(None, 0))
        )
        rec["hessian"] = {}
        for lab in args.hessian.split(","):
            t0 = time.perf_counter()
            x = X[labels.index(lab)]
            v, g, gf, fixed = free_grad(x)
            m = len(x)
            eye = np.eye(m)
            cols = []
            for i in range(0, m, args.batch):
                c = eye[i : i + args.batch]
                k = len(c)
                c = np.concatenate([c, np.zeros((args.batch - k, m))])
                cols.append(np.asarray(hvp(jnp.asarray(x), jnp.asarray(c)))[:k])
            H = np.concatenate(cols)
            H = 0.5 * (H + H.T)
            free = ~fixed
            Hf = -H[np.ix_(free, free)]  # curvature of −lnL on the free coordinates
            ev, V = np.linalg.eigh(Hf)
            pd = bool(ev.min() > 0)
            gfree = gf[free]
            step = np.linalg.solve(Hf, gfree) if pd else None
            coef = V.T @ gfree
            entry = {
                "lnL": v,
                "n_free": int(free.sum()),
                "eig_min": float(ev.min()),
                "eig_max": float(ev.max()),
                "n_eig_negative": int((ev < 0).sum()),
                "eigs_smallest_10": ev[:10].tolist(),
                "grad_weight_on_eigvecs_smallest_10": coef[:10].tolist(),
                "newton_pred_gain_nat": (
                    float(0.5 * gfree @ step) if pd else None
                ),
                "newton_step_max_dex": float(np.abs(step).max()) if pd else None,
                "newton_step_top": (
                    {
                        pn[j]: float(s)
                        for j, s in sorted(
                            zip(np.where(free)[0], step), key=lambda a: -abs(a[1])
                        )[:6]
                    }
                    if pd
                    else None
                ),
                "wall_s": time.perf_counter() - t0,
            }
            if pd:
                xn = np.clip(x.copy(), lo, hi)
                xn[free] = np.clip(x[free] + step, lo[free], hi[free])
                entry["newton_actual_gain_nat"] = float(batched(xn[None])[0] - v)
            rec["hessian"][lab] = entry
            print(f"== Hessian {lab}: " + json.dumps(entry))
            np.save(opt.OUTPUTS / args.tag / f"hessian_{lab}.npy", H)

    (opt.RESULTS / args.tag / "line_scan.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
