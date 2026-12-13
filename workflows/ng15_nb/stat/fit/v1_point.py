#!/usr/bin/env python
"""V1 at chosen points of a fit checkpoint: is S there the true ε-derivative? (GPU)

    python workflows/ng15_nb/stat/fit/v1_point.py --diag-tag ng15_diag_it1225 \
        --labels single3,single4 [--n-scrambles 16]

Why: the provisional diagnostic (`diag_checkpoint.py`) gave single3, whose common process
is off (pivot −12.29), S = 3.15e-5 against a null sd of 9.7e-6, so z = 3.26 is a ratio of
two very small numbers. Phase 1's V1 (`opening_job.py full`) passed on the 400 probe draws
with a denominator of max(|jvp|, median |S_HD|) ≈ 15, which a point with S ~ 1e-5 would
pass whatever its error. This repeats V1 with a denominator set by the point itself.

For each label, with p and G read from the diagnostic's G archive (hash-checked, read-only,
the same G that produced the diagnostic's z):
- contracted S = Σ G ∘ (Γ − I) for Γ_HD and the first `--n-scrambles` scrambles of
  Phase 1's archive;
- direct S = ∂lnL/∂ε at ε = 0 by forward mode through `SparseArrayFilter.get_likelihood`
  (`orf_gradient.make_fns(kf)["eps_jvp"]`), the independent side.
Gate, fixed before the run: |contracted − direct| ≤ 1e-6 × max(|direct|, null_sd), with
null_sd the point's own sd of S over all 5000 scrambles. A pass says only that S at the
point is the true derivative of lnL; it says nothing about whether the point is an
optimum (single3 had not converged at the checkpoint).

No central difference: at lnL ≈ 7.8e6 its roundoff at h = 1e-4 is far above 1e-5.

Output: tracked `results/stat/fit/<diag-tag>/v1_points.json`.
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

RTOL = 1e-6


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--diag-tag", required=True)
    ap.add_argument("--labels", required=True, help="comma-separated start labels")
    ap.add_argument("--n-scrambles", type=int, default=16)
    args = ap.parse_args()
    want = args.labels.split(",")

    diag = json.loads((opt.RESULTS / args.diag_tag / "diag.json").read_text())
    g_rec = diag["G_archive"]
    if og.sha256(g_rec["path"]) != g_rec["sha256"]:
        raise SystemExit(f"hash mismatch: {g_rec['path']}")
    with np.load(g_rec["path"]) as a:
        G_all, P_all, labels = a["G"], a["p"], [str(s) for s in a["labels"]]
    missing = [w for w in want if w not in labels]
    if missing:
        raise SystemExit(f"not in the G archive: {missing}")

    scr = json.loads(
        (og.WF / "results/stat/opening/scrambles_summary.json").read_text()
    )
    if og.sha256(scr["path"]) != scr["sha256"]:
        raise SystemExit(f"hash mismatch: {scr['path']}")
    with np.load(scr["path"]) as a:
        orfs, hd = a["orfs"], a["true_orf"]

    kf = og.build_filter()
    fns = og.make_fns(kf)
    templates = [("hd", hd)] + [
        (f"scramble_{k}", orfs[k]) for k in range(args.n_scrambles)
    ]

    rows, ok_all = [], True
    for lab in want:
        i = labels.index(lab)
        G, p = G_all[i], P_all[i]
        sig = opr.significance(G, hd, orfs)
        null_sd = float(sig["null_sd"])
        per = []
        t = time.perf_counter()
        for name, orf in templates:
            contracted = float(og.score(G[None], [orf])[0, 0])
            direct = float(fns["eps_jvp"](jnp.asarray(orf), jnp.asarray(p)))
            den = max(abs(direct), null_sd)
            err = abs(contracted - direct)
            per.append(
                {
                    "template": name,
                    "contracted": contracted,
                    "direct_jvp": direct,
                    "abs_err": err,
                    "err_over_denominator": err / den,
                    "err_over_null_sd": err / null_sd,
                }
            )
        wall = time.perf_counter() - t
        worst = max(r["err_over_denominator"] for r in per)
        ok = bool(worst <= RTOL and all(np.isfinite(r["direct_jvp"]) for r in per))
        ok_all &= ok
        rows.append(
            {
                "label": lab,
                "p": np.asarray(p).tolist(),
                "S_hd": float(sig["S"]),
                "null_sd": null_sd,
                "z": float(sig["z"]),
                "p_value": float(sig["p"]),
                "worst_err_over_denominator": worst,
                "pass": ok,
                "wall_s": wall,
                "templates": per,
            }
        )
        print(
            f"{lab}: S_HD {sig['S']:.4g}, null sd {null_sd:.3g}, z {sig['z']:.3f}; "
            f"worst err/den {worst:.2e} over {len(per)} templates -> "
            f"{'PASS' if ok else 'FAIL'} ({wall:.0f} s)",
            flush=True,
        )

    out = {
        "spec": "spec/detection-statistic.md V1, repeated at checkpoint points (Phase 2)",
        "diag": str(
            (opt.RESULTS / args.diag_tag / "diag.json").relative_to(og.REPO_ROOT)
        ),
        "G_archive": g_rec,
        "scrambles": {k: scr[k] for k in ("path", "sha256", "seed", "n_scrambles")},
        "rtol": RTOL,
        "denominator": "max(|direct jvp|, the point's null sd over all scrambles)",
        "device": str(jax.devices()[0]),
        "git_sha": __import__("common").git_sha(),
        "pass": ok_all,
        "points": rows,
    }
    path = opt.RESULTS / args.diag_tag / "v1_points.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path}; overall {'PASS' if ok_all else 'FAIL'}")
    if not ok_all:
        raise SystemExit("STOP: V1 failed at a checkpoint point")


if __name__ == "__main__":
    main()
