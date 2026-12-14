#!/usr/bin/env python
"""Task 3.1: the headline S̄(Γ_HD) rescored against a second, independent scramble ensemble.

    NG15_INGEST_DIR=... python workflows/ng15_nb/stat/sim/headline.py [--seed 20261214]

S̄ is S at the pooled-mean G of the 400 v3 probe draws (spec §3; S is linear in G). This
script reuses Phase 1's pieces unchanged and does not run them as scripts, because
`make_scrambles.main` would overwrite Phase 1's summary and `opening_readout.main` would
rewrite its readout:

- ensemble 2: `sky_scrambles.generate_scrambles` with the D6 threshold
  (`make_scrambles.THRESHOLD` = 0.17) and the true ORF from `make_scrambles.true_orf`,
  seeded independently of Phase 1's 20261120; the first 10 are regenerated from the seed;
- scoring: `opening_readout.significance`, on Ḡ from the hash-checked G archive
  (`opening_readout.load_inputs`, which also loads ensemble 1).

Gate (task 3.1): ensemble 1 reproduces Phase 1's pooled readout (S, null mean, null sd, z
to 1e-12 relative, same n_ge), and the two ensembles' one-sided p agree within their
combined binomial sd, |p₁ − p₂| ≤ √(sd₁² + sd₂²). A two-sample KS test between the two
null distributions of S̄ is reported, not gated.

Writes the archive to this checkout's gitignored `workflows/ng15_nb/data/scrambles/` and
`results/stat/null/scrambles2_summary.json`, `results/stat/null/headline.json`. CPU only.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_scrambles  # noqa: E402
import opening_readout  # noqa: E402
import orf_gradient as og  # noqa: E402

RESULTS = og.WF / "results/stat/null"
DATA = og.WF / "data/scrambles"  # this checkout's, never the main checkout's
N_SCRAMBLES = 5000
REPRO_RTOL = 1e-12


def make_ensemble(hd, n, seed):
    sky = og.load_script("sky_scrambles")
    t = time.perf_counter()
    ens = sky.generate_scrambles(
        hd, n, seed=seed, match_threshold=make_scrambles.THRESHOLD
    )
    wall = time.perf_counter() - t
    orfs = ens["orfs"]
    matches = np.array([sky.orf_match(o, hd) for o in orfs])
    assert len(orfs) == n
    assert matches.max() < make_scrambles.THRESHOLD, matches.max()
    assert np.array_equal(matches, ens["matches"])
    assert np.all(np.diagonal(orfs, axis1=1, axis2=2) == 1.0)
    again = sky.generate_scrambles(
        hd, 10, seed=seed, match_threshold=make_scrambles.THRESHOLD
    )
    regenerated = bool(np.array_equal(again["orfs"], orfs[:10]))
    assert regenerated
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"ng15nb_stat_null2_ens{n}_seed{seed}.npz"
    np.savez_compressed(out, orfs=orfs, matches=matches, true_orf=hd, seed=seed)
    summary = {
        "spec": "spec/detection-statistic.md task 3.1 (second ensemble)",
        "generator": "workflows/ng15_sgwb_demo/scripts/sky_scrambles.py::generate_scrambles",
        "true_orf": "union.hd_matrix over the 67 ingest caches (manifest order)",
        "path": str(out),
        "sha256": og.sha256(out),
        "seed": seed,
        "n_scrambles": int(len(orfs)),
        "match_threshold": make_scrambles.THRESHOLD,
        "match_max": float(matches.max()),
        "match_mean": float(matches.mean()),
        "n_attempts": int(ens["n_attempts"]),
        "acceptance_rate": float(ens["acceptance_rate"]),
        "wall_s": wall,
        "first_10_regenerated_bit_identical": regenerated,
    }
    return orfs, summary


def main():
    from scipy.stats import ks_2samp

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    full, scr1, G4, names, orfs1, hd1 = opening_readout.load_inputs()
    if args.seed == scr1["seed"]:
        raise SystemExit("ensemble 2 must not reuse Phase 1's seed")
    hd = make_scrambles.true_orf()
    hd_diff = float(np.max(np.abs(hd - hd1)))
    if hd_diff > 1e-12:
        raise SystemExit(f"true ORF differs from ensemble 1's by {hd_diff}")
    orfs2, summary2 = make_ensemble(hd1, N_SCRAMBLES, args.seed)
    n_shared = int(
        sum(np.any(np.all(np.isclose(o, orfs1[:50]), axis=(1, 2))) for o in orfs2[:50])
    )

    G_bar = G4.reshape(-1, *G4.shape[-2:]).mean(axis=0)
    r1 = opening_readout.significance(G_bar, hd1, orfs1)
    r2 = opening_readout.significance(G_bar, hd1, orfs2)
    r12 = opening_readout.significance(G_bar, hd1, list(orfs1) + list(orfs2))

    phase1 = json.loads((opening_readout.RESULTS / "readout.json").read_text())[
        "pooled"
    ]
    repro = {
        k: float(abs(r1[k] - phase1[k]) / abs(phase1[k]))
        for k in ("S", "null_mean", "null_sd", "z")
    }
    reproduces = all(v <= REPRO_RTOL for v in repro.values()) and (
        r1["n_ge"] == phase1["n_ge"]
    )
    null1 = og.score(G_bar[None], list(orfs1))[0]
    null2 = og.score(G_bar[None], list(orfs2))[0]
    ks = ks_2samp(null1, null2)
    dp = abs(r1["p"] - r2["p"])
    tol = float(np.hypot(r1["p_sd"], r2["p_sd"]))
    out = {
        "spec": "spec/detection-statistic.md task 3.1",
        "statistic": "S_bar = S at the pooled-mean G of the 400 v3 probe draws (eps = 0)",
        "inputs": {
            "G_archive": full["G_archive"],
            "draws": full["draws"],
            "ensemble_1": {
                k: scr1[k] for k in ("path", "sha256", "seed", "n_scrambles")
            },
            "ensemble_2": {
                k: summary2[k] for k in ("path", "sha256", "seed", "n_scrambles")
            },
        },
        "git_sha": __import__("common").git_sha(og.REPO_ROOT),
        "true_orf_vs_ensemble1_max_abs": hd_diff,
        "ensemble2_first50_shared_with_ensemble1_first50": n_shared,
        "ensemble_1": r1,
        "ensemble_2": r2,
        "pooled_10000_reported_only": r12,
        "ensemble_1_reproduces_phase1": {
            "pass": reproduces,
            "rel_diff": repro,
            "rtol": REPRO_RTOL,
        },
        "agreement": {
            "abs_p_diff": dp,
            "combined_binomial_sd": tol,
            "pass": bool(dp <= tol),
            "rule": "|p1 - p2| <= sqrt(p_sd1^2 + p_sd2^2)",
        },
        "null_ks_2samp_reported_only": {
            "statistic": float(ks.statistic),
            "pvalue": float(ks.pvalue),
        },
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "scrambles2_summary.json").write_text(
        json.dumps(summary2, indent=2) + "\n"
    )
    (RESULTS / "headline.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    if not (reproduces and out["agreement"]["pass"]):
        raise SystemExit("STOP: task 3.1's gate fails")


if __name__ == "__main__":
    main()
