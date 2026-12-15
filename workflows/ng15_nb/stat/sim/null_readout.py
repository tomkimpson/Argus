#!/usr/bin/env python
"""Tasks 3.3 / 3.4 readout: V3 (calibration) and V4 (power) from the CURN and HD simulations.

    python workflows/ng15_nb/stat/sim/null_readout.py [--sims <out-root>]

Reads every `<out-root>/{curn,hd}/sim_<i>.npz` written by `sim_job.py` (default: this
checkout's gitignored `outputs/stat/null/`) and checks:
- completeness: 1000 CURN (extended from 200, §12 2026-12-15 (h)) and 200 HD archives,
  indices from 0, each with the seed
  [20261215, kind, i], the hash-checked draws and scramble archives, and a git commit whose
  simulation code is identical to every other's (`git diff` on the code the job imports);
- integrity: every stored Ḡ equals the mean of its stored 400 G, and every stored score is
  reproduced by `opening_readout.significance` on that Ḡ (to 1e-12 relative in S);
- V3 on the CURN p-values: false-alarm rate at nominal 5 % in [2 %, 9 %], and a KS test
  against uniform with p > 0.01 (K3 fires if either fails);
- V4 on the HD p-values: median p ≤ 0.05.
Also reported, not gated:
- the CURN distribution of S̄ itself;
- where the observed S̄ (Phase 1's Ḡ) falls in it — K3's fallback null;
- the HD z distribution.
Writes `results/stat/null/null_readout.json` and the draft `F3_draft.png`. CPU.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import opening_readout  # noqa: E402
import orf_gradient as og  # noqa: E402
import sim_job  # noqa: E402

N_PER_KIND = {"curn": 1000, "hd": 200}  # CURN extended 2026-12-15 (§12 (h))
FAR_RANGE = (0.02, 0.09)
KS_MIN = 0.01
POWER_MEDIAN_MAX = 0.05
CODE_PATHS = [
    "python",
    "workflows/ng15_nb/compression",
    "workflows/ng15_nb/single_psr/common.py",
    "workflows/ng15_nb/stat/orf_gradient.py",
    "workflows/ng15_nb/stat/opening_readout.py",
    "workflows/ng15_nb/stat/sim/simulate.py",
    "workflows/ng15_nb/stat/sim/sim_job.py",
]


def code_identical(a, b):
    r = subprocess.run(
        ["git", "-C", str(og.REPO_ROOT), "diff", "--quiet", a, b, "--", *CODE_PATHS]
    )
    return r.returncode == 0


def load_kind(root, kind, n, orfs, hd, draws_sha, scr_sha):
    rows = []
    for i in range(n):
        f = root / kind / f"sim_{i:03d}.npz"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            G, G_bar = z["G"], z["G_bar"]
            if meta["kind"] != kind or meta["index"] != i:
                raise SystemExit(f"{f}: meta kind/index {meta['kind']}/{meta['index']}")
            if meta["seed"] != [sim_job.SEED, sim_job.KINDS[kind], i]:
                raise SystemExit(f"{f}: seed {meta['seed']}")
            if meta["draws_sha256"] != draws_sha or meta["scrambles_sha256"] != scr_sha:
                raise SystemExit(f"{f}: input hash differs")
            flat, key_seed = sim_job.pick(kind, i, 400)
            if int(z["key_seed"]) != key_seed or list(z["sim_draw"]) != list(
                divmod(flat, 100)
            ):
                raise SystemExit(f"{f}: draw/key differs from the seeded pick")
            gbar_err = float(np.max(np.abs(G.mean(axis=0) - G_bar)))
            r = opening_readout.significance(G_bar, hd, orfs)
            s_rel = abs(r["S"] - meta["score"]["S"]) / abs(meta["score"]["S"])
            if gbar_err > 1e-10 or s_rel > 1e-12 or r["n_ge"] != meta["score"]["n_ge"]:
                raise SystemExit(f"{f}: stored Ḡ or score not reproduced")
            rows.append(
                {
                    "i": i,
                    "draw": [int(x) for x in z["sim_draw"]],
                    "git_sha": meta["git_sha"],
                    "S": r["S"],
                    "p": r["p"],
                    "n_ge": r["n_ge"],
                    "z": r["z"],
                    "null_sd": r["null_sd"],
                    "gbar_err": gbar_err,
                    "s_rel": s_rel,
                }
            )
    return rows


def main():
    import common
    from scipy.stats import kstest

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sims", type=Path, default=sim_job.OUT_ROOT)
    args = ap.parse_args()

    full, scr, G4, _, orfs, hd = opening_readout.load_inputs()
    _, extras = og.load_draws()
    obs = opening_readout.significance(G4.reshape(-1, *G4.shape[2:]).mean(0), hd, orfs)
    kinds = {
        k: load_kind(
            args.sims, k, N_PER_KIND[k], orfs, hd, extras["sha256"], scr["sha256"]
        )
        for k in ("curn", "hd")
    }

    shas = sorted({r["git_sha"] for rows in kinds.values() for r in rows})
    same_code = all(code_identical(shas[0], s) for s in shas[1:])
    if not same_code:
        raise SystemExit(f"simulations ran different code: {shas}")

    pc = np.array([r["p"] for r in kinds["curn"]])
    ph = np.array([r["p"] for r in kinds["hd"]])
    Sc = np.array([r["S"] for r in kinds["curn"]])
    zh = np.array([r["z"] for r in kinds["hd"]])
    far = float(np.mean(pc <= 0.05))
    ks = kstest(pc, "uniform")
    v3_pass = FAR_RANGE[0] <= far <= FAR_RANGE[1] and ks.pvalue > KS_MIN
    med_h = float(np.median(ph))
    v4_pass = med_h <= POWER_MEDIAN_MAX
    n_ge_obs = int(np.sum(Sc >= obs["S"]))

    out = {
        "git_sha": common.git_sha(og.REPO_ROOT),
        "sims_root": str(args.sims),
        "sim_git_shas": shas,
        "sim_code_identical_across_shas": same_code,
        "code_paths_compared": CODE_PATHS,
        "n_curn": len(pc),
        "n_hd": len(ph),
        "integrity": {
            "max_gbar_err": max(r["gbar_err"] for v in kinds.values() for r in v),
            "max_S_rel_err": max(r["s_rel"] for v in kinds.values() for r in v),
            "distinct_sim_draws_curn": len({tuple(r["draw"]) for r in kinds["curn"]}),
            "distinct_sim_draws_hd": len({tuple(r["draw"]) for r in kinds["hd"]}),
        },
        "V3": {
            "far_at_0.05": far,
            "far_range": list(FAR_RANGE),
            "n_p_le_0.05": int(np.sum(pc <= 0.05)),
            "far_at_0.01": float(np.mean(pc <= 0.01)),
            "far_at_0.10": float(np.mean(pc <= 0.10)),
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "ks_min": KS_MIN,
            "pass": bool(v3_pass),
        },
        "V4": {
            "median_p": med_h,
            "max": POWER_MEDIAN_MAX,
            "frac_p_le_0.05": float(np.mean(ph <= 0.05)),
            "frac_p_at_floor": float(np.mean(ph <= 1.5 / 5001)),
            "p_q05_q50_q95": np.quantile(ph, [0.05, 0.5, 0.95]).tolist(),
            "z_q05_q50_q95": np.quantile(zh, [0.05, 0.5, 0.95]).tolist(),
            "pass": bool(v4_pass),
        },
        "K3_fires": not v3_pass,
        "curn_Sbar_distribution_reported": {
            "mean": float(Sc.mean()),
            "sd": float(Sc.std(ddof=1)),
            "q05_q50_q95": np.quantile(Sc, [0.05, 0.5, 0.95]).tolist(),
            "max": float(Sc.max()),
            "scramble_null_sd_q05_q50_q95": np.quantile(
                [r["null_sd"] for r in kinds["curn"]], [0.05, 0.5, 0.95]
            ).tolist(),
        },
        "observed_vs_curn_sims_reported": {
            "S_obs": obs["S"],
            "n_curn_ge_obs": n_ge_obs,
            "p_sim": (n_ge_obs + 1) / (len(Sc) + 1),
            "z_sim": float((obs["S"] - Sc.mean()) / Sc.std(ddof=1)),
        },
        "curn": kinds["curn"],
        "hd": kinds["hd"],
    }
    path = og.WF / "results/stat/null/null_readout.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(
        json.dumps({k: v for k, v in out.items() if k not in ("curn", "hd")}, indent=1)
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    u = np.linspace(0, 1, 101)
    ax[0].plot(u, u, "k:", lw=1, label="uniform")
    for p, lab in ((pc, "CURN (no correlation)"), (ph, "HD correlated")):
        x = np.sort(p)
        ax[0].step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=lab)
    ax[0].set_xlabel("scramble p")
    ax[0].set_ylabel("fraction of simulations ≤ p")
    ax[0].legend(frameon=False, fontsize=8)
    bins = np.logspace(np.log10(1 / 5001), 0, 30)
    ax[1].hist(pc, bins=bins, histtype="step", label="CURN")
    ax[1].hist(ph, bins=bins, histtype="step", label="HD")
    ax[1].axvline(0.05, color="k", ls=":", lw=1)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("scramble p")
    ax[1].set_ylabel("simulations")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(og.WF / "results/stat/null/F3_draft.png", dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
