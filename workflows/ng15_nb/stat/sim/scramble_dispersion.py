#!/usr/bin/env python
"""Why the scramble null under-disperses on CURN simulations (K3, spec §12 2026-12-15 (h)).

    python workflows/ng15_nb/stat/sim/scramble_dispersion.py [--sims <out-root>] [--n 200]

Reads Ḡ from the first `n` CURN archives of `sim_job.py` and Phase 1's 5000 scrambles.
Writes `results/stat/null/scramble_dispersion.json`. CPU, no new statistic.

Pair scores, templates and the statistic:
- g_s is simulation s's vector of off-diagonal pair scores Ḡˢᵢⱼ (i < j, symmetrised).
- x is Γ_HD's pair vector, and x_k is scramble k's pair vector.
- S_s = 2 g_s·x is the statistic; the scramble null of simulation s is {2 g_s·x_k}.

Two variances should agree if the scramble null were calibrated:
- V_data = Var_s(2 g_s·x) = 4 xᵀ C_g x. This is the spread of S̄ across data sets at the
  true geometry, with C_g = Cov_s(g_s).
- V_scr(s) = Var_k(2 g_s·x_k). This is the spread over sky scrambles at simulation s's g_s.
  Averaged over simulations it splits into two parts:
  - a mean-score part, Var_k(2 ḡ·x_k) with ḡ = mean_s g_s;
  - a fluctuation part, mean_s Var_k(2 (g_s − ḡ)·x_k) = 4 tr(C_g C_x).
  C_x is the scramble covariance of the pair templates.

V_data is further split into:
- a diagonal part, 4 Σ x² Var(g), which counts each pair's own variance at its true-HD weight;
- the pair-covariance remainder. Pairs that share a pulsar have correlated scores.

V_data_diag is compared with its exchangeable counterpart, mean(x²)·4 Σ Var(g). That is what
the diagonal would be if pair variances did not line up with |HD| on the true sky.

Also:
- how much of the z spread (sd 1.27) comes from the mean-variance mismatch, and how much
  from V_scr fluctuating between simulations;
- the per-pulsar concentration of pair-score variance.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import opening_readout  # noqa: E402
import orf_gradient as og  # noqa: E402
import sim_job  # noqa: E402


def main():
    import common
    from scipy.stats import spearmanr

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sims", type=Path, default=sim_job.OUT_ROOT)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    _, scr, G4, names, orfs, hd = opening_readout.load_inputs()
    n_psr = hd.shape[0]
    iu = np.triu_indices(n_psr, 1)
    x = hd[iu]
    X = orfs[:, iu[0], iu[1]]  # (K, P) scramble pair templates

    def pairs(Gb):
        Gs = 0.5 * (Gb + Gb.T)
        return Gs[iu]

    g = []
    for i in range(args.n):
        with np.load(args.sims / "curn" / f"sim_{i:03d}.npz") as z:
            g.append(pairs(z["G_bar"]))
    g = np.array(g)  # (n, P)
    g_obs = pairs(G4.reshape(-1, n_psr, n_psr).mean(0))

    S = 2 * g @ x
    S_scr = 2 * g @ X.T  # (n, K)
    V_scr = S_scr.var(axis=1, ddof=1)
    z = (S - S_scr.mean(1)) / np.sqrt(V_scr)
    V_data = S.var(ddof=1)

    gbar = g.mean(0)
    dg = g - gbar
    V_scr_mean_part = float((2 * gbar @ X.T).var(ddof=1))
    V_scr_fluct_part = float(np.mean((2 * dg @ X.T).var(axis=1, ddof=1)))
    var_g = g.var(axis=0, ddof=1)
    V_diag = float(4 * np.sum(x**2 * var_g))
    V_diag_exch = float(4 * np.mean(x**2) * np.sum(var_g))
    V_scr_obs = float((2 * g_obs @ X.T).var(ddof=1))

    # per-pulsar share of pair-score variance
    w = np.zeros(n_psr)
    np.add.at(w, iu[0], var_g)
    np.add.at(w, iu[1], var_g)
    w_share = w / w.sum()
    top = np.argsort(w_share)[::-1][:8]

    # z spread: mean-variance mismatch alone vs with V_scr fluctuating
    z_fixed_scale = (S - S_scr.mean(1)) / np.sqrt(V_scr.mean())
    rho_v, p_v = spearmanr(var_g, np.abs(x))

    out = {
        "git_sha": common.git_sha(og.REPO_ROOT),
        "n_sims": args.n,
        "n_scrambles": int(X.shape[0]),
        "n_pairs": int(x.size),
        "V_data": float(V_data),
        "sd_data": float(np.sqrt(V_data)),
        "V_scr_mean_over_sims": float(V_scr.mean()),
        "sd_scr_rms_over_sims": float(np.sqrt(V_scr.mean())),
        "ratio_V_data_over_mean_V_scr": float(V_data / V_scr.mean()),
        "V_scr_split": {
            "mean_score_part": V_scr_mean_part,
            "fluctuation_part": V_scr_fluct_part,
            "sum": V_scr_mean_part + V_scr_fluct_part,
        },
        "V_data_split": {
            "diagonal_true_hd_weights": V_diag,
            "diagonal_exchangeable": V_diag_exch,
            "pair_covariance_remainder": float(V_data - V_diag),
        },
        "pair_var_vs_abs_hd_spearman": {"rho": float(rho_v), "p": float(p_v)},
        "z_sd": float(z.std(ddof=1)),
        "z_sd_fixed_scale": float(z_fixed_scale.std(ddof=1)),
        "sd_scr_q05_q50_q95": np.quantile(np.sqrt(V_scr), [0.05, 0.5, 0.95]).tolist(),
        "real_data_sd_scr": float(np.sqrt(V_scr_obs)),
        "real_data_offdiag_score_rms_over_sim_median": float(
            np.sqrt(np.mean(g_obs**2)) / np.median(np.sqrt(np.mean(g**2, axis=1)))
        ),
        "hd_offdiag_mean": float(x.mean()),
        "scramble_offdiag_mean_q05_q50_q95": np.quantile(
            X.mean(1), [0.05, 0.5, 0.95]
        ).tolist(),
        "pulsar_share_of_pair_variance_top8": {
            names[k]: float(w_share[k]) for k in top
        },
        "pulsar_share_top8_total": float(w_share[top].sum()),
    }
    path = og.WF / "results/stat/null/scramble_dispersion.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
