#!/usr/bin/env python
"""Task 3.5: pair scores of the headline Ḡ binned by angular separation (draft F5).

    NG15_INGEST_DIR=... python workflows/ng15_nb/stat/sim/pair_scores.py

Γ − I is symmetric with a zero diagonal, so the headline statistic splits over pulsar
pairs exactly:

    S̄ = Σᵢⱼ Ḡᵢⱼ (Γ − I)ᵢⱼ = Σ_{i<j} 2 Ḡˢᵢⱼ Γᵢⱼ,   Ḡˢ = (Ḡ + Ḡᵀ)/2,

with Ḡ the pooled mean of the 400 v3 probe draws' G (the archive Phase 1 wrote, hash
checked). The pair score is Ḡˢᵢⱼ (how much lnL rises per unit of correlation added to
that pair) and its contribution is 2 Ḡˢᵢⱼ Γ_HD,ᵢⱼ. Pairs are binned by the angle ζᵢⱼ
between the pulsars (positions from the ingest caches, the ones `union.hd_matrix` uses)
into 15 bins of near-equal pair count.

Gate: the binned contributions sum back to S̄ (scored by `orf_gradient.score` on the full
matrix) to 1e-10 absolute. Reported, not gated: per bin the mean pair score with its
standard error over the bin's pairs, the mean HD value, and whether their signs agree; the
least-squares HD amplitude of the pair scores. F5's caption claim has no number yet (§6).

Writes `results/stat/null/pair_scores.json` and the draft `results/stat/null/F5_draft.png`.
CPU only.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import opening_readout  # noqa: E402
import orf_gradient as og  # noqa: E402

RESULTS = og.WF / "results/stat/null"
N_BINS = 15
ATOL = 1e-10


def separations(names):
    import ingest

    caches = [ingest.load(og.DEFAULT_INGEST / f"{n}.npz") for n in names]
    th = np.array([c["theta"] for c in caches])
    ph = np.array([c["phi"] for c in caches])
    u = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    return np.arccos(np.clip(u @ u.T, -1.0, 1.0))


def main():
    import common

    full, _, G4, names, _, hd = opening_readout.load_inputs()
    if names != common.pulsars():
        raise SystemExit("G archive pulsar order differs from the manifest")
    G_bar = G4.reshape(-1, *G4.shape[-2:]).mean(axis=0)
    S_bar = float(og.score(G_bar[None], [hd])[0, 0])

    zeta = separations(names)
    i, j = np.triu_indices(len(names), k=1)
    Gs = 0.5 * (G_bar + G_bar.T)
    pair, gam, z = Gs[i, j], hd[i, j], zeta[i, j]
    contrib = 2.0 * pair * gam

    order = np.argsort(z, kind="stable")
    bins = np.array_split(order, N_BINS)
    rows = []
    for b in bins:
        rows.append(
            {
                "zeta_min_deg": float(np.degrees(z[b].min())),
                "zeta_max_deg": float(np.degrees(z[b].max())),
                "zeta_mean_deg": float(np.degrees(z[b].mean())),
                "n_pairs": int(b.size),
                "pair_score_mean": float(pair[b].mean()),
                "pair_score_se": float(pair[b].std(ddof=1) / np.sqrt(b.size)),
                "hd_mean": float(gam[b].mean()),
                "contribution": float(contrib[b].sum()),
                "sign_agrees_with_hd": bool(
                    np.sign(pair[b].mean()) == np.sign(gam[b].mean())
                ),
            }
        )
    binned_sum = float(sum(r["contribution"] for r in rows))
    amp = float(pair @ gam / (gam @ gam))
    out = {
        "spec": "spec/detection-statistic.md task 3.5",
        "inputs": {"G_archive": full["G_archive"], "draws": full["draws"]},
        "git_sha": common.git_sha(og.REPO_ROOT),
        "S_bar": S_bar,
        "n_pairs": int(pair.size),
        "n_bins": N_BINS,
        "binning": "equal pair count over sorted angular separation",
        "binned_sum": binned_sum,
        "sum_minus_S_bar": binned_sum - S_bar,
        "atol": ATOL,
        "pass": bool(abs(binned_sum - S_bar) <= ATOL),
        "G_bar_asymmetry_max_abs": float(np.max(np.abs(G_bar - G_bar.T))),
        "reported_only": {
            "hd_lsq_amplitude_of_pair_scores": amp,
            "n_bins_sign_agrees_with_hd": int(
                sum(r["sign_agrees_with_hd"] for r in rows)
            ),
            "pair_score_vs_hd_pearson": float(np.corrcoef(pair, gam)[0, 1]),
        },
        "bins": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "pair_scores.json").write_text(json.dumps(out, indent=2) + "\n")
    plot(rows, amp)
    print(json.dumps({k: v for k, v in out.items() if k != "bins"}, indent=2))
    if not out["pass"]:
        raise SystemExit("STOP: binned pair scores do not sum back to S_bar")


def plot(rows, amp):
    """Draft F5 (not the paper figure): binned mean pair score with the scaled HD curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from argus import gravitational_waves

    x = np.array([r["zeta_mean_deg"] for r in rows])
    y = np.array([r["pair_score_mean"] for r in rows])
    e = np.array([r["pair_score_se"] for r in rows])
    grid = np.linspace(1e-3, np.pi, 400)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.errorbar(x, y, yerr=e, fmt="o", ms=4, color="C0", label="binned pair score")
    ax.plot(
        np.degrees(grid),
        amp * np.asarray(gravitational_waves.hellings_downs(grid)),
        color="C3",
        label="HD × least-squares amplitude",
    )
    ax.set_xlabel("angular separation (deg)")
    ax.set_ylabel(r"$\bar G^{\rm s}_{ij}$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "F5_draft.png", dpi=150)


if __name__ == "__main__":
    main()
