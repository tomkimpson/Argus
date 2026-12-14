#!/usr/bin/env python
"""Evidence for the §9 remainder question (detection-statistic spec, task 3.2, design step).

    NG15_INGEST_DIR=... python workflows/ng15_nb/stat/sim/remainder_check.py

The compressed likelihood carries, per pulsar, the β-only remainder of the whitened,
DMX- and state-projected TOAs as accumulators (A₀, b₀, c₀) (`compress.compress_pulsar`).
Under the compression's own model (state linear in each cell, assumption A1) the whitened
TOAs are z̃ = (state directions) + D̃d + M̃β + ξ with ξ ~ N(0, I), and the remainder is
r = P⊥ z̃ = R β + P⊥ ξ, where P⊥ projects out the cell's DMX, ŝ and v̂ directions and
R = P⊥ M̃ (in the kept β' basis). At β = 0 (the diffuse prior makes lnL invariant to β):

    b₀ = Rᵀ P⊥ ξ ~ N(0, A₀),   A₀ = RᵀR (design only),
    c₀ = |P⊥ ξ|² ~ χ²_{n_rem},   n_rem = n_TOA − Σ_c (k_c + 1_ŝ + 1_v̂),

with k_c the cell's DMX columns, and b₀, c₀ independent of the scalars' noise (orthogonal
directions of the same white ξ). Writing R = U√w Vᵀ, b₀ = V√w ξ_K and
c₀ = |ξ_K|² + χ²_{n_rem − K} with the same ξ_K ~ N(0, I_K): a draw needs only A₀'s
eigendecomposition and n_rem. A₀ alone is badly conditioned (eigenvalues 1e-26 … 1e-12
on J0557+1551; the compression's basis makes the *total* timing information, remainder
plus scalars, the identity), so b₀'s covariance is checked only in A₀'s eigen-directions
with w > 1e-8 of that unit scale; the rest carry no weight in bᵀA⁻¹b. So the remainder can be redrawn exactly from the design,
with no real residual read. This script checks that claim empirically: it simulates raw
white-noise TOAs (fixed white + ECORR, the compression's N) for two small pulsars,
recompresses each with `compress_pulsar` unchanged, and compares the moments of b₀, c₀ and
ŝ, v̂ with the closed forms. `invariance_check` shows, deterministically, that the
remainder does not see a state linear in each cell and that lnL does not see the timing
model (so a simulation may set β = 0). It also times one full 67-pulsar compression (option B's
per-simulation compression cost if raw TOAs were simulated and recompressed) and records
how much timing information each pulsar's remainder holds, i.e. whether b₀ matters.

Writes `results/stat/null/design_remainder.json`. CPU only.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import orf_gradient as og  # noqa: E402

import common  # noqa: E402
import compress  # noqa: E402
import ingest  # noqa: E402

OUT = og.WF / "results/stat/null/design_remainder.json"
CASES = {"J1022+1001": 1000, "J0406+3039": 1000, "J1705-1903": 1000}
INVARIANCE = ("J1022+1001", "J1705-1903", "B1855+09")
SEED = 20261214


def raw_noise_cholesky(cache, cell):
    """Per-cell lower Cholesky of the compression's fixed N (white + ECORR)."""
    out = {}
    for c in np.unique(cell):
        idx = np.nonzero(cell == c)[0]
        out[c] = (
            idx,
            compress._noise_cholesky(
                cache["white_var"][idx], cache["ecorr_epoch"][idx], cache["ecorr_var"]
            ),
        )
    return out


def n_remainder(cache, comp):
    """n_TOA − Σ_c (DMX columns in c + ŝ + v̂) (epoch cells: no DMX columns projected)."""
    n_dmx = int(comp["timing_cols"].size - comp["timing_cols"].sum())
    n_scal = int(comp["has_scalar"].sum() + comp["has_velocity"].sum())
    return int(cache["toas"].size - n_dmx - n_scal)


def total_information(comp):
    """A₀ + the scalars' mᵀm/σ²: the identity by the compression's basis choice."""
    has, hv = comp["has_scalar"], comp["has_velocity"]
    m = comp["m"][has] / np.sqrt(comp["sigma2"][has])[:, None]
    mv = comp["m_v"][hv] / np.sqrt(comp["sigma2_v"][hv])[:, None]
    return comp["accum0"][0] + m.T @ m + mv.T @ mv


W_MIN = 1e-8


def check_pulsar(name, n_sim, rng):
    cache = ingest.load(og.DEFAULT_INGEST / f"{name}.npz")
    per_epoch = common.uses_epoch_cells(name)
    ref = compress.compress_pulsar(cache, per_epoch=per_epoch)
    A0 = ref["accum0"][0]
    n_rem = n_remainder(cache, ref)
    tot = total_information(ref)
    chol = raw_noise_cholesky(cache, ref["cell"])
    w, V = np.linalg.eigh(A0)
    keep = w > W_MIN
    whiten = V[:, keep] / np.sqrt(w[keep])  # b₀ → N(0, I) in these directions

    has, hv = ref["has_scalar"], ref["has_velocity"]
    q, r, u, s_n, v_n, t = [], [], [], [], [], []
    for _ in range(n_sim):
        z = np.zeros(cache["toas"].size)
        for idx, L in chol.values():
            z[idx] = L @ rng.standard_normal(idx.size)
        t0 = time.perf_counter()
        comp = compress.compress_pulsar(dict(cache, residuals=z), per_epoch=per_epoch)
        t.append(time.perf_counter() - t0)
        # the design side must not depend on z
        assert np.array_equal(comp["accum0"][0], A0)
        b0, c0 = comp["accum0"][1][:, 0], comp["accum0"][2]
        u.append(whiten.T @ b0)
        q.append(u[-1] @ u[-1])
        r.append(c0)
        s_n.append(comp["s_hat"][has] / np.sqrt(comp["sigma2"][has]))
        v_n.append(comp["v_hat"][hv] / np.sqrt(comp["sigma2_v"][hv]))
    q, r, u = np.array(q), np.array(r), np.array(u)
    s_n, v_n = np.array(s_n), np.array(v_n)
    # independence: |corr| of c₀ and of each whitened b₀ component with each scalar
    scal = np.column_stack([s_n, v_n])
    cz = lambda a, B: np.corrcoef(np.column_stack([a, B]), rowvar=False)[0, 1:]  # noqa
    corr_r_scal = np.abs(cz(r, scal))
    corr_u_scal = np.abs(np.corrcoef(np.column_stack([u, scal]), rowvar=False))[
        : u.shape[1], u.shape[1] :
    ]
    cov_u = np.cov(u, rowvar=False)
    return {
        "n_toa": int(cache["toas"].size),
        "per_epoch": per_epoch,
        "n_sim": n_sim,
        "K_timing": int(A0.shape[0]),
        "A0_eigenvalues_min_max": [float(w.min()), float(w.max())],
        "total_information_minus_I_max_abs": float(
            np.max(np.abs(tot - np.eye(len(tot))))
        ),
        "n_tested_directions_w_gt_1e-8": int(keep.sum()),
        "n_remainder": n_rem,
        "b0_whitened": {
            "note": "u = w^(-1/2) V^T b0 (A0 eigen-directions with w > 1e-8) ~ N(0, I)",
            "max_abs_mean_x_sqrt_nsim": float(
                np.max(np.abs(u.mean(0))) * np.sqrt(n_sim)
            ),
            "diag_var_mean": float(np.mean(np.diag(cov_u))),
            "diag_var_min_max": [
                float(np.min(np.diag(cov_u))),
                float(np.max(np.diag(cov_u))),
            ],
            "offdiag_abs_max": float(np.max(np.abs(cov_u - np.diag(np.diag(cov_u))))),
            "expected_sampling_sd_of_var": float(np.sqrt(2.0 / n_sim)),
        },
        "q_u_squared": {
            "expected_mean_var": [int(keep.sum()), 2 * int(keep.sum())],
            "mean": float(q.mean()),
            "var": float(q.var(ddof=1)),
        },
        "c0": {
            "expected_mean_var_chi2_n_rem": [n_rem, 2 * n_rem],
            "mean": float(r.mean()),
            "var": float(r.var(ddof=1)),
            "mean_z": float((r.mean() - n_rem) / np.sqrt(2 * n_rem / n_sim)),
        },
        "scalars_normalised": {
            "s_var_mean": float(s_n.var(0, ddof=1).mean()),
            "v_var_mean": float(v_n.var(0, ddof=1).mean()) if v_n.size else None,
            "n_s": int(s_n.shape[1]),
            "n_v": int(v_n.shape[1]),
        },
        "independence": {
            "max_abs_corr_c0_vs_scalars": float(corr_r_scal.max()),
            "max_abs_corr_b0whitened_vs_scalars": float(corr_u_scal.max()),
            "n_pairs_b0_vs_scalars": int(corr_u_scal.size),
            "null_sd_of_corr": float(1 / np.sqrt(n_sim)),
            "expected_max_abs_corr_b0_pairs": float(
                np.sqrt(2 * np.log(2 * corr_u_scal.size) / n_sim)
            ),
        },
        "compress_s_mean": float(np.mean(t)),
    }


def invariance_check(name, rng):
    """The remainder is blind to the state and lnL is blind to the timing model (exact).

    Adds a random per-cell a_c + b_c (t − t_w) (a_c only for epoch cells) to white-noise
    residuals and recompresses: b₀, c₀ must not move, and ŝ, v̂ must shift by exactly a_c,
    b_c. Then adds M β (every timing and DMX column): the compressed lnL
    (`compressed_dense_loglike`, at a state covariance K = k I) must not move, which is why
    a simulation can set β = 0.
    """
    cache = ingest.load(og.DEFAULT_INGEST / f"{name}.npz")
    per_epoch = common.uses_epoch_cells(name)
    ref = compress.compress_pulsar(cache, per_epoch=per_epoch)
    chol = raw_noise_cholesky(cache, ref["cell"])
    z0 = np.zeros(cache["toas"].size)
    for idx, L in chol.values():
        z0[idx] = L @ rng.standard_normal(idx.size)
    scale = float(np.std(z0))
    n_cells = ref["s_hat"].size
    a = scale * rng.standard_normal(n_cells)
    b = 0.0 if per_epoch else scale / 86400.0 * rng.standard_normal(n_cells)
    cell = ref["cell"]
    tau = cache["toas"] - ref["t_weighted"][cell]
    z1 = z0 + a[cell] + (0.0 if per_epoch else b[cell] * tau)
    c0_, c1_ = (
        compress.compress_pulsar(dict(cache, residuals=z), per_epoch=per_epoch)
        for z in (z0, z1)
    )
    has, hv = ref["has_scalar"], ref["has_velocity"]
    b0_0, b0_1 = c0_["accum0"][1][:, 0], c1_["accum0"][1][:, 0]
    out = {
        "per_epoch": per_epoch,
        "n_cells": int(n_cells),
        "n_cells_no_scalar": int((~has).sum()),
        "n_cells_scalar_no_velocity": int((has & ~hv).sum()),
        "state_b0_max_abs_change_over_max_abs": float(
            np.max(np.abs(b0_1 - b0_0)) / np.max(np.abs(b0_0))
        ),
        "state_c0_rel_change": float(
            abs(c1_["accum0"][2] - c0_["accum0"][2]) / c0_["accum0"][2]
        ),
        "state_s_hat_shift_minus_a_max_over_sigma": float(
            np.max(
                np.abs(c1_["s_hat"][has] - c0_["s_hat"][has] - a[has])
                / np.sqrt(ref["sigma2"][has])
            )
        ),
    }
    if not per_epoch:
        out["state_v_hat_shift_minus_b_max_over_sigma_v"] = float(
            np.max(
                np.abs(c1_["v_hat"][hv] - c0_["v_hat"][hv] - b[hv])
                / np.sqrt(ref["sigma2_v"][hv])
            )
        )
    # timing model (incl. DMX), β drawn at the size of each column's fit uncertainty
    M = cache["M"]
    beta = scale * rng.standard_normal(M.shape[1]) / np.sqrt(np.sum(M**2, axis=0))
    beta *= np.sqrt(M.shape[0])
    c2_ = compress.compress_pulsar(
        dict(cache, residuals=z0 + M @ beta), per_epoch=per_epoch
    )
    nK = 2 * n_cells if not per_epoch else n_cells
    lnl = [
        compress.compressed_dense_loglike(c, (k * scale) ** 2 * np.eye(nK))
        for k in (0.1, 1.0)
        for c in (c0_, c2_)
    ]
    out["timing_lnL_change_nat"] = [float(lnl[1] - lnl[0]), float(lnl[3] - lnl[2])]
    out["timing_lnL_values"] = [float(v) for v in lnl]
    out["timing_beta_shift_in_residual_sd"] = float(np.std(M @ beta) / scale)
    return out


def survey_full_array():
    """Time one 67-pulsar compression; how much timing information each remainder holds."""
    names = common.pulsars()
    epoch = set(json.loads(common.EPOCH_RULE.read_text())["needs_epoch_cells"])
    caches = [ingest.load(og.DEFAULT_INGEST / f"{n}.npz") for n in names]
    t0 = time.perf_counter()
    comps = [
        compress.compress_pulsar(c, per_epoch=n in epoch) for n, c in zip(names, caches)
    ]
    wall = time.perf_counter() - t0
    per = {}
    for n, c, comp in zip(names, caches, comps):
        w = np.linalg.eigvalsh(comp["accum0"][0])
        per[n] = {
            "K": int(w.size),
            "A0_eig_max": float(w.max()),
            "n_eig_gt_1e-3": int((w > 1e-3).sum()),
            "n_remainder": n_remainder(c, comp),
        }
    return {
        "note": "A0 eigenvalues on the unit scale of the total timing information",
        "n_pulsars": len(names),
        "n_toa_total": int(sum(c["toas"].size for c in caches)),
        "n_remainder_total": int(sum(v["n_remainder"] for v in per.values())),
        "compress_all_s": wall,
        "n_pulsars_A0_eig_max_gt_0.1": int(
            sum(v["A0_eig_max"] > 0.1 for v in per.values())
        ),
        "per_pulsar": per,
    }


def main():
    rng = np.random.default_rng(SEED)
    out = {
        "spec": "spec/detection-statistic.md §9 remainder question, task 3.2 design",
        "seed": SEED,
        "git_sha": common.git_sha(og.REPO_ROOT),
        "invariance": {n: invariance_check(n, rng) for n in INVARIANCE},
        "pulsars": {n: check_pulsar(n, k, rng) for n, k in CASES.items()},
        "full_array": survey_full_array(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
