#!/usr/bin/env python
"""T1's amplitude row: Argus, Discovery-OU and NANOGrav in one convention (tasks 4.2, 4.3).

    python workflows/ng15_nb/stat/amplitude/amplitude.py

Task 4.2. The Argus amplitude is the pivot log-PSD (``log10_pivot_psd``: the ridge basis's
TWO-sided density at the pivot, 6.3376e-09 Hz) over the 400 v3 probe draws at ε = 0. We
report its 5/50/95 % per chain and pooled. The draws are unconverged, so these are draw
quantiles, not a posterior (spec §12, 2026-12-14 (b)). Percentiles use numpy's default
linear interpolation, as N2 does. Two checks:
- the same quantiles recomputed through ``array/probe3_criteria.load`` agree to 1e-12;
- the pivot re-derived from the stored (``log10_ha``, ``log10_gamma_a``) at the
  config's pivot frequency agrees with the stored pivot. This confirms the pivot
  frequency and ``ou_psd``'s ridge conversion against the library's.

Task 4.3. The convention is the parent's N2 convention (spec/spec.md task 1.6,
``reference/kernel_systematic.py``): the log10 ONE-sided residual PSD of the common process
(s²/Hz) at f = 1/(5 yr), and at 1/T as context. N2 notes that log10 A and h_a do not
compare across kernels; the PSD does. Each source goes through its own spectral model:
- Argus and Discovery-OU: ``ou_psd.gw_psd_onesided(f, pivot, γa)`` per draw. That is
  pivot + log10 2 at the pivot itself, and differs by ~1e-6 dex at the exact 1/(5 yr);
- NANOGrav: A_HD,13/3 = 2.4 (+0.7, −0.6) × 10⁻¹⁵ (median and 90 % interval;
  Agazie et al. 2023, ApJL 951, L8, as recorded in the N2 note) through a γ = 13/3
  power law. That map is monotone, so the interval maps end to end.
The verify clause: this script's conversion, run on the v1-box runs N2 used, reproduces
``results/n2_psd.json`` (median, 16th, 84th percentiles) to 1e-12. That covers the OU
path (ou14 and ou30, ε = 0 and 1) and the PL path (the pl13 run's log10 A draws through
the γ = 13/3 power law → the pl13 row; its A percentiles → N2's A_HD,13/3).

Overlap rule (T1's caption claim), fixed before any Argus number was read: the pooled
5–95 % draw range of the Argus PSD at 1/(5 yr) intersects the published 90 % interval
mapped to the same frequency.

The Discovery row is the v3-box ε = 0 rung (same box and ε as the Argus draws); ε = 1 is
quoted beside it because the published amplitude is an HD fit. Comparison only (spec D3):
nothing here feeds any Argus computation.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
WF = REPO_ROOT / "workflows/ng15_nb"
sys.path.insert(0, str(WF / "reference"))
sys.path.insert(0, str(WF / "array"))
import ou_psd  # noqa: E402

RESULTS = WF / "results/stat/amplitude"
INPUTS_JSON = WF / "results/stat/inputs.json"
N2_JSON = WF / "results/n2_psd.json"
# The Discovery outputs are gitignored and live in the main checkout only.
MAIN_OUTPUTS = Path("/fred/oz022/tkimpson/Argus/workflows/ng15_nb/outputs")

YR_S = 365.25 * 86400.0
FYR = 1.0 / YR_S
F_5YR = 1.0 / (5.0 * YR_S)
GAMMA_13_3 = 13.0 / 3.0
PIVOT_F_HZ = 6.3376e-09  # configs/frozen/ng15_nb_v3.ini gw_pivot_freq_hz
QUANTILES = (5, 50, 95)
LOG10_2 = math.log10(2.0)
PUBLISHED = {
    "source": "Agazie et al. 2023, ApJL 951, L8 (NANOGrav 15-yr GWB), as recorded in "
    "workflows/ng15_nb/notes/N2_kernel_systematic.md",
    "model": "HD, power law with gamma fixed at 13/3, reference frequency 1/yr",
    "A_median": 2.4e-15,
    "A_p05": 2.4e-15 - 0.6e-15,
    "A_p95": 2.4e-15 + 0.7e-15,
    "interval": "90 % credible",
}
# Sha-256 of the gitignored Discovery runs read here (the v3 ε = 0 one is also in
# results/stat/inputs.json).
DISCOVERY_RUNS = {
    "ng15nb_ou14_v3_eps000": "d66ddc697da27246ecaed7cf64561ac07696a67175607b738cc895125813d49c",
    "ng15nb_ou14_v3_eps100": "7716bfa5f8fa7a4bcb8a727f1f9c94a35054be303d8da78cfc535a751e2019e0",
}
N2_OU_RUNS = (
    "ng15nb_ou14_eps000",
    "ng15nb_ou14_eps100",
    "ng15nb_ou30_eps000",
    "ng15nb_ou30_eps100",
)
N2_TOL = 1e-12
REPRO_TOL = 1e-12


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pl_psd_onesided(f, log10_a, gamma):
    """One-sided residual PSD of an enterprise/Discovery power law (s²/Hz)."""
    return (
        10.0 ** (2.0 * log10_a)
        / (12.0 * math.pi**2)
        * FYR ** (gamma - 3.0)
        * f ** (-gamma)
    )


def log10_pivot_from_ha(log10_ha, log10_gamma_a, pivot_f=PIVOT_F_HZ):
    """Invert ``ou_psd.log10_ha_from_pivot``: the two-sided pivot log-PSD."""
    ga = 10.0**log10_gamma_a
    wp = 2.0 * math.pi * pivot_f
    return (
        2.0 * log10_ha
        - ou_psd.LOG10_12
        - 2.0 * math.log10(wp)
        - np.log10(ga**2 + wp**2)
        + log10_gamma_a
    )


def quantiles(x, qs=QUANTILES):
    return dict(zip((f"q{q:02d}" for q in qs), np.percentile(x, qs).tolist()))


def per_chain_and_pooled(x, qs=QUANTILES):
    """x has shape (chain, draw)."""
    return {
        "per_chain": [quantiles(row, qs) for row in x],
        "pooled": quantiles(x.ravel(), qs),
    }


def argus_draws():
    """Pivot, γa and stored h_a of the v3 probe, read with h5py and hash-checked."""
    rec = json.loads(INPUTS_JSON.read_text())["inputs"]["v3_probe_eps000"]
    nc = Path(rec["path"])
    digest = sha256(nc)
    if digest != rec["sha256"]:
        raise SystemExit(f"{nc}: sha256 {digest} != recorded {rec['sha256']}")
    with h5py.File(nc, "r") as f:
        post = f["posterior"]
        if not np.all(post["orf_epsilon"][...] == 0.0):
            raise SystemExit(f"{nc} is not an ε = 0 run")
        d = {k: post[k][...] for k in ("log10_pivot_psd", "log10_gamma_a", "log10_ha")}
    return nc, digest, d


def discovery_draws(run, expected_sha=None):
    """(pivot, γa) of a Discovery OU run (chain, draw), from the main checkout's outputs."""
    nc = MAIN_OUTPUTS / run / "samples.nc"
    digest = sha256(nc)
    if expected_sha is not None and digest != expected_sha:
        raise SystemExit(f"{nc}: sha256 {digest} != recorded {expected_sha}")
    with h5py.File(nc, "r") as f:
        post = f["posterior"]
        pv, ga = post["gw_log10_pivot_psd"][...], post["gw_log10_gamma_a"][...]
    return nc, digest, pv, ga


def log10_onesided(pv, ga, freqs):
    return {
        name: np.log10(ou_psd.gw_psd_onesided(f, pv, ga)) for name, f in freqs.items()
    }


def check_n2(freqs):
    """Reproduce results/n2_psd.json with this script's conversion (task 4.3's verify)."""
    n2 = json.loads(N2_JSON.read_text())
    rows, worst = {}, 0.0
    for run in N2_OU_RUNS:
        nc, digest, pv, ga = discovery_draws(run)
        psd = log10_onesided(pv.ravel(), ga.ravel(), freqs)
        row = {"path": str(nc), "sha256": digest}
        for name in freqs:
            lo, med, hi = np.percentile(psd[name], [16, 50, 84])
            ref = n2["runs"][run][name]
            diff = max(
                abs(med - ref["median"]), abs(lo - ref["lo68"]), abs(hi - ref["hi68"])
            )
            worst = max(worst, diff)
            row[name] = {
                "median": float(med),
                "lo68": float(lo),
                "hi68": float(hi),
                "max_abs_diff": float(diff),
            }
        rows[run] = row
    # PL path: the pl13 run's log10 A draws through the γ = 13/3 power law, per draw.
    nc = MAIN_OUTPUTS / "ng15nb_pl13_eps100/samples.nc"
    with h5py.File(nc, "r") as f:
        log10_a = f["posterior"]["gw_log10_A"][...].ravel()
    pl = {"path": str(nc), "sha256": sha256(nc)}
    for name, f in freqs.items():
        lo, med, hi = np.percentile(
            np.log10(pl_psd_onesided(f, log10_a, GAMMA_13_3)), [16, 50, 84]
        )
        ref = n2["runs"]["ng15nb_pl13_eps100"][name]
        diff = max(
            abs(med - ref["median"]), abs(lo - ref["lo68"]), abs(hi - ref["hi68"])
        )
        worst = max(worst, diff)
        pl[name] = {
            "median": float(med),
            "lo68": float(lo),
            "hi68": float(hi),
            "max_abs_diff": float(diff),
        }
    rows["ng15nb_pl13_eps100"] = pl
    # The same run's A percentiles (N2's C3 amplitude), to show the A ↔ PSD map is the one
    # applied to the published interval below.
    a_ref = n2["A_HD_13_3"]
    a_q = dict(zip(("p05", "p50", "p95"), np.percentile(10.0**log10_a, [5, 50, 95])))
    a_diff = float(max(abs(a_q[k] - a_ref[k]) / a_ref[k] for k in a_q))
    worst_a = a_diff
    for name in freqs:
        if abs(freqs[name] - n2["freqs_hz"][name]) > 1e-12 * n2["freqs_hz"][name]:
            raise SystemExit(f"frequency {name} differs from n2_psd.json")
    return {
        "tolerance": N2_TOL,
        "max_abs_diff_dex": float(worst),
        "A_HD_13_3_p05_p50_p95_max_rel_diff": worst_a,
        "pass": bool(worst <= N2_TOL and worst_a <= N2_TOL),
        "runs": rows,
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    n2 = json.loads(N2_JSON.read_text())
    T_s = n2["T_yr"] * YR_S
    freqs = {"1/(5 yr)": F_5YR, "1/T": 1.0 / T_s}

    # ---- 4.2: Argus pivot quantiles, two ways -------------------------------------
    nc, digest, d = argus_draws()
    pv, ga = d["log10_pivot_psd"], d["log10_gamma_a"]
    assert pv.shape == (4, 100), pv.shape
    pivot_q = per_chain_and_pooled(pv)

    import probe3_criteria  # noqa: E402  (h5py loader, independent of argus_draws)

    _, d2, _ = probe3_criteria.load(nc.parent)
    pivot_q2 = per_chain_and_pooled(d2["log10_pivot_psd"])
    flat1 = [v for q in pivot_q["per_chain"] + [pivot_q["pooled"]] for v in q.values()]
    flat2 = [
        v for q in pivot_q2["per_chain"] + [pivot_q2["pooled"]] for v in q.values()
    ]
    repro = float(np.max(np.abs(np.subtract(flat1, flat2))))
    pivot_from_ha = log10_pivot_from_ha(d["log10_ha"], ga)
    pivot_rederive = float(np.max(np.abs(pivot_from_ha - pv)))
    ha_from_pivot = float(
        np.max(np.abs(ou_psd.log10_ha_from_pivot(pv, ga) - d["log10_ha"]))
    )

    # ---- 4.3: one convention --------------------------------------------------------
    n2_check = check_n2(freqs)

    rows = {}
    a_psd = log10_onesided(pv, ga, freqs)
    rows["argus_v3_probe_eps000"] = {
        "label": "Argus, 4 x 100 v3 probe draws at eps = 0: unconverged draws, not a posterior",
        "path": str(nc),
        "sha256": digest,
        "n_draws": int(pv.size),
        "log10_onesided_psd": {
            name: per_chain_and_pooled(x) for name, x in a_psd.items()
        },
        "log10_onesided_at_pivot_pooled": quantiles(pv.ravel() + LOG10_2),
        "log10_gamma_a_pooled": quantiles(ga.ravel()),
    }
    for run, sha in DISCOVERY_RUNS.items():
        dnc, ddig, dpv, dga = discovery_draws(run, sha)
        dpsd = log10_onesided(dpv, dga, freqs)
        rows[f"discovery_{run}"] = {
            "label": f"Discovery OU-14 v3 box, {run[-6:]} rung, 4 x 1000 NUTS draws "
            "(reference pipeline; comparison only)",
            "path": str(dnc),
            "sha256": ddig,
            "n_draws": int(dpv.size),
            "log10_onesided_psd": {
                name: per_chain_and_pooled(x) for name, x in dpsd.items()
            },
            "log10_two_sided_pivot_pooled": quantiles(dpv.ravel()),
            "log10_gamma_a_pooled": quantiles(dga.ravel()),
        }
    pub = {
        name: {
            k: math.log10(pl_psd_onesided(f, math.log10(PUBLISHED[a]), GAMMA_13_3))
            for k, a in (("q05", "A_p05"), ("q50", "A_median"), ("q95", "A_p95"))
        }
        for name, f in freqs.items()
    }
    rows["published"] = dict(PUBLISHED, log10_onesided_psd=pub)

    # ---- the overlap (T1's caption claim), rule fixed in the docstring ------------
    a5 = rows["argus_v3_probe_eps000"]["log10_onesided_psd"]["1/(5 yr)"]["pooled"]
    p5 = pub["1/(5 yr)"]
    overlap = a5["q05"] <= p5["q95"] and p5["q05"] <= a5["q95"]

    out = {
        "spec": "spec/detection-statistic.md tasks 4.2, 4.3",
        "convention": "log10 one-sided residual PSD of the common process, s^2/Hz, "
        "at f = 1/(5 yr) (and 1/T); the parent's N2 convention",
        "freqs_hz": freqs,
        "T_yr": n2["T_yr"],
        "percentiles": "numpy default (linear interpolation)",
        "task_4_2": {
            "quantity": "log10_pivot_psd: TWO-sided OU density at the pivot 6.3376e-09 Hz",
            "label": "unconverged draws, not a posterior",
            "path": str(nc),
            "sha256": digest,
            **pivot_q,
            "verify": {
                "recomputed_via": "array/probe3_criteria.load (h5py)",
                "max_abs_diff": repro,
                "tolerance": REPRO_TOL,
                "pass": bool(repro <= REPRO_TOL),
                "pivot_from_stored_log10_ha_max_abs_diff": pivot_rederive,
                "ou_psd_log10_ha_from_pivot_vs_stored_max_abs_diff": ha_from_pivot,
            },
        },
        "task_4_3": {
            "n2_reproduction": n2_check,
            "rows": rows,
            "overlap_rule": "pooled 5-95 % Argus draw range at 1/(5 yr) intersects the "
            "published 90 % interval mapped to 1/(5 yr)",
            "argus_q05_q95_1_5yr": [a5["q05"], a5["q95"]],
            "published_p05_p95_1_5yr": [p5["q05"], p5["q95"]],
            "overlap": bool(overlap),
        },
    }
    (RESULTS / "amplitude.json").write_text(json.dumps(out, indent=2) + "\n")

    print(f"4.2 pivot (two-sided) pooled 5/50/95: {pivot_q['pooled']}")
    for c, q in enumerate(pivot_q["per_chain"]):
        print(f"    chain {c}: {q}")
    print(f"    probe3_criteria recompute max |diff| {repro:.2e} (tol {REPRO_TOL})")
    print(f"    pivot from stored log10_ha: max |diff| {pivot_rederive:.2e}")
    print(f"4.3 N2 reproduction max |diff| {n2_check['max_abs_diff_dex']:.2e} dex")
    for key, row in rows.items():
        q = row["log10_onesided_psd"]["1/(5 yr)"]
        q = q.get("pooled", q)
        print(f"    {key:38s} 1/(5 yr): {q['q05']:.3f} {q['q50']:.3f} {q['q95']:.3f}")
    print(f"    overlap: {overlap}")
    if not (out["task_4_2"]["verify"]["pass"] and n2_check["pass"]):
        raise SystemExit("a verify clause failed")


if __name__ == "__main__":
    main()
