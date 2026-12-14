#!/usr/bin/env python
"""F6 diagnostic: lnL(Argus) on Discovery OU-14 v3 ε = 0 draws (task 4.4).

    python workflows/ng15_nb/stat/amplitude/discovery_lnl.py check
    python workflows/ng15_nb/stat/amplitude/discovery_lnl.py full [--batch 32]
    python workflows/ng15_nb/stat/amplitude/discovery_lnl.py readout

DIAGNOSTIC ONLY (spec D3, F6). It reads Discovery draws and writes only to
`results/stat/amplitude/diag_discovery/`, which no other task reads. Nothing here feeds an
Argus result.

The two pipelines sample the same parameters in the same basis: per pulsar
(log10 σp, log10 γp) and for the common process the ridge pair (two-sided pivot log-PSD
at 6.3376e-09 Hz, log10 γa). Discovery's likelihood takes log10 σr = log10 σp − log10 f0
(`reference/run_rung.py::Sampler.to_params`); Argus's filter takes
p = [log10 h_a, log10 γa, log10 σp (67), log10 γp (67)] with h_a derived from the pivot
(`reference/ou_psd.log10_ha_from_pivot`, equal to the library's ridge conversion: see
`amplitude.py`'s check on the Argus probe). The verify clause: 5 draws round-trip
Discovery sites → Discovery likelihood parameters → Argus p → Discovery likelihood
parameters to 1e-10, and Argus p → Discovery → Argus p likewise. The round trip cannot catch
a σp/γp swap, so `check` also compares the derived log10 h_a with Discovery's stored
`gw_log10_ha`, asserts the pulsar order, and evaluates Argus at 3 of its own probe draws
against their stored lnL.

Draws: every second draw of each of the 4 chains (4 × 500 = 2000), indices saved.
Both lnL values are at ε = 0 and carry each pipeline's own constant, so only the spread of
Δ = lnL(Argus) − lnL(Discovery) means anything, not its mean.

`readout` (CPU) reports the spread of Δ (sd, 5/50/95 %, per-chain means) and its Spearman
rank correlation with a covariate list fixed here before the run: the GW pivot and γa,
each pulsar's log10 σp and log10 γp, and Discovery's own lnL; plus the linear R² of Δ on the
top-ranked pulsar's (σp, γp).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import amplitude as amp  # noqa: E402

OUT = amp.RESULTS / "diag_discovery"
RUN = "ng15nb_ou14_v3_eps000"
NC = amp.MAIN_OUTPUTS / RUN / "samples.nc"
F0_CATALOG = amp.REPO_ROOT / "data/ng15_nb/f0_catalog.json"
THIN = 2
ROUND_TRIP_TOL = 1e-10
ROUND_TRIP_DRAWS = [(0, 0), (1, 250), (2, 499), (3, 123), (0, 777)]
ARGUS_CHECK_DRAWS = [(0, 0), (1, 50), (3, 99)]


# ---- the parameter mapping (numpy only) --------------------------------------------
def log10_f0(names):
    cat = json.loads(F0_CATALOG.read_text())["f0_hz"]
    return np.array([np.log10(cat[n]) for n in names])


def sites_to_discovery_params(sites, lf0):
    """Sampled sites → Discovery likelihood arguments (as `Sampler.to_params`)."""
    return {
        "gw_log10_pivot_psd": sites["gw_log10_pivot_psd"],
        "gw_log10_gamma_a": sites["gw_log10_gamma_a"],
        "red_noise_log10_sigma_r": sites["log10_sigma_p"] - lf0,
        "red_noise_log10_gamma_p": sites["log10_gamma_p"],
    }


def discovery_params_to_argus(dp, lf0):
    """Discovery likelihood arguments → Argus p = [log10 h_a, log10 γa, σp, γp] (…, 2 + 2N)."""
    ga = dp["gw_log10_gamma_a"]
    ha = amp.ou_psd.log10_ha_from_pivot(dp["gw_log10_pivot_psd"], ga)
    return np.concatenate(
        [
            np.asarray(ha)[..., None],
            np.asarray(ga)[..., None],
            dp["red_noise_log10_sigma_r"] + lf0,
            dp["red_noise_log10_gamma_p"],
        ],
        axis=-1,
    )


def argus_to_discovery_params(p, lf0):
    n = lf0.shape[0]
    ga = p[..., 1]
    return {
        "gw_log10_pivot_psd": amp.log10_pivot_from_ha(p[..., 0], ga),
        "gw_log10_gamma_a": ga,
        "red_noise_log10_sigma_r": p[..., 2 : 2 + n] - lf0,
        "red_noise_log10_gamma_p": p[..., 2 + n : 2 + 2 * n],
    }


def max_abs_diff(a, b):
    return max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in a)


def round_trip(sites, lf0):
    """Max |Δ| over both round trips for the draws in `sites`."""
    dp = sites_to_discovery_params(sites, lf0)
    p = discovery_params_to_argus(dp, lf0)
    back = argus_to_discovery_params(p, lf0)
    p2 = discovery_params_to_argus(back, lf0)
    return {
        "discovery_argus_discovery": max_abs_diff(dp, back),
        "argus_discovery_argus": float(np.max(np.abs(p2 - p))),
    }


# ---- Discovery draws -----------------------------------------------------------------
def load_discovery():
    expected = amp.DISCOVERY_RUNS[RUN]
    digest = amp.sha256(NC)
    if digest != expected:
        raise SystemExit(f"{NC}: sha256 {digest} != recorded {expected}")
    with h5py.File(NC, "r") as f:
        post = f["posterior"]
        if not np.all(post["orf_epsilon"][...] == 0.0):
            raise SystemExit(f"{NC} is not an ε = 0 run")
        names = json.loads(post.attrs["pulsars"])
        keys = (
            "gw_log10_pivot_psd",
            "gw_log10_gamma_a",
            "log10_sigma_p",
            "log10_gamma_p",
            "gw_log10_ha",
            "loglik",
            "d_loglik_d_eps",
        )
        d = {k: post[k][...] for k in keys}
    return names, digest, d


def thinned(d):
    """Every THIN-th draw per chain, flattened; returns (flat dict, (chain, draw) indices)."""
    n_chain, n_draw = d["loglik"].shape
    idx = np.array([(c, k) for c in range(n_chain) for k in range(0, n_draw, THIN)])
    flat = {k: v[idx[:, 0], idx[:, 1]] for k, v in d.items()}
    return flat, idx


def select(d, draws):
    c, k = np.array(draws).T
    return {key: v[c, k] for key, v in d.items()}


def check_order(names):
    sys.path.insert(0, str(amp.WF / "single_psr"))
    import common

    if names != common.pulsars():
        raise SystemExit("Discovery pulsar order differs from common.pulsars()")


def git_sha():
    try:
        return subprocess.run(
            ["git", "-C", str(amp.REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ---- GPU modes -----------------------------------------------------------------------
def make_lnl(kf):
    import jax
    import jax.numpy as jnp

    eye = jnp.eye(kf.Npsr, dtype=jnp.float64)
    import union

    def one(p):
        return union.array_loglike_sparse(p, dict(kf.inp, orf=eye)) + kf.inp["const"]

    return jax.jit(jax.vmap(one))


def evaluate(lnl, p, batch):
    import jax

    out = []
    for start in range(0, len(p), batch):
        out.append(np.asarray(jax.block_until_ready(lnl(p[start : start + batch]))))
    return np.concatenate(out)


def mapping_checks(names, d):
    lf0 = log10_f0(names)
    rt = round_trip(select(d, ROUND_TRIP_DRAWS), lf0)
    flat, _ = thinned(d)
    p = discovery_params_to_argus(sites_to_discovery_params(flat, lf0), lf0)
    ha_vs_stored = float(np.max(np.abs(p[:, 0] - flat["gw_log10_ha"])))
    return {
        "round_trip_draws": ROUND_TRIP_DRAWS,
        "round_trip_max_abs": rt,
        "tolerance": ROUND_TRIP_TOL,
        "round_trip_pass": bool(max(rt.values()) <= ROUND_TRIP_TOL),
        "derived_log10_ha_vs_stored_gw_log10_ha_max_abs": ha_vs_stored,
        "pulsar_order_matches_common": True,
    }


def run_gpu(mode, batch):
    import jax

    jax.config.update("jax_enable_x64", True)
    import orf_gradient as og

    names, digest, d = load_discovery()
    check_order(names)
    maps = mapping_checks(names, d)
    if not maps["round_trip_pass"]:
        raise SystemExit(f"mapping round trip failed: {maps}")
    lf0 = log10_f0(names)
    flat, idx = thinned(d)
    p = discovery_params_to_argus(sites_to_discovery_params(flat, lf0), lf0)

    kf = og.build_filter()
    lnl = make_lnl(kf)
    rec = {
        "spec": "spec/detection-statistic.md task 4.4 (F6, diagnostic only)",
        "mode": mode,
        "git_sha": git_sha(),
        "device": str(jax.devices()[0]),
        "discovery": {"path": str(NC), "sha256": digest, "thin": THIN},
        "mapping": maps,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "check":
        pa, extras = og.load_draws()
        own = np.array([pa[c, k] for c, k in ARGUS_CHECK_DRAWS])
        t = time.perf_counter()
        mine = evaluate(lnl, own, len(own))
        rec["argus_probe_draws_vs_stored"] = {
            "draws": ARGUS_CHECK_DRAWS,
            "max_abs_diff": float(
                np.max(
                    np.abs(
                        mine
                        - np.array(
                            [extras["stored_lnL"][c, k] for c, k in ARGUS_CHECK_DRAWS]
                        )
                    )
                )
            ),
            "first_call_s": time.perf_counter() - t,
        }
        first = p[:batch]
        t = time.perf_counter()
        evaluate(lnl, first, batch)
        rec["first_batch_compile_plus_run_s"] = time.perf_counter() - t
        t = time.perf_counter()
        la = evaluate(lnl, first, batch)
        rec["batch_steady_s"] = time.perf_counter() - t
        delta = la - flat["loglik"][:batch]
        rec["first_batch"] = {
            "n": batch,
            "delta_sd": float(np.std(delta, ddof=1)),
            "lnL_discovery_sd": float(np.std(flat["loglik"][:batch], ddof=1)),
            "lnL_argus_sd": float(np.std(la, ddof=1)),
        }
        (OUT / "check.json").write_text(json.dumps(rec, indent=2) + "\n")
    else:
        t = time.perf_counter()
        la = evaluate(lnl, p, batch)
        rec["wall_s"] = time.perf_counter() - t
        rec["batch"] = batch
        if not np.all(np.isfinite(la)):
            raise SystemExit("non-finite Argus lnL")
        np.savez(
            OUT / "lnl.npz",
            chain_draw=idx,
            lnl_argus=la,
            lnl_discovery=flat["loglik"],
        )
        rec["lnl_npz_sha256"] = amp.sha256(OUT / "lnl.npz")
        (OUT / "full.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))


# ---- readout (CPU) -------------------------------------------------------------------
def readout():
    from scipy.stats import spearmanr

    names, digest, d = load_discovery()
    flat, idx = thinned(d)
    z = np.load(OUT / "lnl.npz")
    if not np.array_equal(z["chain_draw"], idx):
        raise SystemExit("lnl.npz draws differ from the thinning rule")
    if not np.array_equal(z["lnl_discovery"], flat["loglik"]):
        raise SystemExit("lnl.npz Discovery lnL differs from the samples file")
    delta = z["lnl_argus"] - z["lnl_discovery"]
    cov = {
        "gw_log10_pivot_psd": flat["gw_log10_pivot_psd"],
        "gw_log10_gamma_a": flat["gw_log10_gamma_a"],
        "lnL_discovery": flat["loglik"],
    }
    for i, n in enumerate(names):
        cov[f"{n} log10_sigma_p"] = flat["log10_sigma_p"][:, i]
        cov[f"{n} log10_gamma_p"] = flat["log10_gamma_p"][:, i]
    rho = {}
    for k, x in cov.items():
        r = spearmanr(delta, x)
        rho[k] = {"rho": float(r.statistic), "p": float(r.pvalue)}
    ranked = sorted(rho.items(), key=lambda kv: -abs(kv[1]["rho"]))
    chains = idx[:, 0]
    # How much of Δ's variance the top-ranked pulsar's (σp, γp) explain, linearly.
    top = ranked[0][0].split()[0] if " " in ranked[0][0] else None
    top_r2 = None
    if top is not None:
        i = names.index(top)
        X = np.c_[
            np.ones_like(delta),
            flat["log10_sigma_p"][:, i],
            flat["log10_gamma_p"][:, i],
        ]
        b = np.linalg.lstsq(X, delta, rcond=None)[0]
        top_r2 = {
            "pulsar": top,
            "r2": float(1.0 - np.var(delta - X @ b) / np.var(delta)),
        }
    out = {
        "spec": "spec/detection-statistic.md task 4.4 (F6, diagnostic only)",
        "n_draws": int(delta.size),
        "note": "each lnL carries its own constant; only the spread of delta means anything",
        "delta": {
            "mean": float(delta.mean()),
            "sd": float(delta.std(ddof=1)),
            "q05_q50_q95": np.percentile(delta, [5, 50, 95]).tolist(),
            "min": float(delta.min()),
            "max": float(delta.max()),
            "chain_means": [float(delta[chains == c].mean()) for c in range(4)],
            "chain_sds": [float(delta[chains == c].std(ddof=1)) for c in range(4)],
        },
        "lnL_discovery_sd": float(flat["loglik"].std(ddof=1)),
        "lnL_argus_sd": float(z["lnl_argus"].std(ddof=1)),
        "corr_lnL_argus_lnL_discovery": float(
            np.corrcoef(z["lnl_argus"], z["lnl_discovery"])[0, 1]
        ),
        "top_pulsar_linear_r2": top_r2,
        "spearman_top10": [{"covariate": k, **v} for k, v in ranked[:10]],
        "spearman_all": rho,
        "inputs": {
            "discovery": str(NC),
            "discovery_sha256": digest,
            "lnl_npz_sha256": amp.sha256(OUT / "lnl.npz"),
        },
    }
    (OUT / "readout.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "spearman_all"}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("check", "full", "readout"))
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    if args.mode == "readout":
        readout()
    else:
        run_gpu(args.mode, args.batch)


if __name__ == "__main__":
    main()
