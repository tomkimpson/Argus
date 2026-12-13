#!/usr/bin/env python
"""Phase 2 readout: S, p and z at every optimum; where θ̂ sits; K2 (tasks 2.3–2.5).

    python workflows/ng15_nb/stat/fit/fit_readout.py --tag ng15

CPU only, from the fit (`optimise.py`), its G array (`fit_G.py`) and Phase 1's scramble
archive, all hash-checked. Scoring is Phase 1's `opening_readout.significance`, imported
and run unchanged (task 2.3's verify clause).

- θ̂ is the converged optimum with the highest lnL. The plausible set is every converged
  optimum within `PLAUSIBLE_DLNL` (3 nat, spec D2's draft rule) of it.
- K2 (spec §8, amended 2026-11-26) fires if fewer than 8 starts converge, or if z across
  the plausible set spans more than 1. The p-span is reported, not gated.
- Task 2.4: parameters of θ̂ within 1 % of a bound; each pulsar's red-noise state, using
  probe 2's definition (`results/array/probe2_v2_gamma_a_diagnosis.md`, finding 3):
  on when log10 σp > −16, white-like on when also log10 γp > −6; and S(θ̂) against the
  5–95 % range of Phase 1's per-draw S over the 400 probe draws.
- Also, for context: the best lnL against the highest stored lnL of the 400 probe draws.
  An optimum below it has not found the maximum, whatever the convergence test said.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import opening_readout as opr  # noqa: E402
import orf_gradient as og  # noqa: E402

RESULTS = og.WF / "results/stat/fit"
OPENING = og.WF / "results/stat/opening"
PLAUSIBLE_DLNL = 3.0
MIN_CONVERGED = 8
Z_SPAN_MAX = 1.0
EDGE_FRAC = 0.01
ON_SIGMA, WHITE_GAMMA = -16.0, -6.0
CP_OFF_PIVOT = (
    -9.0
)  # common process off: log10 pivot PSD below this (spec §12, 2026-12-13)


def load(tag):
    fit = json.loads((RESULTS / tag / "optima.json").read_text())
    grec = json.loads((RESULTS / tag / "G.json").read_text())
    scr = json.loads((OPENING / "scrambles_summary.json").read_text())
    for rec in (grec["G_archive"], scr):
        if og.sha256(rec["path"]) != rec["sha256"]:
            raise SystemExit(f"hash mismatch: {rec['path']}")
    with np.load(grec["G_archive"]["path"]) as a:
        G, labels = a["G"], list(a["labels"])
    if labels != [o["label"] for o in fit["optima"]]:
        raise SystemExit("G archive and optima are in different orders")
    with np.load(scr["path"]) as a:
        orfs, hd = a["orfs"], a["true_orf"]
    return fit, grec, scr, G, orfs, hd


def param_names(names):
    return (
        ["log10_pivot_psd", "log10_gamma_a"]
        + [f"log10_sigma_p[{n}]" for n in names]
        + [f"log10_gamma_p[{n}]" for n in names]
    )


def where_it_sits(x, lo, hi, names):
    n = len(names)
    pn = param_names(names)
    width = hi - lo
    edges = []
    for j in range(len(x)):
        frac_lo, frac_hi = (x[j] - lo[j]) / width[j], (hi[j] - x[j]) / width[j]
        if min(frac_lo, frac_hi) < EDGE_FRAC:
            edges.append(
                {
                    "param": pn[j],
                    "value": float(x[j]),
                    "bound": "lo" if frac_lo < frac_hi else "hi",
                    "bound_value": float(lo[j] if frac_lo < frac_hi else hi[j]),
                    "frac_of_width_from_bound": float(min(frac_lo, frac_hi)),
                }
            )
    sp, gp = x[2 : 2 + n], x[2 + n : 2 + 2 * n]
    on = sp > ON_SIGMA
    state = {
        name: {
            "log10_sigma_p": float(sp[k]),
            "log10_gamma_p": float(gp[k]),
            "on": bool(on[k]),
            "white_like_on": bool(on[k] and gp[k] > WHITE_GAMMA),
        }
        for k, name in enumerate(names)
    }
    return edges, state


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    fit, grec, scr, G, orfs, hd = load(args.tag)
    names = fit["names"]
    lo, hi = np.array(fit["box"]["lo"]), np.array(fit["box"]["hi"])
    opt = fit["optima"]
    lnl = np.array([o["lnL"] for o in opt])
    conv = np.array([o["status"] == "converged" for o in opt])

    rows = []
    for i, o in enumerate(opt):
        live = o["status"] != "failed" and np.isfinite(lnl[i])
        sig = opr.significance(G[i], hd, orfs) if live else None
        rows.append(
            {"label": o["label"], "status": o["status"], "lnL": lnl[i], **(sig or {})}
        )

    if conv.any():
        best = int(np.argmax(np.where(conv, lnl, -np.inf)))
        dlnl = lnl[best] - lnl
        plaus = np.where(conv & (dlnl <= PLAUSIBLE_DLNL))[0]
    else:
        best, dlnl, plaus = None, None, np.array([], dtype=int)
    for i, r in enumerate(rows):
        r["dlnL_from_best"] = None if best is None else float(dlnl[i])
        r["plausible"] = bool(i in plaus)

    zs = np.array([rows[i]["z"] for i in plaus])
    ps = np.array([rows[i]["p"] for i in plaus])
    n_conv = int(conv.sum())
    k2 = {
        "n_converged": n_conv,
        "trigger_fewer_than_8_converged": n_conv < MIN_CONVERGED,
        "plausible_rule_dlnL": PLAUSIBLE_DLNL,
        "n_plausible": int(len(plaus)),
        "plausible_z": zs.tolist(),
        "z_span": float(np.ptp(zs)) if zs.size else None,
        "trigger_z_span_gt_1": bool(zs.size and np.ptp(zs) > Z_SPAN_MAX),
        "reported_only_p": ps.tolist(),
        "reported_only_p_span_factor": float(ps.max() / ps.min()) if ps.size else None,
    }
    k2["fires"] = k2["trigger_fewer_than_8_converged"] or k2["trigger_z_span_gt_1"]

    # spec §12, 2026-12-13: the exit rule fixed before the capped ng15w rerun
    status = np.array([o["status"] for o in opt])
    cp_off = np.array([o["x"][0] < CP_OFF_PIVOT for o in opt])
    # distance from the best live start (converged or not): with no converged start the
    # rule still has to see a common-process-off start near the top
    live = (status != "failed") & np.isfinite(lnl)
    ref = lnl[live].max() if live.any() else np.nan
    near = live & (ref - lnl <= PLAUSIBLE_DLNL)
    open_off = cp_off & ~conv & (status != "failed") & near
    conv_off = cp_off & conv & near
    exit_rule = {
        "common_process_off": f"log10 pivot PSD < {CP_OFF_PIVOT}",
        "cp_off_starts": [
            {
                "label": opt[i]["label"],
                "status": str(status[i]),
                "dlnL_from_best": rows[i]["dlnL_from_best"],
                "dlnL_from_best_live": (
                    float(ref - lnl[i]) if np.isfinite(lnl[i]) else None
                ),
                "z": rows[i].get("z"),
            }
            for i in np.where(cp_off)[0]
        ],
        "best_live_lnL": float(ref),
        "near_live_labels": [opt[i]["label"] for i in np.where(near)[0]],
        "near_live_z_span_reported": (
            float(np.ptp([rows[i]["z"] for i in np.where(near)[0]]))
            if near.any()
            else None
        ),
        "c1_fewer_than_8_converged": k2["trigger_fewer_than_8_converged"],
        "c2_cp_off_unconverged_within_3": bool(open_off.any()),
        "c3_cp_off_converged_within_3_and_z_span_gt_1": bool(
            conv_off.any() and k2["trigger_z_span_gt_1"]
        ),
    }
    exit_rule["fires"] = (
        exit_rule["c1_fewer_than_8_converged"]
        or exit_rule["c2_cp_off_unconverged_within_3"]
        or exit_rule["c3_cp_off_converged_within_3_and_z_span_gt_1"]
    )

    sits = None
    if best is not None:
        x = np.array(opt[best]["x"])
        edges, state = where_it_sits(x, lo, hi, names)
        with np.load(OPENING / "per_draw_S_hd.npz") as a:
            S_draw = a["S"].ravel()
        q05, q95 = np.quantile(S_draw, [0.05, 0.95])
        S_hat = rows[best]["S"]
        sits = {
            "theta_hat": opt[best]["label"],
            "lnL": float(lnl[best]),
            "max_stored_lnL_of_probe_draws": fit.get("max_stored_lnL_of_probe_draws"),
            "params_within_1pct_of_bound": edges,
            "n_on": int(sum(s["on"] for s in state.values())),
            "n_white_like_on": int(sum(s["white_like_on"] for s in state.values())),
            "pulsar_state": state,
            "S_hat": S_hat,
            "per_draw_S_q05_q95": [float(q05), float(q95)],
            "S_hat_inside_draw_band": bool(q05 <= S_hat <= q95),
            "S_hat_draw_percentile": float(np.mean(S_draw <= S_hat)),
        }

    out = {
        "spec": "spec/detection-statistic.md tasks 2.3-2.5",
        "inputs": {
            "fit": str((RESULTS / args.tag / "optima.json").relative_to(og.REPO_ROOT)),
            "G_archive": grec["G_archive"],
            "scrambles": {k: scr[k] for k in ("path", "sha256", "seed", "n_scrambles")},
        },
        "optima": rows,
        "K2": k2,
        "exit_rule_2026_12_13": exit_rule,
        "theta_hat": sits,
    }
    (RESULTS / args.tag / "readout.json").write_text(json.dumps(out, indent=2) + "\n")
    brief = {k: out[k] for k in ("K2", "exit_rule_2026_12_13")}
    if sits:
        brief["theta_hat"] = {k: v for k, v in sits.items() if k != "pulsar_state"}
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
