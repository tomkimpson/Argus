#!/usr/bin/env python
"""Multi-start maximum likelihood at ε = 0 over the v3 box (detection-statistic spec, Phase 2).

    python workflows/ng15_nb/stat/fit/optimise.py --tag subset3 \
        --names B1855+09,J0030+0451,J0613-0200 --n-box 4 --n-single 4 --n-probe 0  # 2.1
    python workflows/ng15_nb/stat/fit/optimise.py --tag ng15   # 2.2: 16 box, 8 single, 8 probe

θ̂ maximises lnL under the UNCORRELATED model: the sparse filter with the ORF set to the
identity (C = I), constant included (`orf_gradient.make_fns(kf)["lnl_at"](I, p)`). The
filter's own `inp["orf"]` is Hellings–Downs and is not used here.

The objective is lnL alone: no prior, no Jacobian (spec D2). The box is the frozen v3
config's (`configs/frozen/ng15_nb_v3.ini`), applied in the coordinates the sampler used:
x = (log10 pivot PSD, log10 γa, log10 σp[N], log10 γp[N]), with log10 h_a derived by the
ridge inversion of `argus.parameter_sampling` (`x_to_p`). The optimiser works on
u = logit((x − lo)/(hi − lo)), so every iterate is inside the box and an optimum on a box
edge is approached as u → ±∞.

Optimiser (spec §9, fixed here before the run): optax L-BFGS (memory 10) with the zoom
line search capped at `--max-ls` steps, vmapped over the starts and driven one jitted step
at a time from Python, so the run checkpoints and counts likelihood evaluations. Converged
starts are frozen (their iterate no longer moves), though under vmap they still cost
compute.

Convergence test (fixed before the run, checked every `CHECK` iterations):
  (a) lnL rose by less than `DLNL_TOL` nat over the last `WINDOW` iterations, and
  (b) the projected gradient in box coordinates, max |∂lnL/∂x| over the parameters,
      is below `GTOL` nat per dex. A component is projected out when its parameter sits
      within `EDGE_FRAC` of the box width from a bound and the gradient pushes outward,
      so optima on edges (spec B4) and flat plateaus (zero gradient) both pass.
A start whose lnL is non-finite at its initial point is recorded as failed, not redrawn.

Starts (spec D3: none from Discovery): `--n-box` uniform in the box; `--n-single` with
each pulsar's (σp, γp) drawn from N(median, (q84 − q16)/2) of Argus's own single-pulsar
posterior (`results/single_psr/argus/<psr>.json`, Phase 3 of the parent spec) and the
two GW coordinates uniform in the box; `--n-probe` taken whole from Argus's own v3 probe
draws (67 pulsars only; spec D3 as amended 2026-12-01), chosen without replacement by the
seed. All starts are clipped 1e-3 of the box width inside the bounds, and seeded.

The surface is multimodal (spec §12, 2026-12-01): starts settle in basins that differ in
which component owns each pulsar's red signal, so the best optimum is the best basin found.
On the full array the summary records the highest stored lnL of the probe draws, which the
best optimum must reach (task 2.2's guard).

Tracked outputs: `results/stat/fit/<tag>/` (starts, optima, convergence history, timing).
The checkpoint (optimiser state) goes to the gitignored `outputs/stat/fit/<tag>/`.
"""

import argparse
import configparser
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import orf_gradient as og  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

CONFIG = og.WF / "configs/frozen/ng15_nb_v3.ini"
SINGLE_PSR = og.WF / "results/single_psr/argus"
RESULTS = og.WF / "results/stat/fit"
OUTPUTS = og.DEFAULT_INGEST.parent.parent / "outputs/stat/fit"

WINDOW, CHECK = 25, 25
DLNL_TOL, GTOL, EDGE_FRAC = 1e-3, 1e-2, 1e-2
START_MARGIN = 1e-3
V2_ATOL = 1e-8


# ---------------------------------------------------------------- the box and its maps


def read_box(n, config=CONFIG):
    """(lo, hi, w) in x = (pivot, log10 γa, log10 σp[n], log10 γp[n]); w = 2π f_pivot."""
    c = configparser.ConfigParser(inline_comment_prefixes=("#",))
    c.read(config)
    pm = c["PriorModel"]
    if pm["gw_parameterization"].strip() != "ridge":
        raise SystemExit(f"{config}: expected the ridge basis")
    g = lambda k: float(pm[k])  # noqa: E731
    lo = np.concatenate(
        [
            [g("log10_pivot_psd_min"), g("log10_gamma_a_min")],
            np.full(n, g("log10_sigma_p_min")),
            np.full(n, g("log10_gamma_p_min")),
        ]
    )
    hi = np.concatenate(
        [
            [g("log10_pivot_psd_max"), g("log10_gamma_a_max")],
            np.full(n, g("log10_sigma_p_max")),
            np.full(n, g("log10_gamma_p_max")),
        ]
    )
    return lo, hi, 2.0 * math.pi * g("gw_pivot_freq_hz")


def log10_ha(pivot, log10_gamma_a, w):
    """The ridge inversion of `argus.parameter_sampling` (pivot is the two-sided PSD)."""
    ga = 10.0**log10_gamma_a
    return 0.5 * (
        jnp.log10(12.0)
        + pivot
        + 2.0 * jnp.log10(w)
        + jnp.log10(ga**2 + w**2)
        - log10_gamma_a
    )


def x_to_p(x, w):
    """Box coordinates → the filter's p = (log10 h_a, log10 γa, log10 σp, log10 γp)."""
    return jnp.concatenate([log10_ha(x[0], x[1], w)[None], x[1:]])


def u_to_x(u, lo, hi):
    return lo + (hi - lo) * jax.nn.sigmoid(u)


def x_to_u(x, lo, hi):
    f = (np.asarray(x) - lo) / (hi - lo)
    return np.log(f) - np.log1p(-f)


def projected_gradient(gx, x, lo, hi):
    """∂lnL/∂x with outward-pushing components at a bound (within EDGE_FRAC) zeroed."""
    width = hi - lo
    at_lo = (x - lo) < EDGE_FRAC * width
    at_hi = (hi - x) < EDGE_FRAC * width
    out = np.where(at_lo & (gx < 0), 0.0, gx)
    return np.where(at_hi & (out > 0), 0.0, out)


# ---------------------------------------------------------------------------- starts


def probe_x():
    """The 400 v3 probe draws in box coordinates (n_chain, n_draw, 2 + 2N), hash-checked."""
    import h5py

    p, extras = og.load_draws()
    with h5py.File(extras["path"], "r") as f:
        pivot = f["posterior"]["log10_pivot_psd"][...]
    return np.concatenate([pivot[..., None], p[..., 1:]], axis=-1)


def make_starts(names, lo, hi, n_box, n_single, seed, n_probe=0):
    """(x0 (n_box + n_single + n_probe, 2 + 2N), labels), seeded; no Discovery input."""
    rng = np.random.default_rng(seed)
    n = len(names)
    width = hi - lo
    a, b = lo + START_MARGIN * width, hi - START_MARGIN * width
    box = rng.uniform(a, b, size=(n_box, 2 + 2 * n))
    single = rng.uniform(a, b, size=(n_single, 2 + 2 * n))
    for k, name in enumerate(names):
        rec = json.loads((SINGLE_PSR / f"{name}.json").read_text())
        if rec.get("pipeline") != "argus":
            raise SystemExit(f"{name}: single-pulsar record is not Argus's own")
        q = rec["site_quantiles"]
        for site, col in (("log10_sigma_p", 2 + k), ("log10_gamma_p", 2 + n + k)):
            mu = q[site]["median"]
            sd = 0.5 * (q[site]["q84"] - q[site]["q16"])
            single[:, col] = rng.normal(mu, sd, size=n_single)
    parts = [box, single]
    labels = [f"box{i}" for i in range(n_box)] + [f"single{i}" for i in range(n_single)]
    if n_probe:
        import common

        if list(names) != common.pulsars():
            raise SystemExit("--n-probe needs the full 67-pulsar array in manifest order")
        draws = probe_x()
        flat = draws.reshape(-1, draws.shape[-1])
        pick = np.sort(rng.choice(len(flat), size=n_probe, replace=False))
        parts.append(flat[pick])
        n_draw = draws.shape[1]
        labels += [f"probe_c{k // n_draw}d{k % n_draw}" for k in pick]
    x0 = np.clip(np.concatenate(parts), a, b)
    return x0, labels


# ------------------------------------------------------------------------- optimiser


def build(kf, lo, hi, w, max_ls):
    """Jitted, vmapped pieces over a batch of u: one L-BFGS step, lnL and ∂lnL/∂x."""
    fns = og.make_fns(kf)
    eye = jnp.eye(kf.Npsr, dtype=jnp.float64)
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)

    def lnl_x(x):
        return fns["lnl_at"](eye, x_to_p(x, w))

    def objective(u):
        v = -lnl_x(u_to_x(u, lo_j, hi_j))
        return jnp.where(jnp.isfinite(v), v, jnp.inf)

    opt = optax.lbfgs(
        memory_size=10,
        linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps=max_ls),
    )
    vg = optax.value_and_grad_from_state(objective)

    def step(u, state):
        v, g = vg(u, state=state)
        upd, state = opt.update(g, state, u, value=v, grad=g, value_fn=objective)
        return optax.apply_updates(u, upd), state

    def freeze(done, new, old):
        def pick(a, b):
            m = done.reshape(done.shape + (1,) * (a.ndim - 1))
            return jnp.where(m, b, a)

        return jax.tree_util.tree_map(pick, new, old)

    def stepped(u, state, done):
        u_new, s_new = jax.vmap(step)(u, state)
        u_out, s_out = freeze(done, (u_new, s_new), (u, state))
        ls = optax.tree_utils.tree_get(s_new, "num_linesearch_steps")
        return u_out, s_out, ls

    def lnl_and_gx(u):
        x = u_to_x(u, lo_j, hi_j)
        v, gx = jax.value_and_grad(lnl_x)(x)
        return v, gx, x

    return {
        "init": jax.jit(jax.vmap(opt.init)),
        "step": jax.jit(stepped),
        "lnl_gx": jax.jit(jax.vmap(lnl_and_gx)),
        "lnl_x": lnl_x,
        "fns": fns,
    }


def save_ckpt(path, it, u, state, done, failed, hist, evals, wall):
    leaves = jax.tree_util.tree_leaves(state)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        it=it,
        u=np.asarray(u),
        done=np.asarray(done),
        failed=np.asarray(failed),
        hist=np.asarray(hist),
        evals=np.asarray(evals),
        wall=np.asarray(wall),
        **{f"leaf{i}": np.asarray(a) for i, a in enumerate(leaves)},
    )
    tmp.replace(path)


def load_ckpt(path, state_template):
    with np.load(path) as a:
        treedef = jax.tree_util.tree_structure(state_template)
        n = treedef.num_leaves
        state = jax.tree_util.tree_unflatten(
            treedef, [jnp.asarray(a[f"leaf{i}"]) for i in range(n)]
        )
        return (
            int(a["it"]),
            jnp.asarray(a["u"]),
            state,
            a["done"].copy(),
            a["failed"].copy(),
            list(a["hist"]),
            list(a["evals"]),
            list(a["wall"]),
        )


def check_objective_against_harness(kf, pieces, w, n_draws=2):
    """V2-style gate: lnL at C = I equals the harness at ε = 0 at the probe's draws, and
    the ridge inversion reproduces the probe's stored log10 h_a (67-pulsar run only)."""
    import h5py

    p, extras = og.load_draws()
    with h5py.File(extras["path"], "r") as f:
        pivot = f["posterior"]["log10_pivot_psd"][...]
    rows = []
    for c, d in [(0, 0), (2, 60)][:n_draws]:
        x = np.concatenate([[pivot[c, d]], p[c, d, 1:]])
        ha_err = abs(float(log10_ha(x[0], x[1], w)) - float(p[c, d, 0]))
        mine = float(pieces["lnl_x"](jnp.asarray(x)))
        harness = float(pieces["fns"]["harness_lnl"](jnp.asarray(p[c, d])))
        rows.append(
            {
                "chain": c,
                "draw": d,
                "lnL_objective": mine,
                "lnL_harness": harness,
                "abs_diff": abs(mine - harness),
                "log10_ha_roundtrip_abs_err": ha_err,
            }
        )
    ok = all(r["abs_diff"] <= V2_ATOL and r["log10_ha_roundtrip_abs_err"] < 1e-10 for r in rows)
    return {"atol": V2_ATOL, "pass": ok, "draws": rows}, float(np.max(extras["stored_lnL"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--names", default=None, help="comma-separated subset (default: 67)")
    ap.add_argument("--n-box", type=int, default=16)
    ap.add_argument("--n-single", type=int, default=8)
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--max-ls", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument(
        "--chunk",
        type=int,
        default=8,
        help="starts per vmapped step (32 at once needs 66 GB on the 67-pulsar filter)",
    )
    args = ap.parse_args()

    names = args.names.split(",") if args.names else None
    kf = og.build_filter(names=names)
    names = kf.names
    n = kf.Npsr
    lo, hi, w = read_box(n)
    out_dir = RESULTS / args.tag
    ck_dir = OUTPUTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ck_dir / "checkpoint.npz"

    x0, labels = make_starts(
        names, lo, hi, args.n_box, args.n_single, args.seed, n_probe=args.n_probe
    )
    pieces = build(kf, lo, hi, w, args.max_ls)
    meta = {
        "task": "2.1/2.2",
        "args": vars(args),
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "optax": optax.__version__,
        "git_sha": __import__("common").git_sha(),
        "config": str(CONFIG.relative_to(og.REPO_ROOT)),
        "single_psr_dir": str(SINGLE_PSR.relative_to(og.REPO_ROOT)),
        "names": names,
        "box": {"lo": lo.tolist(), "hi": hi.tolist(), "w_pivot": w},
        "convergence": {
            "window": WINDOW,
            "check_every": CHECK,
            "dlnl_tol": DLNL_TOL,
            "gtol_nat_per_dex": GTOL,
            "edge_frac": EDGE_FRAC,
        },
        "filter": kf.summary(),
    }
    (out_dir / "starts.json").write_text(
        json.dumps({"seed": args.seed, "labels": labels, "x0": x0.tolist()}) + "\n"
    )

    harness = None
    max_draw_lnl = None
    if n == 67:
        harness, max_draw_lnl = check_objective_against_harness(kf, pieces, w)
        print("objective vs harness:", json.dumps(harness), flush=True)
        if not harness["pass"]:
            raise SystemExit("objective does not reproduce the harness at ε = 0")

    u = jnp.asarray(x_to_u(x0, lo, hi))
    state = pieces["init"](u)
    v0, _, _ = pieces["lnl_gx"](u)
    failed = ~np.isfinite(np.asarray(v0))
    done = failed.copy()
    it, hist, evals, wall = 0, [np.asarray(v0)], [], []
    if ckpt.exists():
        it, u, state, done, failed, hist, evals, wall = load_ckpt(ckpt, state)
        print(f"resumed at iteration {it}", flush=True)
    print(f"{len(labels)} starts, {int(failed.sum())} non-finite at x0", flush=True)
    if failed.any():
        print("non-finite at x0:", [labels[i] for i in np.where(failed)[0]], flush=True)

    def step_all(u, state, done):
        """One vmapped step over the active (not done, not failed) starts only, a chunk
        at a time. A short last chunk is padded with a repeat of its first start, marked
        done so the step leaves it unchanged, and the pad is dropped before scattering.
        Converged and failed starts are never stepped: a failed start's objective is inf,
        so its line search would run to the cap and hold its whole chunk there."""
        active = np.where(~done)[0]
        ls_all = np.zeros(len(done), dtype=int)
        for i in range(0, len(active), args.chunk):
            idx = active[i : i + args.chunk]
            k = len(idx)
            pad = np.concatenate([idx, np.full(args.chunk - k, idx[0])])
            mask = np.arange(args.chunk) >= k
            take = lambda a: a[pad]  # noqa: E731
            u_c, s_c, ls = pieces["step"](
                u[pad], jax.tree_util.tree_map(take, state), jnp.asarray(mask)
            )
            put = lambda a, b: a.at[idx].set(b[:k])  # noqa: E731
            u = put(u, u_c)
            state = jax.tree_util.tree_map(put, state, s_c)
            ls_all[idx] = np.asarray(ls)[:k]
        return u, state, ls_all

    gmax = np.full(len(labels), np.nan)
    ls_hist = []
    t_start = time.perf_counter()
    while it < args.max_iter and not done.all():
        t = time.perf_counter()
        u, state, ls = step_all(u, state, done)
        # The line search leaves lnL at the accepted point in the state: no extra
        # evaluation. A failed start keeps its non-finite start value.
        v = -np.asarray(jax.block_until_ready(optax.tree_utils.tree_get(state, "value")))
        v = np.where(failed, hist[0], v)
        wall.append(time.perf_counter() - t)
        # Line-search evaluations, plus the step's own value-and-grad, of the slowest
        # active start (from iteration 201 of the NG15 run on; before that, + 2,
        # and the max was over all 32 starts, failed ones included).
        evals.append(int(np.max(ls[~done], initial=0)) + 1)
        ls_hist.append(ls)
        hist.append(v)
        it += 1
        if it % CHECK == 0 and len(hist) > WINDOW:
            _, gx, x = pieces["lnl_gx"](u)
            with np.errstate(invalid="ignore"):
                rise = hist[-1] - hist[-1 - WINDOW]
            pg = projected_gradient(np.asarray(gx), np.asarray(x), lo, hi)
            gmax = np.max(np.abs(pg), axis=1)
            newly = (~done) & np.isfinite(v) & (rise < DLNL_TOL) & (gmax < GTOL)
            done = done | newly
            print(
                f"it {it}: best {np.nanmax(v):.4f}, converged {int((done & ~failed).sum())}"
                f"/{len(labels)}, mean {np.mean(wall[-CHECK:]):.2f} s/it, "
                f"ls per active start (mean over window) "
                f"{np.round(np.mean(ls_hist[-CHECK:], axis=0)[~done], 1).tolist()}",
                flush=True,
            )
        if it % args.ckpt_every == 0:
            save_ckpt(ckpt, it, u, state, done, failed, hist, evals, wall)
    save_ckpt(ckpt, it, u, state, done, failed, hist, evals, wall)

    v, gx, x = pieces["lnl_gx"](u)
    v, x = np.asarray(v), np.asarray(x)
    pg = projected_gradient(np.asarray(gx), x, lo, hi)
    gmax = np.max(np.abs(pg), axis=1)
    H = np.array(hist)
    converged = done & ~failed
    optima = []
    for i, lab in enumerate(labels):
        optima.append(
            {
                "label": lab,
                "status": "failed" if failed[i] else ("converged" if converged[i] else "max_iter"),
                "lnL": float(v[i]),
                "lnL_start": float(H[0, i]),
                "max_projected_grad": float(gmax[i]),
                "x": x[i].tolist(),
                "p": np.asarray(x_to_p(jnp.asarray(x[i]), w)).tolist(),
                "near_lo": [int(j) for j in np.where((x[i] - lo) < EDGE_FRAC * (hi - lo))[0]],
                "near_hi": [int(j) for j in np.where((hi - x[i]) < EDGE_FRAC * (hi - lo))[0]],
            }
        )
    conv_lnl = v[converged]
    summary = {
        **meta,
        "objective_vs_harness": harness,
        "max_stored_lnL_of_probe_draws": max_draw_lnl,
        "iterations": it,
        "wall_s_total_this_session": time.perf_counter() - t_start,
        "wall_s_per_iteration_mean": float(np.mean(wall)) if wall else None,
        "evals_per_iteration_mean": float(np.mean(evals)) if evals else None,
        "evals_total": int(np.sum(evals)),
        "n_starts": len(labels),
        "n_converged": int(converged.sum()),
        "n_failed": int(failed.sum()),
        "best_lnL": float(np.nanmax(v)),
        "best_reaches_probe_max": (
            None if max_draw_lnl is None else bool(np.nanmax(v[converged], initial=-np.inf) >= max_draw_lnl)
        ),
        "converged_lnL_spread": float(np.ptp(conv_lnl)) if conv_lnl.size else None,
        "optima": optima,
    }
    (out_dir / "optima.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(out_dir / "history.npz", lnL=H, wall=np.array(wall), evals=np.array(evals))
    print(
        f"done: {summary['n_converged']}/{len(labels)} converged, best lnL "
        f"{summary['best_lnL']:.4f}, spread {summary['converged_lnL_spread']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
