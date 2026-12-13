#!/usr/bin/env python
"""Multi-start maximum likelihood at ε = 0 over the v3 box (detection-statistic spec, Phase 2).

    python workflows/ng15_nb/stat/fit/optimise.py --tag subset3b \
        --names B1855+09,J0030+0451,J0613-0200 --n-box 4 --n-single 4 --n-probe 0  # 2.1
    python workflows/ng15_nb/stat/fit/optimise.py --tag ng15b  # 2.2: 16 box, 8 single, 8 probe
    python workflows/ng15_nb/stat/fit/optimise.py --tag ng15w --warm-from ng15  # from a
        # checkpoint of the earlier (sigmoid) optimiser, same starts and labels

θ̂ maximises lnL under the UNCORRELATED model: the sparse filter with the ORF set to the
identity (C = I), constant included (`orf_gradient.make_fns(kf)["lnl_at"](I, p)`). The
filter's own `inp["orf"]` is Hellings–Downs and is not used here.

The objective is lnL alone: no prior, no Jacobian (spec D2). The box is the frozen v3
config's (`configs/frozen/ng15_nb_v3.ini`), applied in the coordinates the sampler used:
x = (log10 pivot PSD, log10 γa, log10 σp[N], log10 γp[N]), with log10 h_a derived by the
ridge inversion of `argus.parameter_sampling` (`x_to_p`).

Optimiser (amended, spec §12 draft 2026-12-13; it replaces optax L-BFGS on
u = logit((x − lo)/(hi − lo)), which the iteration-1225 diagnostic showed trapping starts
at a bound: dx/du → 0 there, so a parameter whose gradient points back into the box could
not move, `results/stat/fit/ng15_diag_it1225/`): jaxopt L-BFGS-B (memory 10, zoom line
search capped at `--max-ls` steps) directly in x with the box as bounds. Iterates are
projected onto the box, an optimum on an edge sits exactly on it, and a start on a bound
leaves it when the gradient points inward. Vmapped over a chunk of starts and driven one
jitted step at a time from Python, so the run checkpoints and counts evaluations.

Guards per start:
- **No step may lower lnL.** A step whose lnL is lower than the start's current value, or
  non-finite, is rejected: the start keeps its point and its L-BFGS-B state is rebuilt
  there (memory cleared). `MAX_RESETS` rejections in a row mark the start `stalled`: it is
  no longer stepped and does not count as converged.
- **Converged** (tested every `CHECK` iterations): (a) 0 ≤ rise < `DLNL_TOL` nat over the
  last `WINDOW` iterations, and (b) the projected gradient, max |∂lnL/∂x|, is below `GTOL`
  nat per dex, where a component is projected out only when its parameter is ON a bound
  (within `BOUND_TOL` of the width) and the gradient pushes outward. (The earlier test
  projected anything within 1 % of a bound, so a start crawling near an edge passed.)
- **Converged is re-tested.** At every check each converged start takes one step; if lnL
  rises by more than `DLNL_TOL` it goes back to active.
A start whose lnL is non-finite at its initial point is recorded as failed, not redrawn.

Starts (spec D3: none from Discovery): `--n-box` uniform in the box; `--n-single` with
each pulsar's (σp, γp) drawn from N(median, (q84 − q16)/2) of Argus's own single-pulsar
posterior (`results/single_psr/argus/<psr>.json`, Phase 3 of the parent spec) and the
two GW coordinates uniform in the box; `--n-probe` taken whole from Argus's own v3 probe
draws (67 pulsars only; spec D3 as amended 2026-12-01), chosen without replacement by the
seed. All starts are clipped 1e-3 of the box width inside the bounds, and seeded. With
`--warm-from TAG` the starts are instead the points of TAG's checkpoint (the earlier
optimiser's u, mapped to x and clipped onto the box), with TAG's labels.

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

CONFIG = og.WF / "configs/frozen/ng15_nb_v3.ini"
SINGLE_PSR = og.WF / "results/single_psr/argus"
RESULTS = og.WF / "results/stat/fit"
OUTPUTS = og.DEFAULT_INGEST.parent.parent / "outputs/stat/fit"

WINDOW, CHECK = 25, 25
DLNL_TOL, GTOL, EDGE_FRAC = 1e-3, 1e-2, 1e-2
START_MARGIN = 1e-3
BOUND_TOL = 1e-9  # a parameter this close to a bound (fraction of width) is ON it
MAX_RESETS = 3  # rejected steps in a row before a start is marked stalled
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


def projected_gradient(gx, x, lo, hi, tol=EDGE_FRAC):
    """∂lnL/∂x with outward-pushing components at a bound zeroed.

    A parameter counts as at a bound within `tol` of the box width: the optimiser uses
    BOUND_TOL (on the bound); EDGE_FRAC (1 %) is the earlier optimiser's test, kept as the
    default for `diag_checkpoint.py`, which reads that optimiser's checkpoints."""
    width = hi - lo
    at_lo = (x - lo) <= tol * width
    at_hi = (hi - x) <= tol * width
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
            raise SystemExit(
                "--n-probe needs the full 67-pulsar array in manifest order"
            )
        draws = probe_x()
        flat = draws.reshape(-1, draws.shape[-1])
        pick = np.sort(rng.choice(len(flat), size=n_probe, replace=False))
        parts.append(flat[pick])
        n_draw = draws.shape[1]
        labels += [f"probe_c{k // n_draw}d{k % n_draw}" for k in pick]
    x0 = np.clip(np.concatenate(parts), a, b)
    return x0, labels


# ------------------------------------------------------------------------- optimiser


# ------------------------------------------------------------------------- optimiser

ACTIVE, CONVERGED, FAILED, STALLED = 0, 1, 2, 3
STATUS_NAMES = {
    ACTIVE: "max_iter",
    CONVERGED: "converged",
    FAILED: "failed",
    STALLED: "stalled",
}


def build(kf, lo, hi, w, max_ls):
    """Jitted, vmapped L-BFGS-B pieces over a batch of x (the objective is −lnL)."""
    fns = og.make_fns(kf)
    eye = jnp.eye(kf.Npsr, dtype=jnp.float64)

    def lnl_x(x):
        return fns["lnl_at"](eye, x_to_p(x, w))

    return {**solver_pieces(lnl_x, lo, hi, max_ls), "lnl_x": lnl_x, "fns": fns}


def solver_pieces(lnl, lo, hi, max_ls):
    """init / step over a batch of x for maximising `lnl` in the box (also used by tests)."""
    bounds = (jnp.asarray(lo), jnp.asarray(hi))

    def objective(x):
        v = -lnl(x)
        return jnp.where(jnp.isfinite(v), v, jnp.inf)

    solver = make_solver(objective, max_ls)

    def init_one(x):
        return solver.init_state(x, bounds=bounds)

    def step_one(x, state):
        out = solver.update(x, state, bounds=bounds)
        return out.params, out.state

    return {
        "init": jax.jit(jax.vmap(init_one)),
        "step": jax.jit(jax.vmap(step_one)),
        "init_shape": jax.vmap(init_one),
    }


def make_solver(objective, max_ls):
    import jaxopt

    return jaxopt.LBFGSB(
        fun=objective,
        maxiter=1,  # driven one update at a time from Python
        tol=0.0,
        maxls=max_ls,
        history_size=10,
        verbose=False,
        implicit_diff=False,
    )


def run_chunked(fn, idx, chunk, *trees):
    """fn over the rows `idx` of each batched pytree in `trees`, `chunk` rows at a time.

    A short last chunk is padded with repeats of its first row (fixed shapes: one compile)
    and the pad is dropped. Returns fn's output stacked over `idx`, in order."""
    outs = []
    for i in range(0, len(idx), chunk):
        sel = idx[i : i + chunk]
        k = len(sel)
        pad = np.concatenate([sel, np.full(chunk - k, sel[0])])
        args = [jax.tree_util.tree_map(lambda a: a[pad], t) for t in trees]
        out = jax.block_until_ready(fn(*args))
        outs.append(jax.tree_util.tree_map(lambda a: a[:k], out))
    return jax.tree_util.tree_map(lambda *a: jnp.concatenate(a), *outs)


def scatter(tree, idx, rows):
    """tree with its rows `idx` replaced by `rows` (both batched pytrees)."""
    return jax.tree_util.tree_map(lambda a, b: a.at[idx].set(b), tree, rows)


def step_rows(pieces, chunk, x, state, idx):
    """One L-BFGS-B step on rows `idx`, with the no-drop guard.

    Returns (x, state, lnl_new over idx, accepted mask over idx, line-search iterations over
    idx). Rejected rows keep their x, and their state is rebuilt at that x."""
    x_new, s_new = run_chunked(pieces["step"], idx, chunk, x, state)
    v_old = -np.asarray(state.value)[idx]
    v_new = -np.asarray(s_new.value)
    ls = (
        np.asarray(s_new.num_linesearch_iter)
        - np.asarray(state.num_linesearch_iter)[idx]
    )
    ok = np.isfinite(v_new) & (v_new >= v_old)
    if ok.any():
        good = idx[ok]
        x = x.at[good].set(x_new[ok])
        state = scatter(state, good, jax.tree_util.tree_map(lambda a: a[ok], s_new))
    if (~ok).any():
        bad = idx[~ok]
        state = scatter(state, bad, run_chunked(pieces["init"], bad, chunk, x))
    return x, state, np.where(ok, v_new, v_old), ok, ls


def newly_converged(status, rise, gmax):
    """Active starts that pass the test: 0 ≤ rise < DLNL_TOL and projected |g| < GTOL.

    A fall in lnL over the window (rise < 0) never passes; NaN fails every comparison.
    """
    with np.errstate(invalid="ignore"):
        return (status == ACTIVE) & (rise >= 0) & (rise < DLNL_TOL) & (gmax < GTOL)


def save_ckpt(path, it, x, state, status, resets, hist, evals, wall):
    leaves = jax.tree_util.tree_leaves(state)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        it=it,
        x=np.asarray(x),
        status=np.asarray(status),
        resets=np.asarray(resets),
        hist=np.asarray(hist),
        evals=np.asarray(evals),
        wall=np.asarray(wall),
        **{f"leaf{i}": np.asarray(a) for i, a in enumerate(leaves)},
    )
    tmp.replace(path)


def load_ckpt(path, state_template):
    with np.load(path) as a:
        if "x" not in a.files:
            raise SystemExit(
                f"{path}: a checkpoint of the earlier optimiser; use --warm-from"
            )
        treedef = jax.tree_util.tree_structure(state_template)
        state = jax.tree_util.tree_unflatten(
            treedef, [jnp.asarray(a[f"leaf{i}"]) for i in range(treedef.num_leaves)]
        )
        return (
            int(a["it"]),
            jnp.asarray(a["x"]),
            state,
            a["status"].copy(),
            a["resets"].copy(),
            list(a["hist"]),
            list(a["evals"]),
            list(a["wall"]),
        )


def warm_starts(tag, lo, hi):
    """(x0, labels, record) from the earlier optimiser's checkpoint of `tag` (u → x)."""
    ckpt = OUTPUTS / tag / "checkpoint.npz"
    with np.load(ckpt) as a:
        u, it = a["u"], int(a["it"])
    labels = json.loads((RESULTS / tag / "starts.json").read_text())["labels"]
    x0 = np.clip(np.asarray(u_to_x(jnp.asarray(u), lo, hi)), lo, hi)
    return (
        x0,
        labels,
        {"tag": tag, "path": str(ckpt), "sha256": og.sha256(ckpt), "iteration": it},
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
    ok = all(
        r["abs_diff"] <= V2_ATOL and r["log10_ha_roundtrip_abs_err"] < 1e-10
        for r in rows
    )
    return {"atol": V2_ATOL, "pass": ok, "draws": rows}, float(
        np.max(extras["stored_lnL"])
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--names", default=None, help="comma-separated subset (default: 67)"
    )
    ap.add_argument("--n-box", type=int, default=16)
    ap.add_argument("--n-single", type=int, default=8)
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument(
        "--warm-from", default=None, help="start from this tag's old checkpoint"
    )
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
    if args.warm_from == args.tag:
        raise SystemExit("--warm-from must name a different tag")
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ck_dir / "checkpoint.npz"

    warm = None
    if args.warm_from:
        x0, labels, warm = warm_starts(args.warm_from, lo, hi)
        if x0.shape[1] != 2 + 2 * n:
            raise SystemExit(
                f"--warm-from {args.warm_from}: {x0.shape[1]} parameters, not {2 + 2 * n}"
            )
    else:
        x0, labels = make_starts(
            names, lo, hi, args.n_box, args.n_single, args.seed, n_probe=args.n_probe
        )
    pieces = build(kf, lo, hi, w, args.max_ls)
    meta = {
        "task": "2.1/2.2",
        "args": vars(args),
        "optimiser": "jaxopt L-BFGS-B in x (spec §12 draft 2026-12-13)",
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "jaxopt": __import__("importlib.metadata").metadata.version("jaxopt"),
        "git_sha": __import__("common").git_sha(),
        "config": str(CONFIG.relative_to(og.REPO_ROOT)),
        "single_psr_dir": str(SINGLE_PSR.relative_to(og.REPO_ROOT)),
        "warm_from": warm,
        "names": names,
        "box": {"lo": lo.tolist(), "hi": hi.tolist(), "w_pivot": w},
        "convergence": {
            "window": WINDOW,
            "check_every": CHECK,
            "dlnl_tol": DLNL_TOL,
            "gtol_nat_per_dex": GTOL,
            "bound_tol": BOUND_TOL,
            "max_resets": MAX_RESETS,
        },
        "filter": kf.summary(),
    }
    (out_dir / "starts.json").write_text(
        json.dumps(
            {"seed": args.seed, "warm_from": warm, "labels": labels, "x0": x0.tolist()}
        )
        + "\n"
    )

    harness = None
    max_draw_lnl = None
    if n == 67:
        harness, max_draw_lnl = check_objective_against_harness(kf, pieces, w)
        print("objective vs harness:", json.dumps(harness), flush=True)
        if not harness["pass"]:
            raise SystemExit("objective does not reproduce the harness at ε = 0")

    m = len(labels)
    every = np.arange(m)
    x = jnp.asarray(x0)
    if ckpt.exists():
        template = jax.eval_shape(pieces["init_shape"], x)
        it, x, state, status, resets, hist, evals, wall = load_ckpt(ckpt, template)
        print(f"resumed at iteration {it}", flush=True)
    else:
        state = run_chunked(pieces["init"], every, args.chunk, x)
        v0 = -np.asarray(state.value)
        status = np.where(np.isfinite(v0), ACTIVE, FAILED)
        resets = np.zeros(m, dtype=int)
        it, hist, evals, wall = 0, [v0], [], []
    print(f"{m} starts, {int((status == FAILED).sum())} non-finite at x0", flush=True)
    if (status == FAILED).any():
        print(
            "non-finite at x0:",
            [labels[i] for i in np.where(status == FAILED)[0]],
            flush=True,
        )

    def lnl_now():
        return np.where(status == FAILED, hist[0], -np.asarray(state.value))

    def pgrad():
        gx = -np.asarray(state.grad)  # ∂lnL/∂x at the current points, from the state
        return projected_gradient(gx, np.asarray(x), lo, hi, tol=BOUND_TOL)

    t_start = time.perf_counter()
    while it < args.max_iter and (status == ACTIVE).any():
        t = time.perf_counter()
        idx = np.where(status == ACTIVE)[0]
        x, state, _, ok, ls = step_rows(pieces, args.chunk, x, state, idx)
        resets[idx] = np.where(ok, 0, resets[idx] + 1)
        status[idx[resets[idx] >= MAX_RESETS]] = STALLED
        wall.append(time.perf_counter() - t)
        # Line-search iterations of the slowest stepped start: each is one value-and-grad
        # (L-BFGS-B takes the new point's gradient from its line search). A rejected step
        # also costs one more evaluation, to rebuild the state; not counted here.
        evals.append(int(np.max(ls, initial=0)))
        hist.append(lnl_now())
        it += 1
        if it % CHECK == 0 and len(hist) > WINDOW:
            with np.errstate(invalid="ignore"):
                rise = hist[-1] - hist[-1 - WINDOW]
            gmax = np.max(np.abs(pgrad()), axis=1)
            newly = newly_converged(status, rise, gmax)
            parked = np.where((status == CONVERGED) & ~newly)[0]
            reopened = []
            if parked.size:
                # Re-test: one step from each earlier-converged start; a rise of more than
                # DLNL_TOL sends it back to active (the step is kept either way: lnL
                # cannot fall).
                v_before = hist[-1][parked]
                x, state, v_after, _, _ = step_rows(
                    pieces, args.chunk, x, state, parked
                )
                back = parked[(v_after - v_before) > DLNL_TOL]
                status[back] = ACTIVE
                resets[back] = 0
                reopened = [labels[i] for i in back]
                hist[-1] = lnl_now()
            status[newly] = CONVERGED
            print(
                f"it {it}: best {np.nanmax(hist[-1]):.4f}, converged "
                f"{int((status == CONVERGED).sum())}/{m}, stalled {int((status == STALLED).sum())}, "
                f"active {int((status == ACTIVE).sum())}, mean {np.mean(wall[-CHECK:]):.2f} s/it, "
                f"max ls {int(np.max(evals[-CHECK:]))}"
                + (f", reopened {reopened}" if reopened else ""),
                flush=True,
            )
        if it % args.ckpt_every == 0:
            save_ckpt(ckpt, it, x, state, status, resets, hist, evals, wall)
    save_ckpt(ckpt, it, x, state, status, resets, hist, evals, wall)

    v = lnl_now()
    xs = np.asarray(x)
    gmax = np.max(np.abs(pgrad()), axis=1)
    H = np.array(hist)
    converged = status == CONVERGED
    optima = []
    for i, lab in enumerate(labels):
        optima.append(
            {
                "label": lab,
                "status": STATUS_NAMES[int(status[i])],
                "lnL": float(v[i]),
                "lnL_start": float(H[0, i]),
                "max_projected_grad": float(gmax[i]),
                "x": xs[i].tolist(),
                "p": np.asarray(x_to_p(jnp.asarray(xs[i]), w)).tolist(),
                "on_lo": [
                    int(j) for j in np.where((xs[i] - lo) <= BOUND_TOL * (hi - lo))[0]
                ],
                "on_hi": [
                    int(j) for j in np.where((hi - xs[i]) <= BOUND_TOL * (hi - lo))[0]
                ],
                "near_lo": [
                    int(j) for j in np.where((xs[i] - lo) < EDGE_FRAC * (hi - lo))[0]
                ],
                "near_hi": [
                    int(j) for j in np.where((hi - xs[i]) < EDGE_FRAC * (hi - lo))[0]
                ],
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
        "n_starts": m,
        "n_converged": int(converged.sum()),
        "n_failed": int((status == FAILED).sum()),
        "n_stalled": int((status == STALLED).sum()),
        "best_lnL": float(np.nanmax(v)),
        "best_reaches_probe_max": (
            None
            if max_draw_lnl is None
            else bool(np.nanmax(v[converged], initial=-np.inf) >= max_draw_lnl)
        ),
        "converged_lnL_spread": float(np.ptp(conv_lnl)) if conv_lnl.size else None,
        "optima": optima,
    }
    (out_dir / "optima.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        out_dir / "history.npz", lnL=H, wall=np.array(wall), evals=np.array(evals)
    )
    print(
        f"done: {summary['n_converged']}/{m} converged, {summary['n_stalled']} stalled, "
        f"best lnL {summary['best_lnL']:.4f}, spread {summary['converged_lnL_spread']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
