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
not move, `results/stat/fit/ng15_diag_it1225/`): a projected L-BFGS (memory 10) directly
in x, with a backtracking Armijo line search along the clipped path, capped at `--max-ls`
evaluations (`solver_pieces`). Iterates stay in the box, an optimum on an edge sits exactly
on it, and a start on a bound leaves it when the gradient points inward. Vmapped over a
chunk of starts and driven one jitted step at a time from Python, so the run checkpoints
and counts evaluations. (jaxopt's L-BFGS-B was tried first and dropped: under vmap its
line search evaluates both branches of its conds, about 15× the evaluations per step.)

Guards per start:
- **No step may lower lnL.** The line search accepts only a finite lnL that rose by the
  Armijo margin. If no trial does, the start keeps its point, its memory is cleared and
  the next first trial is 10× shorter, so each retry differs. `MAX_RESETS` failed line
  searches in a row mark the start `stalled`: it is
  no longer stepped, and it counts as converged only if its projected gradient (below) is
  under `GTOL`; otherwise it is reported as `stalled`. Stalling at an optimum is the
  normal case, since there no step can raise lnL.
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
from typing import NamedTuple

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
FIRST_STEP_DEX = 0.1  # largest move of a memoryless first trial (alpha0 = 1)
ARMIJO_C1 = 1e-4
SOLVER_ID = "projected-lbfgs-1"  # written into checkpoints; resume refuses any other
MAX_RESETS = 3  # failed line searches in a row before a start is marked stalled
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
    """Jitted, vmapped projected L-BFGS pieces over a batch of x (the objective is −lnL)."""
    fns = og.make_fns(kf)
    eye = jnp.eye(kf.Npsr, dtype=jnp.float64)

    def lnl_x(x):
        return fns["lnl_at"](eye, x_to_p(x, w))

    return {**solver_pieces(lnl_x, lo, hi, max_ls), "lnl_x": lnl_x, "fns": fns}


class PqnState(NamedTuple):
    """Per-start state of the projected L-BFGS (all arrays; batched under vmap).

    value, grad: f = −lnL and ∂f/∂x at the current x. S, Y: the last `memory` accepted
    steps and gradient changes, newest first; n_mem of them are valid. alpha0: the first
    trial step of the next line search (1 after a success, ×0.1 after each failure).
    accepted: whether the last step was taken. n_trials: its line-search evaluations."""

    value: jax.Array
    grad: jax.Array
    S: jax.Array
    Y: jax.Array
    n_mem: jax.Array
    alpha0: jax.Array
    accepted: jax.Array
    n_trials: jax.Array


def solver_pieces(lnl, lo, hi, max_ls, memory=10):
    """init / step over a batch of x for maximising `lnl` in the box (also used by tests).

    Projected L-BFGS with a backtracking Armijo search along the clipped path. Every
    line-search trial is exactly one value-and-grad, and no `lax.cond` wraps an
    evaluation, so the cost per step under vmap is the slowest start's trial count.
    (jaxopt's L-BFGS-B and its zoom search run both branches of their conds under vmap:
    about 30 evaluations per step per start on a toy surface, against 2 unvmapped.)

    Direction: coordinates on a bound whose gradient points out of the box are held
    fixed; the L-BFGS two-loop recursion acts on the remaining gradient, and the result
    is zeroed on the fixed coordinates. If that is not a descent direction, the scaled
    negative gradient is used. A step with no memory (the first, or after a failure) is
    scaled to move no coordinate by more than `alpha0 × FIRST_STEP_DEX`.
    """
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)
    width = hi_j - lo_j

    def objective(x):
        v = -lnl(x)
        return jnp.where(jnp.isfinite(v), v, jnp.inf)

    vg = jax.value_and_grad(objective)

    def init_one(x):
        x = jnp.clip(x, lo_j, hi_j)
        v, g = vg(x)
        d = x.shape[0]
        return PqnState(
            value=v,
            grad=g,
            S=jnp.zeros((memory, d)),
            Y=jnp.zeros((memory, d)),
            n_mem=jnp.int32(0),
            alpha0=jnp.float64(1.0),
            accepted=jnp.bool_(True),
            n_trials=jnp.int32(1),
        )

    def fixed_mask(x, g):
        on_lo = (x - lo_j) <= BOUND_TOL * width
        on_hi = (hi_j - x) <= BOUND_TOL * width
        # f = −lnL is minimised: g > 0 at the lower bound pushes x down, out of the box.
        return (on_lo & (g > 0)) | (on_hi & (g < 0))

    def two_loop(q, S, Y, n_mem):
        valid = jnp.arange(memory) < n_mem
        sy = jnp.sum(S * Y, axis=1)
        rho = jnp.where(valid, 1.0 / jnp.where(valid, sy, 1.0), 0.0)
        a = []
        for i in range(memory):
            ai = rho[i] * jnp.dot(S[i], q)
            q = q - ai * Y[i]
            a.append(ai)
        yy = jnp.dot(Y[0], Y[0])
        gamma = jnp.where(n_mem > 0, sy[0] / jnp.where(n_mem > 0, yy, 1.0), 1.0)
        r = gamma * q
        for i in reversed(range(memory)):
            b = rho[i] * jnp.dot(Y[i], r)
            r = r + S[i] * (a[i] - b)
        return r

    def step_one(x, st):
        fixed = fixed_mask(x, st.grad)
        g_free = jnp.where(fixed, 0.0, st.grad)
        d = -two_loop(g_free, st.S, st.Y, st.n_mem)
        d = jnp.where(fixed, 0.0, d)
        bad_dir = ~(jnp.dot(g_free, d) < 0) | ~jnp.all(jnp.isfinite(d))
        d = jnp.where(bad_dir, -g_free, d)
        no_mem = (st.n_mem == 0) | bad_dir
        dmax = jnp.max(jnp.abs(d))
        scale = jnp.where(
            no_mem,
            jnp.minimum(1.0, FIRST_STEP_DEX / jnp.where(dmax > 0, dmax, 1.0)),
            1.0,
        )
        alpha_init = st.alpha0 * scale

        def trial(alpha):
            xt = jnp.clip(x + alpha * d, lo_j, hi_j)
            ft, gt = vg(xt)
            armijo = ft <= st.value + ARMIJO_C1 * jnp.dot(st.grad, xt - x)
            ok = jnp.isfinite(ft) & armijo & (ft <= st.value)
            return xt, ft, gt, ok

        xt, ft, gt, ok = trial(alpha_init)

        def cond(c):
            k, _, _, _, _, ok = c
            return (~ok) & (k < max_ls)

        def body(c):
            k, alpha, _, _, _, _ = c
            alpha = 0.5 * alpha
            xt, ft, gt, ok = trial(alpha)
            return k + 1, alpha, xt, ft, gt, ok

        k, _, xt, ft, gt, ok = jax.lax.while_loop(
            cond, body, (jnp.int32(1), alpha_init, xt, ft, gt, ok)
        )
        s, y = xt - x, gt - st.grad
        sy = jnp.dot(s, y)
        store = ok & (sy > 1e-10 * jnp.sqrt(jnp.dot(s, s) * jnp.dot(y, y)))
        S = jnp.where(store, jnp.roll(st.S, 1, axis=0).at[0].set(s), st.S)
        Y = jnp.where(store, jnp.roll(st.Y, 1, axis=0).at[0].set(y), st.Y)
        n_mem = jnp.where(store, jnp.minimum(st.n_mem + 1, memory), st.n_mem)
        new = PqnState(
            value=jnp.where(ok, ft, st.value),
            grad=jnp.where(ok, gt, st.grad),
            S=jnp.where(ok, S, 0.0),
            Y=jnp.where(ok, Y, 0.0),
            n_mem=jnp.where(ok, n_mem, 0),  # a failure clears the memory
            alpha0=jnp.where(ok, 1.0, 0.1 * st.alpha0),
            accepted=ok,
            n_trials=k,
        )
        return jnp.where(ok, xt, x), new

    return {
        "init": jax.jit(jax.vmap(init_one)),
        "step": jax.jit(jax.vmap(step_one)),
        "init_shape": jax.vmap(init_one),
    }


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
    """One step on rows `idx`. A failed line search leaves x where it was (the step itself
    clears the memory and shrinks the next first trial).

    Returns (x, state, lnL over idx, accepted mask over idx, line-search evaluations
    over idx)."""
    x_new, s_new = run_chunked(pieces["step"], idx, chunk, x, state)
    v_old = -np.asarray(state.value)[idx]
    v_new = -np.asarray(s_new.value)
    if np.any(v_new < v_old):  # Armijo forbids this: a bug, not a bad surface
        raise SystemExit("STOP: a step lowered lnL")
    x = x.at[idx].set(x_new)
    state = scatter(state, idx, s_new)
    return x, state, v_new, np.asarray(s_new.accepted), np.asarray(s_new.n_trials)


def newly_converged(status, rise, gmax):
    """Starts that pass the test, with projected |g| < GTOL in both cases:
    - active: 0 ≤ rise < DLNL_TOL over the window (a fall never passes; NaN fails);
    - stalled: no rise condition. MAX_RESETS line searches in a row found no step that
      raises lnL, which is stronger evidence of no local ascent than a flat window, and
      is what happens at an optimum (subset3 under this optimiser: three starts stalled
      at the old optima with projected |g| ≤ 2e-4).
    """
    small = gmax < GTOL
    with np.errstate(invalid="ignore"):
        flat = (rise >= 0) & (rise < DLNL_TOL)
    return small & (((status == ACTIVE) & flat) | (status == STALLED))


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
        solver=SOLVER_ID,
        **{f"leaf{i}": np.asarray(a) for i, a in enumerate(leaves)},
    )
    tmp.replace(path)


def load_ckpt(path, state_template):
    """Resume state, refusing a checkpoint written by any other solver: the logit
    optimiser's (no `x`) or jaxopt's (an `x` but 13 leaves, no solver id), whose leaves
    would otherwise fill the state in the wrong order."""
    with np.load(path) as a:
        if "x" not in a.files:
            raise SystemExit(
                f"{path}: a checkpoint of the earlier optimiser; use --warm-from"
            )
        found = str(a["solver"]) if "solver" in a.files else None
        if found != SOLVER_ID:
            raise SystemExit(f"{path}: written by solver {found!r}, not {SOLVER_ID!r}")
        tmpl = jax.tree_util.tree_leaves(state_template)
        n_leaves = sum(k.startswith("leaf") for k in a.files)
        if n_leaves != len(tmpl) or any(
            a[f"leaf{i}"].shape != t.shape for i, t in enumerate(tmpl)
        ):
            raise SystemExit(f"{path}: state leaves do not match this solver's")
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
        "--budget-hours",
        type=float,
        default=None,
        help="stop stepping after this much wall time in this session and write the "
        "outputs (set it below the SLURM --time, so a capped run ends cleanly)",
    )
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
        "optimiser": "projected L-BFGS in x, backtracking Armijo (spec §12 draft 2026-12-13)",
        "first_step_dex": FIRST_STEP_DEX,
        "armijo_c1": ARMIJO_C1,
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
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
    budget_s = None if args.budget_hours is None else 3600.0 * args.budget_hours
    stopped_by = "all_done"
    while it < args.max_iter and (status == ACTIVE).any():
        if budget_s is not None and time.perf_counter() - t_start > budget_s:
            stopped_by = "budget"
            break
        t = time.perf_counter()
        idx = np.where(status == ACTIVE)[0]
        x, state, _, ok, ls = step_rows(pieces, args.chunk, x, state, idx)
        resets[idx] = np.where(ok, 0, resets[idx] + 1)
        status[idx[resets[idx] >= MAX_RESETS]] = STALLED
        wall.append(time.perf_counter() - t)
        # Line-search trials of the slowest stepped start: each is one value-and-grad
        # (the accepted trial's gradient is the next step's), so this is the step's cost.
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
    # Starts that stalled since the last check are classified now (they do not move).
    status[(status == STALLED) & (np.max(np.abs(pgrad()), axis=1) < GTOL)] = CONVERGED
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
        "stopped_by": (
            "max_iter"
            if stopped_by == "all_done" and (status == ACTIVE).any()
            else stopped_by
        ),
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
