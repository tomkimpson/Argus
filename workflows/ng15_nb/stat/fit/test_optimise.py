"""Cheap checks of the Phase 2 optimiser's maps and starts (no filter, CPU only).

pytest workflows/ng15_nb/stat/fit/test_optimise.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optimise as opt  # noqa: E402

NAMES = ["B1855+09", "J0030+0451", "J0613-0200"]


def test_box_is_v3():
    lo, hi, w = opt.read_box(2)
    assert lo[:2].tolist() == [-13.0, -11.0] and hi[:2].tolist() == [-3.0, -7.0]
    assert lo[2:4].tolist() == [-22.0] * 2 and hi[2:4].tolist() == [-10.0] * 2
    assert lo[4:].tolist() == [-12.0] * 2 and hi[4:].tolist() == [-4.0] * 2
    assert w == pytest.approx(2 * np.pi * 6.3376e-09)


def test_ridge_inversion_matches_probe_draws():
    h5py = pytest.importorskip("h5py")
    rec = json.loads(opt.og.INPUTS_JSON.read_text())["inputs"]["v3_probe_eps000"]
    if not Path(rec["path"]).exists():
        pytest.skip("probe draws not on this machine")
    with h5py.File(rec["path"], "r") as f:
        post = f["posterior"]
        pivot = post["log10_pivot_psd"][...].ravel()
        ga = post["log10_gamma_a"][...].ravel()
        ha = post["log10_ha"][...].ravel()
    _, _, w = opt.read_box(67)
    mine = np.asarray(opt.log10_ha(pivot, ga, w))
    assert np.max(np.abs(mine - ha)) < 1e-10


def test_logit_roundtrip_and_projection():
    lo, hi, _ = opt.read_box(3)
    x = 0.5 * (lo + hi)
    u = opt.x_to_u(x, lo, hi)
    assert np.allclose(np.asarray(opt.u_to_x(u, lo, hi)), x, atol=1e-12)
    xe = x.copy()
    xe[2], xe[3] = lo[2] + 1e-6, hi[3] - 1e-6
    g = np.ones_like(x)
    g[2] = -5.0  # pushes out through the lower bound: projected out
    g[3] = 5.0  # pushes out through the upper bound: projected out
    g[4] = 0.0
    pg = opt.projected_gradient(g, xe, lo, hi)
    assert pg[2] == 0 and pg[3] == 0 and pg[0] == 1 and pg[4] == 0
    g[2] = 5.0  # pulls inward at the lower bound: kept
    assert opt.projected_gradient(g, xe, lo, hi)[2] == 5.0


def test_starts_seeded_inside_box_and_from_argus():
    lo, hi, _ = opt.read_box(len(NAMES))
    a, la = opt.make_starts(NAMES, lo, hi, 4, 4, seed=7)
    b, _ = opt.make_starts(NAMES, lo, hi, 4, 4, seed=7)
    assert np.array_equal(a, b) and a.shape == (8, 2 + 2 * len(NAMES))
    assert np.all(a > lo) and np.all(a < hi)
    assert la[:4] == [f"box{i}" for i in range(4)]
    # single-pulsar starts sit near Argus's own σp medians (well-measured pulsars)
    med = [
        json.loads((opt.SINGLE_PSR / f"{n}.json").read_text())["site_quantiles"][
            "log10_sigma_p"
        ]["median"]
        for n in NAMES
    ]
    assert np.all(np.abs(a[4:, 2 : 2 + len(NAMES)] - med) < 1.0)


def test_probe_starts_are_argus_draws():
    pytest.importorskip("h5py")
    rec = json.loads(opt.og.INPUTS_JSON.read_text())["inputs"]["v3_probe_eps000"]
    if not Path(rec["path"]).exists():
        pytest.skip("probe draws not on this machine")
    import common

    names = common.pulsars()
    lo, hi, _ = opt.read_box(len(names))
    x0, labels = opt.make_starts(names, lo, hi, 2, 0, seed=3, n_probe=4)
    draws = opt.probe_x()
    for row, lab in zip(x0[2:], labels[2:]):
        c, d = (int(t) for t in lab[len("probe_c") :].split("d"))
        margin = opt.START_MARGIN * (hi - lo)
        assert np.allclose(row, np.clip(draws[c, d], lo + margin, hi - margin))
    with pytest.raises(SystemExit):
        opt.make_starts(NAMES, *opt.read_box(len(NAMES))[:2], 1, 0, seed=3, n_probe=1)


# ------------------------------------------ the projected L-BFGS driver on toy surfaces


def _toy(c, scale):
    """A concave quadratic lnL with its maximum at c (possibly outside the box)."""
    import jax.numpy as jnp

    c, scale = jnp.asarray(c), jnp.asarray(scale)
    return lambda x: -jnp.sum(scale * (x - c) ** 2)


def _drive(lnl, x0, lo, hi, n_iter=60, chunk=2):
    import jax.numpy as jnp

    pieces = opt.solver_pieces(lnl, lo, hi, max_ls=10)
    idx = np.arange(len(x0))
    x = jnp.asarray(x0, dtype=jnp.float64)
    state = opt.run_chunked(pieces["init"], idx, chunk, x)
    hist = [-np.asarray(state.value)]
    for _ in range(n_iter):
        x, state, v, _, _ = opt.step_rows(pieces, chunk, x, state, idx)
        hist.append(v)
    return np.asarray(x), state, np.array(hist)


def test_leaves_a_bound_when_the_gradient_points_inward():
    # The iteration-1225 trap: a start ON a bound whose optimum is inside the box. Under
    # the earlier logit map dx/du = 0 there and the start could never move.
    lo, hi = np.full(3, -12.0), np.full(3, -4.0)
    c = np.array([-7.0, -9.5, -4.5])
    x0 = np.array([[-12.0, -4.0, -12.0], [-4.0, -12.0 + 1e-6, -8.0]])
    x, _, hist = _drive(_toy(c, [1.0, 30.0, 0.05]), x0, lo, hi)
    assert np.allclose(x, c, atol=1e-5)
    assert np.all(np.diff(hist, axis=0) >= 0)


def test_stops_on_the_bound_and_projects_the_gradient():
    lo, hi = np.zeros(2), np.ones(2)
    c = np.array([1.7, 0.3])  # optimum outside the box in the first coordinate
    x, state, _ = _drive(
        _toy(c, [1.0, 1.0]), np.array([[0.2, 0.9], [0.0, 0.0]]), lo, hi
    )
    assert np.all(x[:, 0] == 1.0) and np.allclose(x[:, 1], 0.3, atol=1e-6)
    gx = -np.asarray(state.grad)  # ∂lnL/∂x, pushing out through the upper bound
    assert np.all(gx[:, 0] > 1.0)
    pg = opt.projected_gradient(gx, x, lo, hi, tol=opt.BOUND_TOL)
    assert np.max(np.abs(pg)) < 1e-6


def test_a_failed_line_search_keeps_the_point_and_each_retry_is_shorter():
    # lnL is finite only within 1e-9 of the start: every trial fails.
    import jax.numpy as jnp

    lo, hi = np.zeros(2), np.ones(2)
    x0 = jnp.asarray([[0.3, 0.6], [0.7, 0.2]])
    base = _toy([0.9, 0.9], [1.0, 1.0])

    def lnl(x):
        near = jnp.any(jnp.all(jnp.abs(x - x0) < 1e-9, axis=1))
        return jnp.where(near, base(x), -jnp.inf)

    pieces = opt.solver_pieces(lnl, lo, hi, max_ls=3)
    idx = np.arange(2)
    x = x0
    state = opt.run_chunked(pieces["init"], idx, 2, x)
    v0 = -np.asarray(state.value)
    for k in range(1, 4):
        x, state, v, ok, n = opt.step_rows(pieces, 2, x, state, idx)
        assert not ok.any() and np.array_equal(np.asarray(x), np.asarray(x0))
        assert np.array_equal(v, v0) and np.all(n == 3)  # max_ls trials in all
        assert np.allclose(np.asarray(state.alpha0), 0.1**k)  # retries differ
        assert np.all(np.asarray(state.n_mem) == 0)


def test_one_step_costs_the_slowest_starts_trials_and_no_more():
    # Under vmap every lane runs until the slowest finishes; nothing else may evaluate.
    import jax
    import jax.numpy as jnp

    calls = [0]

    def bump(_):
        calls[0] += 1

    base = _toy(np.linspace(-11, -5, 6), np.logspace(-2, 2, 6))

    def lnl(x):
        jax.debug.callback(bump, x[0])
        return base(x) - 0.3 * jnp.sum(jnp.sin(3 * x))

    lo, hi = np.full(6, -12.0), np.full(6, -4.0)
    pieces = opt.solver_pieces(lnl, lo, hi, max_ls=10)
    idx = np.arange(4)
    x = jnp.asarray(np.random.default_rng(0).uniform(-12, -4, (4, 6)))
    state = opt.run_chunked(pieces["init"], idx, 4, x)
    for _ in range(15):
        calls[0] = 0
        x, state, _, _, n = opt.step_rows(pieces, 4, x, state, idx)
        assert calls[0] == 4 * int(n.max())  # debug callbacks fire once per lane


def test_checkpoint_round_trip(tmp_path):
    import jax
    import jax.numpy as jnp

    lo, hi = np.zeros(3), np.ones(3)
    pieces = opt.solver_pieces(
        _toy([0.2, 0.5, 0.9], [1.0, 2.0, 3.0]), lo, hi, max_ls=10
    )
    idx = np.arange(2)
    x = jnp.asarray([[0.9, 0.1, 0.1], [0.5, 0.5, 0.5]])
    state = opt.run_chunked(pieces["init"], idx, 2, x)
    for _ in range(3):
        x, state, v, _, _ = opt.step_rows(pieces, 2, x, state, idx)
    status, resets = np.array([opt.ACTIVE, opt.STALLED]), np.array([0, 3])
    path = tmp_path / "checkpoint.npz"
    opt.save_ckpt(path, 3, x, state, status, resets, [v, v], [2, 3], [0.1, 0.2])
    template = jax.eval_shape(pieces["init_shape"], x)
    it, x2, state2, status2, resets2, hist, evals, wall = opt.load_ckpt(path, template)
    assert it == 3 and np.array_equal(np.asarray(x2), np.asarray(x))
    for a, b in zip(
        jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(state2)
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert status2.tolist() == status.tolist() and resets2.tolist() == [0, 3]
    assert evals == [2, 3] and wall == [0.1, 0.2] and len(hist) == 2
    # a checkpoint from another solver is refused, not loaded into the wrong leaves
    with np.load(path) as z:
        d = dict(z)
    foreign = tmp_path / "jaxopt.npz"
    np.savez(foreign, **{k: v for k, v in d.items() if k != "solver"})
    with pytest.raises(SystemExit):
        opt.load_ckpt(foreign, template)
    extra = tmp_path / "extra_leaf.npz"
    np.savez(extra, **d, leaf99=np.zeros(2))
    with pytest.raises(SystemExit):
        opt.load_ckpt(extra, template)
    # the resumed run takes the same next step as the uninterrupted one
    xa, *_ = opt.step_rows(pieces, 2, x, state, idx)
    xb, *_ = opt.step_rows(pieces, 2, x2, state2, idx)
    assert np.array_equal(np.asarray(xa), np.asarray(xb))


def test_convergence_needs_a_non_negative_small_rise_and_small_gradient():
    status = np.full(7, opt.ACTIVE)
    status[4] = opt.CONVERGED
    status[5:] = opt.STALLED  # stalled: the gradient decides, whatever the window did
    rise = np.array([5e-4, -571.0, 5e-4, np.nan, 0.0, 0.0047, 0.0])
    gmax = np.array([5e-3, 0.0, 5e-2, 0.0, 0.0, 2e-4, 0.5])
    got = opt.newly_converged(status, rise, gmax).tolist()
    assert got == [True, False, False, False, False, True, False]
