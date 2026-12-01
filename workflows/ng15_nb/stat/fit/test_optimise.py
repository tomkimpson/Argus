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
        c, d = (int(t) for t in lab[len("probe_c"):].split("d"))
        margin = opt.START_MARGIN * (hi - lo)
        assert np.allclose(row, np.clip(draws[c, d], lo + margin, hi - margin))
    with pytest.raises(SystemExit):
        opt.make_starts(NAMES, *opt.read_box(len(NAMES))[:2], 1, 0, seed=3, n_probe=1)
