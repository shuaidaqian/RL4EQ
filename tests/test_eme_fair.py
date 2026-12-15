"""只检验解析构造和已归档记录，不生成随机轨迹。"""
import json

import numpy as np
import pytest
from scipy.special import softmax

from eme_fair.evaluate import score, summarize
from eme_fair.priors import PROTOCOL, coverage, fit_priors, fit_table, objective, training
from measured_eme.blocks import Layout, partial, predict
from measured_eme.calibrate import CalibratedReceiver
from measured_eme.observations import DATA, ROOT
from measured_eme.receiver import A, HZ, N


PLAN = json.loads(PROTOCOL.read_text(encoding="utf8"))


def test_double_exponential_gradient_and_known_solution():
    t = np.arange(117) / 10
    p = .6*softmax(-t/.27) + .4*softmax(-t/2.2)
    z = np.array([-.9, .4, .65])
    h = 1e-6
    numerical = [(objective(z+h*e,t,p)[0] - objective(z-h*e,t,p)[0]) / (2*h)
                 for e in np.eye(3)]
    np.testing.assert_allclose(numerical, objective(z,t,p)[1], atol=1e-8)
    w = np.outer(p, softmax(-.5*(HZ/1.7)**2))
    banks, fit = fit_table(w, 10, PLAN["fit"])
    mixture = fit["double"]
    np.testing.assert_allclose([mixture["short_ms"], mixture["long_ms"],
                                mixture["short_mass"]], [.27, 2.2, .6], atol=2e-6)
    np.testing.assert_allclose(banks["double_gauss"], w, atol=2e-8)
    assert fit["sigma_hz"] == pytest.approx(1.7)
    with pytest.raises(ValueError):
        fit_table(w*2, 10, PLAN["fit"])


def test_explicit_three_observation_mean():
    with np.load(DATA/"maps.npz") as archive:
        for q, w in enumerate(training(10), start=1):
            np.testing.assert_allclose(w, np.mean([archive[f"{k}_q{q}"] for k in PLAN["train"]],
                                                 axis=0), rtol=0., atol=1e-14)


@pytest.mark.parametrize("rate,visible", [(10, 56), (20, 88), (40, 175)])
def test_dimensions_exposure_and_moment_matching(rate, visible):
    n, profile = coverage(rate)
    pilots = Layout.clusters(4).pilots
    _, x = partial(np.sign(np.cos(pilots**2)), pilots, len(n))
    np.testing.assert_array_equal(n, np.count_nonzero(x, axis=0))
    assert profile["visible_taps"] == visible
    assert n[0] == A
    candidates, meta = fit_priors(rate)
    assert list(candidates) == PLAN["models"]
    np.testing.assert_array_equal(*candidates["hand"])
    for q, w in enumerate(training(rate)):
        t = np.arange(len(w)) / rate
        fit = meta["fits"][f"q{q+1}"]
        assert fit["delay"]["double"]["kl_nats"] <= fit["delay"]["single"]["kl_nats"]
        assert fit["delay"]["marginal"]["invisible_mass"] == pytest.approx(w[n==0].sum())
        for bank in candidates.values():
            assert len(bank) == 2
            assert np.all(bank[q] >= 0)
            assert np.sum(bank[q]) == pytest.approx(1.)
        np.testing.assert_array_equal(candidates["joint"][q], w)
        np.testing.assert_allclose(candidates["product"][q].sum(0), w.sum(0))
        np.testing.assert_allclose(candidates["product"][q].sum(1), w.sum(1))
        np.testing.assert_allclose(candidates["single_gauss"][q].sum(1) @ t, w.sum(1) @ t,
                                   atol=1e-10)
        np.testing.assert_allclose(candidates["single_gauss"][q].sum(0) @ HZ**2,
                                   w.sum(0) @ HZ**2, atol=1e-10)


def test_hidden_delay_redistribution_preserves_prediction():
    layout = Layout.clusters(4)
    n, _ = coverage(10)
    w = training(10)[0]
    moved = w.copy()
    moved[n == 0] = w[n == 0][::-1]
    assert not np.allclose(w, moved)
    x = np.sign(np.cos(np.arange(N)**2))
    y = x*(.4+.7j)
    _, mat = partial(x[layout.pilots], layout.pilots)
    obs = list(zip(np.split(mat,4), np.split(y[layout.pilots],4)))
    preds = []
    for prior in [w, moved]:
        model = CalibratedReceiver(layout, [prior], "joint", .2, 10)
        mean, var, ll = predict(obs, .2, *model.kernels[0], score_rows=A, per_tap=True)
        np.testing.assert_allclose(mean[:, n==0], 0., atol=1e-13)
        np.testing.assert_allclose(var[:, n==0],
                                   np.broadcast_to(prior[n==0].sum(1), var[:, n==0].shape))
        preds.append((mean,var.sum(1),ll))
    for a,b in zip(*preds):
        np.testing.assert_allclose(a,b,atol=1e-11)


def test_hidden_symbols_only_change_scoring():
    x = np.sign(np.cos(np.arange(N)**2))[None,:]
    y = x*(.4+.7j)
    z = -x
    z[:, Layout.clusters(4).pilots] = x[:, Layout.clusters(4).pilots]
    kwargs = dict(rate=10, wave=y, noise=.2, banks={"joint": training(10)})
    a, = score(reference=x, **kwargs)
    b, = score(reference=z, **kwargs)
    assert a["errors"]+b["errors"] == 768
    assert {k:v for k,v in a.items() if k!="errors"} == {k:v for k,v in b.items() if k!="errors"}


def test_archive_pairing_and_reproduced_controls():
    root = ROOT / "docs/results"
    d = root / PLAN["experiment"]
    rows = [json.loads(s) for s in (d/"frames.jsonl").read_text().splitlines()]
    result = json.loads((d/"summary.json").read_text(encoding="utf8"))
    assert result["purpose"]=="development"
    assert result["protocol"]==PLAN
    assert len(rows) == result["row_count"] == 166*len(PLAN["models"])
    by_key = {(r["rate"],r["frame"],r["arm"]):r for r in rows}
    assert len(by_key) == len(rows)
    assert summarize(rows, PLAN) == result["results"]
    for (rate,i,name),r in by_key.items():
        j = by_key[rate,i,"joint"]
        assert 0 <= r["errors"] <= r["bits"] == 768
        assert r["errors"] - j["errors"] == r["arm_only_wrong"] - r["joint_only_wrong"]
        assert 0 <= r["q2_mass"] <= 1+1e-10
    matched = 0
    for s in (root/"eme_drift_dev02/frames.jsonl").read_text().splitlines():
        row = json.loads(s)
        if row["history"]=="reset" and row["session"].startswith("real_"):
            r = by_key[int(row["session"][5:-1]),row["frame"],
                       {"exp":"hand","joint":"joint","product":"product"}[row["mode"]]]
            assert row["errors"] == r["errors"]
            assert row["hz"] == pytest.approx(r["hz"], abs=1e-10)
            matched += 1
    assert matched == 498
