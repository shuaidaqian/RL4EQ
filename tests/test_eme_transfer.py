"""跨速率扩展的物理时间、接口与降回双系数情形的检查。"""
import os
from concurrent.futures import Future

import numpy as np
import pytest

from eme_transfer import run
from eme_transfer.receiver import RANK, Offline, resample, predict, build
from eme_transition.gaussian import Message, conditional
from eme_transition.train import read


def test_resample_delay_in_seconds():
    source = Offline.load(run.BUNDLE).mass
    for rate in RANK:
        a = resample(source, rate)
        assert a.shape == (round(11.6*rate)+1, 65)
        assert a.min() >= 0
        np.testing.assert_allclose(a.sum(0), source.sum(0), atol=1e-14)
        np.testing.assert_allclose((np.arange(len(a))/rate) @ a,
                                   (np.arange(len(source))/50) @ source, atol=1.e-14)
    assert np.array_equal(source, resample(source, 50))


def test_broadcast_condition():
    p = np.array([[[1., .3-.25j], [.3+.25j, .7]]])
    c = p*.69j
    state = Message(np.array([[.4j, -.6]]), p*.4, p, 0.)
    for v in (.25, .5, .75):
        r = conditional(p, p, c, state, v)
        a = predict(p, p, c, state, v)
        for x, y in zip(r, a, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-13)


def test_labels_only_after_results(monkeypatch):
    calls = []
    layout = run.LAYOUT
    arms = read(run.PLAN)["arms"]

    def labels(tx, size, ix):
        if not calls:
            np.testing.assert_array_equal(ix, (1024+layout.pilots)[None])
            calls.append("导频")
        else:
            assert calls == ["导频"]+["返回"]*len(arms)
            np.testing.assert_array_equal(ix, (1024+np.flatnonzero(layout.data))[None])
            calls.append("评分")
        return np.ones(ix.shape)

    class Task(Future):
        def result(self):
            calls.append("返回")
            return None

    class Pool:
        def submit(self, function, *args):
            assert args[-1].shape == (1, 224) and len(args) == 8
            assert args[-2].shape == (1, 1024)
            return Task()

    monkeypatch.setattr(run, "labels", labels)
    monkeypatch.setattr(run, "paired", lambda *args: None)
    run.decode_and_score(Pool(), arms, 40, 31., {"noise": .2}, np.ones((1, 1024)), None, None)
    assert calls[-1] == "评分"


@pytest.mark.skipif(not os.environ.get("EME_FFTW"), reason="需要原生数值库")
def test_fifty_consistent_with_original():
    p = np.sign(np.cos(np.arange(224)**2*.36))
    x = np.exp(.429j*np.arange(1024)**2)
    a = build(run.BUNDLE, "track", "shared", 50, .25, 11.)
    b = Offline.load(run.BUNDLE).project(11.).receiver(.25)
    for j in range(5):
        rx = np.roll(x, 7*j)
        got = a.step(rx, p)[0]
        ref = b.step(rx, p)[0]
        np.testing.assert_allclose(got, ref, atol=1e-8, rtol=1e-8)


def test_transfer_results():
    rows = read(run.OUT/"summary.json")
    assert len(rows) == 31
    failed = [k for k, r in rows.items() if r["status"] != "captured"]
    assert failed == ["21_36_54_00"]
    checks = {rate: [] for rate in (10, 20, 40)}
    for name, row in rows.items():
        if name in failed:
            continue
        dest = run.OUT/(name+".npz")
        assert run.digest(dest) == row["sha256"]
        assert row["last_search"] <= row["header_stop"]
        with np.load(dest, allow_pickle=False) as f:
            a = f["data"]
            run.validate(a)
            assert f["receive_hash"].item() == row["receive_hash"]
            assert f["pilot_hash"].item() == row["pilot_hash"]
            assert a.shape == (8, row["frames"])
            assert np.array_equal(a["errors"].sum(1), row["errors"])
            for key in ("ref_only", "arm_only"):
                assert not a[key][[0, 1, 2, 3, 7], 0].any()
        checks[row["rate"]].append(row)
    for rate, expected in [(10, (22, 470, 2545)), (20, (1, 47, 238)), (40, (7, 672, 25745))]:
        v = checks[rate]
        assert (len(v), sum(r["frames"] for r in v), sum(r["errors"][0] for r in v)) == expected
