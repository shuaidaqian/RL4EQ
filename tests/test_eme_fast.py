"""复核轻量路径的实符号正负频率能量、长录波耗时和重启隔离。"""
from pathlib import Path
import os

import numpy as np
import pytest

from eme_moments.experiment import read
from eme_stream.benchmark import summarize
from lunar_fast.receiver import Fast, eigenvalues
from lunar_stream import Model

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"


def test_single_complex_path_response():
    u = np.ones((1024, 1), complex)
    h = np.zeros((581, 1), complex)
    h[10] = 1+2j
    weights = np.repeat([1., 2., 3., 4.], 256)
    g = eigenvalues(u, h, weights)
    np.testing.assert_allclose(g, np.broadcast_to(np.arange(1, 5)[:, None]*10., g.shape), atol=1e-12)


def test_timing_archives():
    for name in ("eme_latency01", "eme_fast01"):
        folder = RESULTS / name
        val = read(folder / "summary.json")
        rows = val.get("metrics", val)
        for arm, metrics in rows.items():
            hashes = set()
            for i, expected in enumerate(metrics):
                trial = read(folder / f"{arm}_{i}.json")
                actual = summarize(trial["times"], 50)
                assert len(trial["times"]) == 1459
                for k in expected:
                    np.testing.assert_allclose(actual[k], expected[k], atol=1e-10)
                hashes.add(trial["decisions"])
            assert len(hashes) == 1 and len(metrics) == 3
        if "errors" in val:
            assert sum(val["errors"]["one_two"]) == 73766
            assert sum(t["missed"] for t in rows["one_two"]) == 628


@pytest.mark.skipif(not os.getenv("EME_FFTW"), reason="需要原生路径")
def test_restart_of_fast_model():
    model = Model.load(RESULTS / "eme_export_stream01/track.npz")
    rule = read(RESULTS / "eme_learned01/rule.json")
    session = Fast(model, rule, .35, tol=.01, steps=1, rounds=2)
    y = np.exp(.18j*np.arange(1024))
    pilots = np.where(np.arange(224) % 3, -1., 1.)
    start, info = session.step(y, pilots)
    assert info["alpha"] == .5 and info["residual"] < .0105
    session.step(y, pilots)
    session.reset()
    assert session.output is None and session.previous is None
    np.testing.assert_array_equal(start, session.step(y, pilots)[0])
