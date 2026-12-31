"""封存后按帧单独部署时，应和共用前端的评估读出完全一致。"""
import numpy as np

from eme_neural.data import PLAN as SECOND, training_plan, waveform
from eme_scorecal.common import (EVAL, FIT, LAYOUT, LOCK, OUT, PLAN, REGISTRY, methods,
                                 read, verify)
from eme_scorecal.receiver import Calibrated, coefficients, receive
from eme_scorecal.run import evaluation_lock


def test_calibration_provenance():
    verify()
    p, f = read(PLAN), read(FIT)
    assert evaluation_lock() == read(EVAL)
    assert len(read(OUT/"training.json")["rows"]) == 33
    rows = read(LOCK)["items"]["training"]
    registered, = (v for v in read(REGISTRY)["experiments"]
                   if v["experiment"] == p["experiment"]+"_training")
    assert registered["seeds"] == [r["stimulus"] for r in rows]
    assert registered["status"] == "completed"
    assert len(set(r["id"].split("_")[0] for r in rows)) == 11
    for k, d in f["pair"].items():
        assert d["converged"] and d["projected_gradient"] <= 1.e-6
        assert d["nll"] <= min(f["single"][m]["nll"] for m in ("A", k))+1.e-8
    for v in np.geomspace(.001, 10., 11):
        one, two = coefficients(f, v)
        assert all(x > 0 for x in one.values())
        assert all(0. <= w[1]/w.sum() <= 1. for w in two.values())


def test_single_stream():
    p = read(PLAN)
    conf = read(SECOND)
    item = next(training_plan(conf))
    _, x, y, nv = waveform(item, conf)
    w, k, span = y[2, :3], x[:3, LAYOUT.pilots], item["span"]
    scores, hz, _ = receive(span, nv[2], w, k, p, read(FIT))
    for name in ("A", "C", "TC", "TB", "TCR", "TF", "GC"):
        device = Calibrated(span, nv[2], name)
        for i in range(len(w)):
            z, d = device.step(w[i], k[i])
            assert d["hz"] == hz[i] and d["residual"] <= 1.05e-5
            assert np.array_equal(scores[methods(p).index(name), i], z)
