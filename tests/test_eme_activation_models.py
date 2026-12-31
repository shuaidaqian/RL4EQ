"""核验相同初始化、数据、更新次数和部署。所有读出必须使用同一条在线历史。"""
import numpy as np

from eme_activation.common import (CAL, LOCK, MODEL, OUT, PLAN, REGISTRY, earlier, LAYOUT, read)
from eme_activation.calibration import model_lock
from eme_activation.receiver import parameters, receive
from eme_activation.weights import audit
from eme_neural.data import PLAN as SECOND, training_plan, waveform
from eme_calibrated_prior.receiver import receive as original


def test_all_weights():
    p = read(PLAN)
    audit()
    assert model_lock() == read(CAL)
    q, = (r for r in read(REGISTRY)["experiments"] if r["experiment"] == p["experiment"]+"_training")
    assert q["status"] == "completed" and q["seeds"] == p["starts"]
    assert read(LOCK) and len(read(MODEL)["files"]) == 20
    for name in p["routes"]:
        pair = [read(OUT/(method+".json")) for method in (name, name+"I")]
        for k in ("initial", "rows", "steps", "epochs"):
            assert pair[0][k] == pair[1][k]
        assert pair[0]["activation"] == "SiLU" and pair[1]["activation"] == "identity"
        assert pair[0]["steps"] == 1356
        for method, count in ((name, 1086), (name+"I", 84)):
            arrays = parameters(method)
            assert sum(v.size for v in arrays.values()) == 3*count
            assert all(not v.flags.writeable for v in arrays.values())


def test_last_readout_only():
    p = read(PLAN)
    conf = read(SECOND)
    item = next(training_plan(conf))
    _, x, y, nv = waveform(item, conf)
    w, k = y[1, :3], x[:3, LAYOUT.pilots]
    z, f, _ = receive(item["span"], nv[1], w, k, p, None)
    assert z.shape == (len(p["base"]), 3, 768)
    old, _, h, _, _ = original(item["span"], nv[1], ["A", "F"], w, k, False)
    assert np.array_equal(old, np.packbits(z[[0, -1]] > 0, axis=-1))
    assert np.array_equal(f, h)
    w[-1] *= -1.
    k[-1] *= -1.
    alt, g, _ = receive(item["span"], nv[1], w, k, p, None)
    assert np.array_equal(alt[:, :-1], z[:, :-1]) and np.array_equal(f[:-1], g[:-1])
    assert len(earlier.methods(p)) == 27
