"""核对复用校准和逐帧单路接口。"""
import numpy as np
from eme_activation.calibration import evaluation_lock, TRACE
from eme_activation.common import EVAL, FIT, LAYOUT, PLAN, earlier, read
from eme_activation.receiver import receive, Equalizer
from eme_neural.data import PLAN as SECOND, training_plan, waveform


def test_repeated_labels_and_calibration():
    current, old = read(TRACE)["rows"], read(earlier.OUT/"training.json")["rows"]
    assert current.keys() == old.keys() and len(current) == 33
    for k, v in current.items():
        assert all(v[a] == old[k][a] for a in ("hz", "wave", "tx", "pilots", "noise"))
        assert all(v["hashes"][a] == old[k]["hashes"][a] for a in ("A", "F"))
    fit, prior = read(FIT), read(earlier.FIT)
    assert evaluation_lock() == read(EVAL)
    for key, name in (("single", "A"), ("single", "F"), ("pair", "F")):
        assert fit[key][name]["weights"] == prior[key][name]["weights"]
    assert all(x["projected_gradient"] < 1.e-6 for k in ("single", "pair") for x in fit[k].values())


def test_decision_stream():
    plan = read(PLAN)
    p = read(SECOND)
    item = next(training_plan(p))
    _, x, y, nv = waveform(item, p)
    wave, k, noise = y[1, :3], x[:3, LAYOUT.pilots], nv[1]
    reference, hz, _ = receive(item["span"], noise, wave, k, plan, read(FIT))
    for name in ("A", "B", "TC", "TCRI", "TBRI", "TCR", "TF"):
        device = Equalizer(item["span"], noise, name)
        for i in range(len(k)):
            z, d = device.step(wave[i], k[i])
            assert d["hz"] == hz[i]
            assert np.array_equal(np.packbits(z > 0), reference[earlier.methods(plan).index(name), i])
