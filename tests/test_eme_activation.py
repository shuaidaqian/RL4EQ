"""分层仿射等价性和六条训练路线的匹配检查。"""
import numpy as np
from eme_activation.common import PLAN, read
from eme_activation.weights import deploy, initial_hashes
from eme_neural.feature import forward


def test_fold_without_cross_start_mixing():
    raw = {}
    for i, (a, b) in enumerate([(13, 24), (24, 24), (24, 6)]):
        raw[f"w{i}"] = np.sin(np.arange(3*a*b)*.341).reshape(3, b, a)/7
        raw[f"b{i}"] = np.cos(np.arange(3*b)*.137).reshape(3, b)/5
    x = np.arange(5*13).reshape(5, 13)/17.
    h = np.repeat(x[None], 3, axis=0)
    for i in range(3):
        h = h @ raw[f"w{i}"].transpose(0, 2, 1)+raw[f"b{i}"][:, None, :]
    collapsed = deploy("CRI", raw)
    assert len(collapsed) == 2
    assert np.max(np.abs(h.mean(0)-forward(x, collapsed))) < 1.e-12
    assert np.max(np.abs(h.mean(0)-forward(x, deploy("CR", raw)))) > .001
    assert len(set(initial_hashes(raw))) == 3


def test_names_and_readout_direction():
    p = read(PLAN)
    assert len(p["tests"]) == len(set(map(tuple, p["tests"]))) == 13
    for k in p["routes"]:
        assert k in p["base"] and k+"I" in p["base"]
        assert all(v[0] == k[0] for v in (k, k+"I"))
    assert len(p["base"]) == 14 and len(p["mix"]) == 13
