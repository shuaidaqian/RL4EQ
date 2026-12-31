"""从已登记的训练样本验证频率、末级判决、边界、无未来信息和配对聚合。"""
import numpy as np
import pytest

from eme_calibrated_prior.receiver import receive as original
from eme_neural.data import PLAN as ORIGINAL, LAYOUT, training_plan, waveform
from eme_neural.feature import make
from eme_transfer.receiver import decode
from eme_ratecheck.analysis import per_file
from eme_ratecheck.common import PLAN, PR, methods, read
from eme_ratecheck.receiver import features, receive


@pytest.fixture(scope="module")
def case():
    p = read(ORIGINAL)
    row = next(training_plan(p))
    _, x, y, noise = waveform(row, p)
    return row["span"], noise[1], y[1, :3], x[:3, LAYOUT.pilots]


def test_features():
    for rate in (10, 20, 40, 50):
        n = round(11.6*rate)+1
        prior = np.full(n, 1/n)
        mu = np.exp(.11j*np.arange(n)) * np.sqrt(prior)
        data = mu, prior*.7, prior, .21, 12
        x, z, scale, gate = features(*data, rate)
        y, zn, sn, gn = features(*data, rate, physical=False)
        assert z.shape == (n, 3) and z[0, 0] == z[-1, -1] == 0
        assert np.allclose(z[:, 1]*scale, mu)
        assert np.array_equal(z, zn) and np.array_equal(scale, sn) and np.array_equal(gate, gn)
        assert np.array_equal(np.delete(x, [3, 4], -1), np.delete(y, [3, 4], -1))
        assert np.allclose(x[:, 3], (np.log(prior*(rate/50.))+9)/4)
        assert np.isclose(x[-1, 4], np.log1p(580)/3-1)
        if rate == 50:
            for a, b in zip(features(*data, rate), make(*data), strict=True):
                assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        features(*data, 20)


def test_back_to_reference(case):
    span, nv, w, k = case
    arms = read(PLAN)["arms"]
    x, h, _ = receive(50, span, nv, arms, w, k)
    ref, _, f, _, _ = original(span, nv, arms[:-4], w, k, False)
    assert np.array_equal(x[:-4], ref) and np.allclose(h, f, rtol=0., atol=1.e-10)
    assert np.array_equal(x[-4:], x[[arms.index(v[:-1]) for v in arms[-4:]]])


@pytest.mark.parametrize("rate", [10, 20, 40])
def test_frames(rate, case):
    span, nv, w, k = case
    arms = read(PLAN)["reset"]
    b, h, _ = receive(rate, span, nv, arms, w, k)
    a, d = decode(PR, "track", "shared", rate, nv, span, w, k)
    assert np.array_equal(a, b[0]) and np.array_equal(h, d["hz"])
    x, g, _ = receive(rate, span, nv, arms, w, k, True)
    assert np.array_equal(x[:, 0], b[:, 0]) and h[0] == g[0]
    for i in (1, 2):
        y, f = decode(PR, "track", "shared", rate, nv, span, w[i:i+1], k[i:i+1])
        assert np.array_equal(y[0], x[0, i]) and f["hz"][0] == g[i]
    wave, known = w.copy(), k.copy()
    wave[-1] *= -1
    known[-1] *= -1
    changed, f, _ = receive(rate, span, nv, arms, wave, known)
    assert np.array_equal(changed[:, :-1], b[:, :-1]) and np.array_equal(f[:-1], h[:-1])
    with pytest.raises(ValueError):
        receive(rate, span, nv, arms, w, k[:, :223])


def test_file_votes():
    p = read(PLAN)
    n = methods(p)
    v = np.zeros((len(n), 1, 96), np.uint8)
    v[0, 0, 0] = 255
    v[n.index("C"), 0, 0] = 15
    t = v.copy()
    t[0, 0, 0] = 0
    res = per_file([("one", v), ("one", v), ("two", t)], p)
    cmp = res["contrasts"]["C-A"]
    assert res["files"] == 2 and res["slots"] == 3 and res["bits"] == 2304
    assert cmp["wins"] == 1 and cmp["losses"] == 1 and cmp["equal_file_delta"] == 0
    assert (cmp["delta"], cmp["introduced"], cmp["corrected"]) == (-4, 4, 8)
    assert cmp["leave_one_range"] == [-8, 4]
