"""按元数据隔离来源，并核对物理先验、时滞表和条件检验。"""
import os
from math import comb

import numpy as np
import pytest

from eme_holdout.analysis import contrast
from eme_holdout.catalog import CAT, read, used
from eme_holdout.controls import EXTRA, HZ, REFERENCE, law, prepare, weights, worker
from eme_holdout.run import PLAN, selection, dev
from eme_transition.train import paired


def test_disjoint():
    stamps = [s for s, _ in selection()]
    assert len(stamps) == len(set(stamps)) == 55
    assert not set(stamps).intersection(used())
    assert not any(s.startswith("2025-09-10") for s in stamps)
    assert set(read(CAT)["omitted"]) == {"2025-06-21T08:47:23", "2025-09-16T13:20:15",
                                        "2025-09-16T14:33:48"}


def test_priors():
    empirical = law(REFERENCE).mass[0]
    for kind in EXTRA:
        a = weights(kind)
        assert np.all(a >= 0)
        np.testing.assert_allclose(a, a[:, ::-1], atol=1e-14)
        np.testing.assert_allclose(a.sum(), 1.)
        model, b = prepare(kind, 5.63)
        np.testing.assert_allclose(b[:, :33], model.moments[0], atol=1e-13)
    np.testing.assert_allclose(weights("sphere").sum(1), weights("scaled").sum(1))
    np.testing.assert_allclose(weights("spread") @ HZ**2, empirical @ HZ**2, atol=1e-14)
    for name in ("measured_sphere", "spread"):
        np.testing.assert_allclose(weights(name).sum(1), empirical.sum(1))
    variance = weights("sphere") @ HZ**2 / weights("sphere").sum(1)
    assert variance[0] < variance[50] < variance[500]


def test_holm_and_date_reversal():
    dates = np.array(["a"]*45+["b"]*10)
    e = np.zeros((55, 4, 3), int)
    e[:, :, 1] = 2
    e[:45, :, 2] = 2
    out = contrast(e, dates, {"first": (1, 0), "second": (2, 0)}, 1)
    assert out["first"]["supported"] and out["first"]["holm"] == 2./2**55
    other = out["second"]
    assert other["ties"] == 10 and not other["supported"]
    assert abs(other["p_bound"]-sum(comb(55, n) for n in range(45, 56))/2**55)<1e-14


@pytest.mark.skipif(not os.environ.get("EME_FFTW"), reason="需要原生数值库")
def test_artificial_frame_interfaces():
    x = np.arange(3*1024).reshape(3, -1)
    rx = np.exp(.213j*x*x)
    p = np.sign(np.cos(.7*x[:, :224]**2))
    rule, plan = read(dev.RULE), read(PLAN)
    policy = {k: read(dev.POLICY)["policy"][k] for k in ("discount", "centers")}
    results = [worker(k, 7., rule, .3, (method, policy), rx, p) for k, method in plan["arms"]]
    a = paired(results, [k for k, _ in plan["arms"]], np.ones((3, 768)))
    assert a.shape == (12, 3)
    assert not np.any(a["arm_only"][[0, 1, 2, 3, 7], 0])
