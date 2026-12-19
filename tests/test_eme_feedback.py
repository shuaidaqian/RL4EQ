"""预测分数的几何意义、作用时序、输入隔离和重置。"""
import os
from ctypes.util import find_library

import numpy as np
import pytest

from eme_bridge.receiver import Edge, condition, marginal
from eme_compact.receiver import CompactReceiver
from eme_feedback.receiver import Policy, Prediction, FeedbackReceiver, transport
from eme_native.build import LIBRARY


def test_transfer_consistent_with_edge_condition():
    m = CompactReceiver(20,.25)
    s = m.refiner
    c = s.covs[0]
    v = marginal(c, s.basis[0])
    edge = Edge(np.sqrt(v)*1j, .2*v, v)
    p = Policy()
    mu, var = transport(v,edge,p.candidates)
    for j,b in enumerate(p.candidates):
        a,h = condition(c,s.basis[0],edge,b)
        np.testing.assert_allclose(mu[j], a @ s.basis[0], atol=1e-10)
        np.testing.assert_allclose(var[j], marginal(h,s.basis[0]), atol=1e-10)


def test_uninformative_edge_and_zero_candidate():
    m = CompactReceiver(10,.25).model
    f = Prediction(m,Policy())
    power = m.w[1].sum(-1)
    y = np.exp(.78j*np.arange(1024))
    pilot = np.ones(224)
    prob = np.array([0.,1.])
    edge = Edge(np.sqrt(power)*1j, power, power)
    a = f.losses(edge,None,y,pilot,prob,.1)
    np.testing.assert_allclose(a, np.log(1.25)+1/1.25)
    b = f.losses(Edge(edge.mean,.25*power,power),None,y,pilot,prob,.1)
    assert abs(b[0]-a[0]) < 1e-12 and np.ptp(b)>1e-6
    # 当帧只有更新导频时刻的观测参与此项分数。
    masked = y.copy()
    masked[m.layout.data] = 3000j
    np.testing.assert_array_equal(f.losses(edge,None,masked,pilot,prob,.1), a)
    assert f.next_scores(np.zeros(4),np.arange(4.)).argmax()==0


@pytest.mark.skipif(not LIBRARY.is_file() or not (os.getenv("EME_FFTW") or find_library("fftw3")),
                    reason="原生库未配置")
def test_previous_only_and_reset(monkeypatch):
    m = FeedbackReceiver(50,.55)
    y = np.cos(.135*np.arange(1024)**2)+.4j
    p = np.sign(np.sin(.87*np.arange(224)+.1))
    with pytest.raises(ValueError):
        m.step(y,np.ones(1024))
    z,d1 = m.step(y,p)
    _,d2 = m.step(y*1j,p)
    assert d1["strength"] == d2["strength"] == np.mean(Policy().candidates)
    assert "losses" not in d1 and len(d2["losses"])==4
    old = m.scores.copy()
    edge, tail, weights = m.refiner.edge, m.previous, m.model.weight
    with monkeypatch.context() as ctx:
        ctx.setattr(m.prediction,"losses",lambda *args: np.full(4,np.inf))
        with np.errstate(invalid="ignore"), pytest.raises(ArithmeticError):
            m.step(y,p)
    assert m.refiner.edge is edge and m.previous is tail and m.model.weight is weights
    np.testing.assert_array_equal(m.scores,old)
    _,d3 = m.step(y,p)
    assert 0 <= d3["strength"] <= 1 and d2["strength"] != d3["strength"]
    m.reset()
    assert np.all(m.scores==0)
    np.testing.assert_allclose(z,m.step(y,p)[0])
