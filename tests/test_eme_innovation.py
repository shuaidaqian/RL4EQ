"""逐频率比对导频似然，测试两类重选的分离与状态回滚。"""
import numpy as np
import pytest

from eme_change.receiver import Change
from eme_innovation import receiver as method
from eme_innovation.evidence import combine,evidence
from eme_transfer.run import BUNDLE
from tests.test_eme_age import inputs


def config():
    return method.projection(BUNDLE,11.32)


def test_decision_and_normalization():
    a = np.array([[1.,-3.],[1.,2.]])
    b = a+np.array([[0.,2.],[3.,-4.]])
    prior = np.array([[.55,.1],[.23,.12]])
    ratio,s,r = combine(a,b,prior)
    x,y = (np.exp(z)*prior for z in (a,b))
    assert np.isclose(ratio,np.log(y.sum()/x.sum()))
    assert np.allclose(s,x/x.sum()) and np.allclose(r,y/y.sum())
    assert np.isclose(combine(a-500,b-500,prior)[0],ratio)
    assert method.decide(0,.5)==(False,.5)
    assert not method.decide(3.,.02)[0] and method.decide(4.,.02)[0]
    with pytest.raises(ValueError):
        method.decide(np.inf,.02)
    with pytest.raises(ValueError):
        combine(a,b,np.zeros_like(a))


def test_two_predictive_distributions_are_normalized():
    dev = method.Responsive(config(),.29)
    dev.step(*inputs(0))
    rx,pilot = inputs(1)
    pred = dev.prediction
    m = dev.model
    w = m.weight.copy()
    d = evidence(pred,rx,pilot)
    assert np.array_equal(m.weight,w)
    known = np.r_[d.known,0.]
    c,v,mu = pred.parameters(known,pilot.copy(),pred.refiner.edge)
    flat = pred.channels(known[pred.index],pred.obs,pilot.copy())
    prior = w*(1-m.hazard)+dev.frequency.base*m.hazard
    # 用未经分解的旋转表和完整线性方程核对少量频点间的相对似然。
    assert np.array_equal(d.known[m.positions],pilot)
    for a,var,mean,post in [(c,v,mu,d.stay),(flat,pred.variance,np.zeros_like(mu),d.redraw)]:
        j = 0
        matrix = np.tril(a[j])+np.tril(a[j],-1).conj().T+np.diag(var[j])
        ids = [0,len(m.freq)//2,len(m.freq)-1]
        x = rx[m.positions,None]*m.rotate[:,ids]-mean[j,:,None]
        score = -(x.conj()*np.linalg.solve(matrix,x)).sum(0).real+np.log(prior[j,ids])
        got = np.log(post[j,ids])
        np.testing.assert_allclose(got-got[1],score-score[1],rtol=0,atol=1e-9)
    a = pred.update(rx,pilot)
    assert np.allclose(a.weight,d.stay,rtol=0,atol=1e-12)
    m.weight = w.copy()
    b = pred.original.update(rx,pilot)
    assert np.allclose(b.weight,d.redraw,rtol=0,atol=1e-12)


@pytest.mark.parametrize("link",["joint","switch"])
def test_no_event_reproduces_parent(monkeypatch,link):
    cfg = config()
    a = method.Responsive(cfg,.29,link,"test")
    if link=="switch":
        rule,beta = cfg.parameters(.29)
        b = Change(cfg.model,cfg.adjacent,rule,.29,beta,"independent")
    else:
        b = cfg.receiver(.29)
    monkeypatch.setattr(method,"decide",lambda ratio,h:(False,0.))
    for i in range(5):
        y,info = a.step(*inputs(i))
        z,old = b.step(*inputs(i))
        assert np.array_equal(y,z)
        assert info["tested"]==(i>0) and not info["renewed"]
        assert info["hz"]==old["hz"] and np.array_equal(a.model.weight,b.model.weight)
    a.reset()
    assert a.message is None and a.refiner.edge is None and a.previous is None
    assert a.model.weight is None


@pytest.mark.parametrize("link",["joint","switch"])
def test_forced_redraw_keeps_soft_tail_and_clock(monkeypatch,link):
    a = method.Responsive(config(),.35,link)
    b = method.Responsive(config(),.35,link,"keep")
    for x in (a,b):
        x.step(*inputs(0))
    before = a.refiner.strength
    w = a.model.weight.copy()
    tail = a.previous.copy()
    with pytest.raises(ValueError):
        a.step(inputs(1)[0],np.ones(225))
    assert np.array_equal(a.model.weight,w) and np.array_equal(a.previous,tail)
    b.refiner.edge = b.message = None
    monkeypatch.setattr(method,"decide",lambda ratio,h:(True,1.))
    y,info = a.step(*inputs(1))
    z,other = b.step(*inputs(1))
    assert info["renewed"] and info["strength"]==0 and info["history"] and other["history"]
    assert a.refiner.strength==before and a.message is not None and a.refiner.edge is not None
    assert np.allclose(a.model.weight,b.model.weight,atol=1e-11,rtol=0)
    np.testing.assert_allclose(y,z,atol=1e-8,rtol=1e-8)
    assert np.array_equal(y>0,z>0)
