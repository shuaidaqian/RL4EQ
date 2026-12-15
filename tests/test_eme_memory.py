"""跨帧尾部的显式卷积与信息使用边界。"""
import json
import numpy as np
import pytest

from eme_stockert.archive import ROOT
from eme_soft.state import Regression, Convolution, Channel, detect
from eme_soft.online import StreamingReceiver, Setting, N


def test_preceding_symbols_dense_reference():
    n,l,k = 37,11,3
    t = np.arange(n)
    u = np.exp(2j*np.pi*t[:,None]*np.arange(k)/n)
    taps = np.exp(.3j*np.arange(l*k).reshape(l,k)**2)/8
    mu = np.sin(t+1)
    prev = np.cos(np.arange(l-1)**2)
    ids = t[:,None]-np.arange(l)
    x = np.r_[mu,prev][ids]
    reg = Regression(u,mu,l,prev)
    mat = x[:,:,None]*u[:,None,:]
    ch = Channel(u,taps,np.full(n,.1),{})
    h = ch.wave()
    v = np.linspace(.3,1.5,n)
    yr = (x*h).sum(axis=1)
    np.testing.assert_allclose(reg.forward(taps),yr,atol=1e-12)
    np.testing.assert_allclose(Convolution(ch).forward(mu,prev),yr,atol=1e-12)
    np.testing.assert_allclose(reg.adjoint(yr),np.einsum("nlm,n->lm",mat.conj(),yr),atol=1e-12)
    np.testing.assert_allclose(reg.diagonal(v),np.einsum("nlg,nlh,n->lgh",mat.conj(),mat,v),atol=1e-12)
    known = np.where(t%5==0,1.,0.)
    target = yr-(np.r_[known,prev][ids]*h).sum(1)
    original = np.zeros((n,n),complex)
    i,j = np.nonzero(ids>=0)
    original[i,ids[i,j]] = h[i,j]
    a = original[:,known==0]
    power = .4+.1+((abs(h)**2*(1-x**2))*(ids<0)).sum(1)
    adj = a.conj().T/power
    ref = np.linalg.solve((adj@a).real+.5*np.eye(a.shape[1]),(adj@target).real)
    z,_ = detect(ch,yr,known,.4,history=prev)
    np.testing.assert_allclose(z[known==0],ref,atol=2e-5)


def test_online_reset_and_history():
    x = np.sign(np.sin(np.arange(1,N+1)**2))
    receiver = StreamingReceiver(10,.2)
    known = x[receiver.layout.pilots]
    y = x*(.8+.6j)
    first,stats = receiver.step(y,known)
    assert not stats["history"]
    prev = receiver.previous.copy()
    assert len(prev)==116
    weights = receiver.model.weight.copy()
    with pytest.raises(ValueError):
        receiver.step(y,x)
    np.testing.assert_array_equal(receiver.model.weight,weights)
    np.testing.assert_array_equal(receiver.previous,prev)
    _,stats = receiver.step(y,known)
    assert stats["history"]
    receiver.reset()
    assert receiver.previous is None and receiver.model.weight is None
    again,_ = receiver.step(y,known)
    np.testing.assert_array_equal(first,again)
    free = StreamingReceiver(10,.2,Setting(hazard=1.,tail=False))
    free.step(-y,known)
    no_history,_ = free.step(y,known)
    np.testing.assert_allclose(no_history,first,atol=1e-10)


def test_deterministic_pairing():
    base = ROOT/"docs/results"
    rows = [json.loads(s) for s in (base/"eme_memory_dev01/frames.jsonl").read_text().splitlines()]
    ref = [json.loads(s) for s in (base/"eme_soft_dev01/frames.jsonl").read_text().splitlines()]
    target = {(r["session"],r["frame"]):r["errors"] for r in ref
              if r["arm"]=="soft3" and r["mode"]=="joint"}
    assert len(rows)==len({(r["session"],r["frame"],r["arm"]) for r in rows})==3776
    cases = {(r["session"],r["frame"],r["arm"]):r["errors"] for r in rows}
    for r in rows:
        key = r["session"],r["frame"]
        if r["arm"]=="frequency":
            assert target.pop(key)==r["errors"]
        assert cases[(*key,"online")]-r["errors"]==r["online_only"]-r["arm_only"]
        if r["frame"]==0 and r["arm"] in ("local","frequency","tail"):
            assert cases[(*key,"online")]==r["errors"]
    assert not target
