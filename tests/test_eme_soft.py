"""用显式矩阵独立复核时变卷积、正则化后验与发射标签边界。"""
import json
import numpy as np
import pytest

from eme_tail.model import PilotModel, prior_bank
from eme_soft.replay import Receiver
from eme_soft.state import (Convolution, Regression, Channel, GRID, N, Smoother,
                            symbols, detect)
from measured_eme.observations import ROOT


def test_fft_adjoint_and_diagonal():
    n,l,r = 23,8,3
    t = np.arange(n)
    u = np.exp(.11j*t[:,None]*np.arange(r))
    mu = np.sin(t**2)
    h = np.exp(.3j*np.arange(l*r).reshape(l,r)**2)
    idx = t[:,None]-np.arange(l)
    reg = Regression(u,mu,l)
    a = (mu[idx]*(idx>=0))[:,:,None]*u[:,None,:]
    y = np.exp(.1j*t**2)
    np.testing.assert_allclose(reg.forward(h),np.einsum("nlr,lr->n",a,h),atol=2e-12)
    np.testing.assert_allclose(reg.adjoint(y),np.einsum("nlr,n->lr",a.conj(),y),atol=2e-12)
    v = 1/(1.+t)
    np.testing.assert_allclose(reg.diagonal(v),np.einsum("nlr,nls,n->lrs",a.conj(),a,v),atol=2e-12)
    ch = Channel(u,h,np.zeros(n),{})
    conv = Convolution(ch)
    matrix = np.zeros((n,n),complex)
    for i in range(n):
        for j in range(min(l,i+1)):
            matrix[i,i-j] = u[i] @ h[j]
    np.testing.assert_allclose(conv.forward(mu),matrix@mu,atol=2e-12)
    np.testing.assert_allclose(conv.adjoint(y),matrix.conj().T@y,atol=2e-12)
    np.testing.assert_allclose(conv.previous_power(ch),
        (abs(u @ h.T)**2*(idx<0)).sum(1),atol=2e-12)


def test_soft_state_dense_conditional_mean():
    model = PilotModel(10,.3,prior_bank(10,"joint"))
    sm = Smoother(model,2)
    x = np.sign(np.cos(np.arange(N)**2))
    y = (x+np.roll(x,3)*.3j)*np.exp(-1.4j*np.arange(N)/N)
    post = model.update(y,x[model.positions])
    mu = symbols(post.known,model.layout.data,x*.6)
    ch = sm.estimate(y,mu,post)
    # 与直接构造 1024×234 的复数矩阵并按一般岭回归求解对照。
    cov = np.einsum("q,qlij->lij",post.weight.sum(1),sm.covs)
    vals,vecs = np.linalg.eigh(cov)
    root = vecs*np.sqrt(vals.clip(min=0))[:,None,:]
    idx = np.arange(N)[:,None]-np.arange(model.length)
    m = np.where(idx<0,0.,mu[idx.clip(min=0)])
    u = np.einsum("ng,lgh->nlh",ch.basis,root)
    a = (m[:,:,None]*u).reshape(N,-1)
    v = model.noise+np.maximum(0.,1.-m**2@(post.weight.sum(1)@sm.marginal))
    adj = a.conj().T/v
    b = np.linalg.solve(adj@a+np.eye(a.shape[1]),adj@y)
    ref = np.einsum("nlh,lh->nl",u,b.reshape(model.length,-1))
    assert np.linalg.norm(ch.wave()-ref)/np.linalg.norm(ref)<1e-4
    assert ch.error.min()>=0


def test_soft_does_not_use_reserved_or_update_slow_state():
    x = np.sign(np.cos(np.arange(N)**2))
    priors = prior_bank(10,"joint")
    a,b = [Receiver(10,.3,priors) for _ in range(2)]
    pilot = x[a.layout.pilots]
    y = x*np.exp(.1j*np.arange(N)/N)
    _ = list(a.estimates(y,pilot,["base","soft1","soft2","soft3"]))
    y[a.layout.data] *= -1.
    _ = list(b.estimates(y,pilot,["base"]))
    np.testing.assert_array_equal(a.model.weight,b.model.weight)
    known = np.zeros(N)
    known[a.layout.pilots] = pilot
    z = symbols(known,a.layout.data,x*.7)
    assert np.count_nonzero(z)==992
    np.testing.assert_array_equal(z[a.layout.pilots],pilot)
    with pytest.raises(ValueError):
        list(a.estimates(y,x,["soft1"]))
    with pytest.raises(ValueError):
        list(a.estimates(np.tile(y,2),pilot,["soft1"]))


def test_soft_archive():
    d = ROOT/"docs/results"
    a = [json.loads(s) for s in (d/"eme_soft_dev01/frames.jsonl").read_text().splitlines()]
    assert len(a)==len({(r["session"],r["mode"],r["arm"],r["frame"]) for r in a})==9912
    b = [json.loads(s) for s in (d/"eme_tail_dev01/frames.jsonl").read_text().splitlines()]
    ref = {(r["session"],r["mode"],r["frame"]):r["errors"] for r in b if r["nodes"]==0}
    for r in a:
        assert r["bits"]==768 and 0<=r["errors"]<=768
        assert ref[r["session"],r["mode"],r["frame"]] == r["errors"]+r["fixed"]-r["extra"]
        assert r["residual"] <= 1.05e-5
