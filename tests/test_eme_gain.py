"""幅度证据直接求值、噪声坐标、状态与原接收器的一致性。"""
import json

import numpy as np
import pytest
from scipy.special import softmax

from eme_gain.receiver import Gain,estimate,posterior,scores,receive
from eme_gain.scale import grid,PARAM
from eme_innovation.receiver import projection,receive as original
from eme_integrated.run import PR

SCALE = json.loads(PARAM.read_text(encoding="utf8"))["log_rms"]


def waveform():
    t = np.arange(4*1024).reshape(4,1024)
    y = np.exp(1j*t*t/10.)
    p = np.sign(np.cos(.35+np.arange(4*224))).reshape(4,224)
    return y,p


def test_profile_shape():
    a,p = grid(SCALE)
    assert len(p)==9 and np.isclose(p.sum(),1.) and p[4]==p.max()
    assert (p>0).all() and a[4]==1.
    np.testing.assert_allclose(a*a[::-1],1.)
    with pytest.raises(ValueError):
        grid(0.)


def test_gaussian_change_of_units():
    # 复高斯向量的密度变换包含 2N log(a)。只比较归一化后的残差会遗漏这一项。
    t = np.arange(224)
    mu = np.exp(.12j*t)[None]*.2
    z = np.stack([np.exp(1j*t*t/43),np.cos(.2*t)],axis=1)
    w = np.array([[.4,1.2j],[.9j,.72],[1.,1.]])
    v = (.2+t/300)[None]
    c = np.eye(224)[None]*.57+.5*mu[:,:,None]*mu[:,None,:].conj()
    c0 = c.copy()
    levels = np.array([.65,1.,1.4])
    f = scores(c,v,mu,.1,z,w,levels)
    for k,a in enumerate(levels):
        mat = c[0]+np.diag(v[0]-.1+.1/a**2)
        for j in range(2):
            r = z@w[:2,j]/a-mu[0]
            value = -np.linalg.slogdet(mat)[1]-np.vdot(r,np.linalg.solve(mat,r)).real-448*np.log(a)
            assert abs(f[k,0,j]-value)<1.e-9
    np.testing.assert_array_equal(c0,c)


def test_marginalization():
    a = np.arange(12).reshape(2,2,3)/7.
    b = a[::-1].copy()
    freq = softmax(a[0])
    p = np.array([.13,.87])
    value = p*(((.98*np.exp(a)+.02*np.exp(b))*freq).sum((1,2)))
    np.testing.assert_allclose(posterior(a-4000,b-4000,freq,p,.02),value/value.sum())
    with pytest.raises(ValueError):
        posterior(a,b,freq,p,0.)


def test_original_reproduced():
    y,p = waveform()
    old,diag = original(PR,13.2,.1,("switch","test"),y,p)
    b,d = receive(PR,13.2,.1,(SCALE,"sp"),y,p)
    assert np.all(d["gain"]==1) and np.array_equal(old,b)
    for k in d.dtype.names[2:]:
        np.testing.assert_array_equal(diag[k],d[k])


def test_conditioning_uses_pilots_only():
    x = Gain(projection(PR,13.2),.1,SCALE,"pilot")
    y,p = waveform()
    x.step(y[0],p[0])
    prior = x.model.weight.copy()
    edge,msg,tail = x.refiner.edge,x.message,x.previous
    def prob(wave):
        return estimate(x,wave,p[1],x.levels,x.base_prob)
    u = prob(y[1])
    other = y[1].copy()
    other[~np.isin(np.arange(1024),x.model.positions)] = 400+290j
    np.testing.assert_array_equal(u,prob(other))
    assert x.shared
    x.shared = False
    np.testing.assert_allclose(u,prob(y[1]),atol=2e-12,rtol=2.e-12)
    assert edge is x.refiner.edge and x.message is msg and x.previous is tail
    np.testing.assert_array_equal(x.model.weight,prior)


@pytest.mark.parametrize("method",["power","pilot"])
def test_reset_and_noise(method):
    x = Gain(projection(PR,13.2),.1,SCALE,method)
    y,p = waveform()
    ref = x.prediction.variance
    a = [x.step(w,pilot) for w,pilot in zip(y,p,strict=True)]
    assert a[0][1]["gain"]==1 and x.model.noise==.1 and x.prediction.variance is ref
    assert any(d["gain"]!=1 for z,d in a)
    with pytest.raises(ValueError):
        x.step(y[0],np.ones(256))
    x.reset()
    assert x.slot==4
    for (z,d),w,pilot in zip(a,y,p,strict=True):
        z1,d1 = x.step(w,pilot)
        assert np.array_equal(z,z1) and d["gain"]==d1["gain"]
