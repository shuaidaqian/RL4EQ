"""检验公共频移的边缘化、时滞投影和三类在线状态。"""
from ctypes.util import find_library
import os

import numpy as np
import pytest
from scipy.special import softmax

from eme_compact.receiver import CompactReceiver
from eme_moments.receiver import Projection, reset_component, Mode, MomentReceiver
from eme_native.build import LIBRARY
from eme_native.receiver import NativeReceiver
from eme_soft.online import Setting
from measured_eme.receiver import GRID, HZ


@pytest.mark.parametrize("rate",[10, 20, 40, 50])
def test_projected_moments(rate):
    obj = CompactReceiver(rate,.3)
    m,s = obj.model, obj.refiner
    basis = np.vstack([s.basis[::64],s.end])
    f = Projection(rate,m.freq,m.w,basis)
    weights = np.zeros((2,len(m.freq)))
    weights[:,8] = [.4,.6]
    np.testing.assert_allclose(f.condition(weights,m.freq[8]), s.covs, atol=1e-11)
    weights[:,20] = [.1,.2]
    weights[:,22] = [.2,.5]
    hz = 1.3
    projected = f.condition(weights,hz)
    assert np.linalg.eigvalsh(projected).min() > -1e-12
    normal = weights/weights.sum(1,keepdims=True)
    expected = np.zeros_like(projected)
    for j in (8,20,22):
        phase = np.exp(2j*np.pi*GRID[:,None]*(HZ+m.freq[j]-hz)/(1000*rate))
        coeff = basis.conj().T @ phase
        direct = np.einsum("gf,hf,qlf->qlgh",coeff,coeff.conj(),m.w,optimize=True)
        expected += normal[:,j,None,None,None]*direct
    np.testing.assert_allclose(projected,expected,atol=1e-11)


def test_reset_component():
    base = softmax(np.array([[2.,-1.],[.5,1.]]))
    prev = softmax(np.array([[3.,0.],[0.,-1.]]))
    like = np.exp(np.array([[-2.,1.],[.8,.1]]))
    h = .02
    density = ((1-h)*prev+h*base)*like
    cur = density/density.sum()
    fresh = reset_component(cur,prev,base,h)
    np.testing.assert_allclose(fresh,h*base*like/density.sum())
    np.testing.assert_allclose(fresh/fresh.sum(),base*like/(base*like).sum())
    assert 0 <= fresh.sum() <= 1


@pytest.mark.skipif(not LIBRARY.is_file() or not (os.getenv("EME_FFTW") or find_library("fftw3")),
                    reason="需本地原生加速库")
@pytest.mark.parametrize("name",["joint","product"])
def test_crossover_and_rollback(name,monkeypatch):
    config = Setting(rank=2,prior=name)
    ref = NativeReceiver(50,.47,config)
    old = MomentReceiver(50,.47,Mode(pilot=name,channel=name))
    new = MomentReceiver(50,.47,Mode(pilot=name,channel="product",moment="posterior",gate=True))
    y = np.exp(.0021j*np.arange(1024)**2)
    p = np.where(np.sin(np.arange(224)*.13)>0,1.,-1.)
    for i in range(3):
        args = np.roll(y,12*i), np.roll(p,15*i)
        a,d = ref.step(*args)
        b,e = old.step(*args)
        _,f = new.step(*args)
        np.testing.assert_allclose(a,b,atol=1e-9)
        assert d["hz"] == e["hz"] == f["hz"]
        assert f["strength"] == .5*(1.-f["reset_probability"])
        if i==0:
            assert not f["propagated"] and f["strength"] < 1e-14
    edge, tail, w, c = new.refiner.edge, new.previous, new.model.weight, new.refiner.covs
    def fail(*args):
        raise ArithmeticError
    with monkeypatch.context() as patch:
        patch.setattr(new.kernel,"detect",fail)
        with pytest.raises(ArithmeticError):
            new.step(y,p)
    assert new.refiner.edge is edge and new.previous is tail and new.model.weight is w
    assert new.refiner.covs is c and new.refiner.strength == .5
    new.reset()
    assert new.refiner.edge is new.previous is new.model.weight is None
