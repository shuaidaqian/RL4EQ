"""验证不写回的预测组与持续组从相同信息出发。"""
import numpy as np
import pytest

from eme_age.receiver import History,load,receive
from eme_transfer.run import BUNDLE


def inputs(i):
    k = np.arange(1024)
    wave = np.sin(.0023*k*k+.1*i)+1j*np.cos(.007*k+.021*i*k)
    p = np.where((np.arange(224)*17+i*23)%31<15,1.,-1.)
    return wave,p


def build(key):
    return History(load(BUNDLE,7.9).receiver(.3),key)


def test_common_start_and_clean_reset():
    devices = [build(mode) for mode in ("joint","anchor","fresh")]
    for i in range(3):
        out = [d.step(*inputs(i))[0] for d in devices]
        if i==0:
            first = out[0]
            assert np.array_equal(out[0],out[2])
        if i<2:
            assert np.array_equal(out[0],out[1])
        assert devices[2].d.message is None and devices[2].d.refiner.edge is None
        assert devices[2].d.model.weight is not None and devices[2].d.previous is not None
    for d in devices:
        d.reset()
        assert d.age==0 and d.d.previous is None and d.d.message is None
        np.testing.assert_array_equal(first,d.step(*inputs(0))[0])


def test_intervening_observations_do_not_change_anchor_evidence():
    a,b = build("anchor"),build("anchor")
    a.step(*inputs(0))
    b.step(*inputs(0))
    initial = a.d.model.weight.copy()
    for k in range(1,6):
        a.step(*inputs(k))
        b.step(*inputs(k+13))
        expected = a.d.frequency.base+(1-a.d.model.hazard)**k*(initial-a.d.frequency.base)
        np.testing.assert_allclose(a.d.model.weight,expected,rtol=0,atol=1e-14)
        assert np.array_equal(a.d.model.weight,b.d.model.weight)
        for x,y in ((a.d.message,b.d.message),(a.d.refiner.edge,b.d.refiner.edge)):
            for key in vars(x):
                assert np.array_equal(getattr(x,key),getattr(y,key))
        assert not np.array_equal(a.d.previous,b.d.previous)
        v = a.d.message.variance
        assert np.linalg.eigvalsh(v).min()>-1e-12
        assert np.linalg.eigvalsh(a.d.message.base-v).min()>-1e-12
    assert not np.array_equal(a.d.model.weight,initial)


def test_reject_data_as_pilots():
    with pytest.raises(ValueError):
        receive(BUNDLE,7.9,.3,"joint",np.zeros((2,1024),complex),np.ones((2,256)))
    with pytest.raises(ValueError):
        build("other")

def test_block_alignment_and_effects(monkeypatch):
    from eme_age import run
    from eme_age.analysis import compare,validate
    p = dict(run.read(run.PLAN),windows=1,frames=64)
    class Completed:
        def __init__(self,n):
            self.n = n
        def result(self):
            return np.zeros((self.n,96),np.uint8),np.zeros(self.n),0.
    class Local:
        def submit(self,func,path,span,n,arm,y,pilot):
            assert func is receive and len(y) in (64,24,5)
            assert pilot.shape==(len(y),224)
            assert np.all(y[-1]==63)
            assert np.all(y[0]==64-len(y))
            assert np.all(pilot==1.)
            return Completed(len(y))
    monkeypatch.setattr(run,"acquisition_noise",lambda *args:.31)
    tx = np.ones((69,1024))
    for j in range(64):
        tx[5+j,np.flatnonzero(run.LAYOUT.data)[j:]] = -1
    signal = np.repeat(np.arange(-5,64),1024).astype(complex)
    result = run.score_waveforms(Local(),p,8.,tx.ravel(),signal,np.zeros_like(signal))
    e = validate(result,p)
    for start,age in [(0,64),(64,24),(88,5)]:
        assert np.array_equal(e[1,0,0,start:start+age],np.arange(64-age,64))
    values = compare(e[None],p)
    for k,v in values.items():
        assert v[0]==(-59/768 if k.startswith("natural") else 0)
    e[:,:,1,61:64] += 7
    e[:,:,1,90:93] += 2
    e[:,:,2,59:64] += 3
    effects = compare(e[None],p)
    assert effects["growth_0"][0]==5/768
    assert effects["late_15"][0]==21/(5*768)
    assert effects["channel_5"][0]==3/768
    result["wrong"][0,0,1,89,2] = 1
    with pytest.raises(ValueError,match="前两帧"):
        validate(result,p)
