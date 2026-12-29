"""以解析功率序列和非随机复样本检查因果开关、边界和状态。"""
import numpy as np
import pytest

from eme_gain.guard import PowerGate,Guarded,choose,log_power,threshold
from eme_gain.receiver import receive,projection
from eme_integrated.run import PR


def test_limit_and_hysteresis():
    centers = [.1,.2,.8,1.]
    limits = [4,3,2,1]
    assert [threshold(n,centers,limits) for n in centers]==[1.,2.,3.,4.]
    assert threshold(.4,centers,limits)==2.
    gate = PowerGate(1.)
    # 阈值处关闭。以固定参考回升到半个阈值时立即返回，不能逐帧移动参考。
    levels = [0,-1.,-2.2,-2.1,-1.6,-1.5,-2.4,-3.5,-3.4,-2.85]
    assert [gate.update(u) for u in levels]==[0,0,1,1,1,0,0,1,1,0]
    gate.reset()
    assert not gate.update(-20.)
    with pytest.raises(ValueError):
        gate.update(np.nan)
    with pytest.raises(ValueError):
        log_power(np.zeros(1024,complex))
    with pytest.raises(ValueError):
        threshold(.1,centers,[0]*4)


def test_gate_prefix():
    p = np.array([1.,.92,.21,.34,1.,1.,.08])
    y = np.sqrt(p[:,None])*np.ones((len(p),1024),complex)
    level,flag = choose(y,.7)
    np.testing.assert_allclose(level,np.log(p),atol=1.e-14)
    assert flag.tolist()==[False,False,True,True,False,False,True]
    for i in range(1,len(y)):
        np.testing.assert_array_equal(choose(y[:i],.7)[1],flag[:i])


def test_separate_online_streams():
    t = np.arange(6*1024).reshape(6,-1)
    y = np.exp(.014j*t*t)*np.array([1.,.43,.42,.95,1.,.27])[:,None]
    p = np.sign(np.cos(.19+np.arange(6*224))).reshape(6,-1)
    scale = .09
    rx = Guarded(projection(PR,13.2),.1,scale,[.6]*4)
    with pytest.raises(ValueError):
        rx.step(y[0],np.ones(256))
    a,b = [receive(PR,13.2,.1,(scale,mode),y,p)[0] for mode in ("sp","pilot")]
    sel = choose(y,.6)[1]
    assert not sel[0] and sel.any() and not sel[-2]
    assert (a!=b).any()
    for _ in range(2):
        out = [rx.step(wave,known) for wave,known in zip(y,p,strict=True)]
        np.testing.assert_array_equal(np.packbits(np.stack([z>0 for z,d in out]),axis=-1),
                                      np.where(sel[:,None],b,a))
        np.testing.assert_array_equal([d["active"] for z,d in out],sel)
        rx.reset()
