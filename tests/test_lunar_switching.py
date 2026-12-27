"""对齐部署入口、已有训练实现与接收后相位阶跃。"""
import numpy as np
import pytest

from eme_change.receiver import create
from eme_transition.train import RULE
from lunar_switching import receiver
from lunar_switching.real import events,rotate,PLAN,read,model,receive


def test_exact_timing_and_alternating_phase():
    plan = read(PLAN)
    assert len(events(1459,plan))==15 and len(events(102,plan))==1
    schedule = events(321,plan)
    y = np.ones((321,1024),complex)
    assert rotate(y,schedule,0.,50000) is y
    z = rotate(y,schedule,-11.,50000).reshape(-1)
    frequency = np.angle(z[1:]*z[:-1].conj())*(50000/(2*np.pi))
    first,second,third = [e["sample"] for e in schedule]
    assert np.all(z[:first+1]==1.)
    assert np.max(abs(frequency[first:second]+11))<1.e-7
    assert np.max(abs(frequency[second:third]))<1.e-7
    assert np.max(abs(frequency[third:]+11))<1.e-7
    assert schedule[0]["start"]==40 and schedule[1]["start"]==137
    with pytest.raises(ValueError):
        events(63,plan)


def test_stream_numerical_reference_and_native():
    y = np.exp(2j*np.pi*np.arange(4096).reshape(4,-1)**2/827)
    p = np.sign(np.cos(.25+np.arange(896))).reshape(4,-1)
    projected = model(13.2)
    _,beta = projected.parameters(.5)
    base = create("independent",13.2,read(RULE),.5,beta)
    exact = receiver(projected,.5)
    fast = receiver(projected,.5,version="native")
    for frame,(r,k) in enumerate(zip(y,p,strict=True)):
        z,info = exact.step(r,k)
        b,_ = base.step(r,k)
        f,_ = fast.step(r,k)
        assert np.array_equal(b,z)
        assert np.array_equal(f>0,z>0)
        assert np.max(abs(f-z))<1e-6
        assert info["history"]==(frame!=0)
    exact.reset()
    assert not exact.step(y[0],p[0])[1]["history"]
    with pytest.raises(ValueError):
        receiver(projected,.5,version="bad")


def test_arms_share_initial_prediction():
    y = np.exp(2j*np.pi*np.arange(2048).reshape(2,-1)**2/827)
    p = np.sign(np.cos(.25+np.arange(448))).reshape(2,-1)
    outputs = [receive(k,12.,.5,y,p)[0] for k in read(PLAN)["arms"]]
    for j in (1,2):
        assert np.array_equal(outputs[0][0],outputs[j][0])
    assert np.array_equal(outputs[3][0],outputs[4][0])
