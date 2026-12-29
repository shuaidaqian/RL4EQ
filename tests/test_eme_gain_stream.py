"""只用解析波形检查连续压力测试的事件坐标和退出边界。"""
from collections import Counter

import numpy as np

from eme_gain.events import apply,schedule
from eme_gain.stream_run import PLAN,read,window


def test_event_balance_and_return():
    p = read(PLAN)
    for i in range(7):
        rows = schedule(p,i)
        assert [r["frame"] for r in rows]==list(range(32,2048,64))
        for kind in p["types"]:
            u = [(r["sign"],r["offset"]) for r in rows if r["kind"]==kind]
            assert Counter(u)==Counter((s,i) for s in [-1,1] for i in [0,256,512,768])
    clean = np.ones((2048,1024),complex)
    aux = clean*1j
    y = apply(clean,aux,p,2)
    untouched = np.ones(clean.size,bool)
    for r in schedule(p,2):
        t = r["frame"]*1024+r["offset"]
        untouched[t:t+8192] = False
        v = y.ravel()[t:t+8192]
        if r["kind"]=="slope":
            assert v[0]==1.
            np.testing.assert_allclose(v[1:]*v[:-1].conj(),np.exp(r["sign"]*2j*np.pi/8192),atol=2e-15)
        elif r["kind"]=="path":
            assert v[0]==v[-1]==1.
            assert (v[1024:-1024]==1j).all()
            np.testing.assert_allclose(abs(v),1.,atol=1.e-14)
        elif r["kind"]=="jump":
            np.testing.assert_allclose(v,np.exp(r["sign"]*1j*np.pi/3))
        else:
            assert (v==.60).all()
    assert np.all(y.ravel()[untouched]==1.) and np.all(clean==1.)


def test_identical_error_counts_can_mask_different_bits():
    errors = np.ones((2,4,7,8),np.int32)
    flips = np.full((4,7,8),2,np.int32)
    flag = np.zeros((2,4,8),bool)
    w = window(errors,flips,flag,np.arange(2,6))
    assert w["errors"][0]==w["errors"][1]==[16]*7
    assert w["flips"]==[32]*7 and w["bits"]==4*4*768
