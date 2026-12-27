"""从遍历常数组合与独立单元最小损失检查离线策略。"""
from itertools import product

import numpy as np
import pytest

from eme_calibration.policy import choose,grid,fit,work
from eme_calibration.run import FIT,RULE,read


def test_honest_grid():
    opts = grid(read(FIT))
    assert len(opts)==12
    cost = (np.arange(48).reshape(4,12)*29+5)%19
    for kind in ("fixed","alpha","beta","both"):
        selected = choose(cost,opts,kind)
        def legal(ids):
            a,b = zip(*(opts[i] for i in ids),strict=True)
            return ((kind in ("alpha","both") or len(set(a))==1) and
                    (kind in ("beta","both") or len(set(b))==1))
        def total(ids):
            return sum(cost[i,j] for i,j in enumerate(ids))
        assert legal(selected)
        assert total(selected)==min(total(ids) for ids in product(range(12),repeat=4) if legal(ids))
        assert [opts[k] for k in choose(cost*0,opts,kind)]==[(0,.5)]*4
    with pytest.raises(ValueError):
        choose(cost,opts,"unknown")


def test_validation_never_selects():
    p = read(FIT)
    counts = (np.arange(11*4*24).reshape(11,4,24)*13+2)%17
    noise = np.tile([.1,.3,.6,1.],(11,1))
    a = fit(p,counts,noise,noise[0])
    counts[8:] = 10000-counts[8:]
    b = fit(p,counts,noise,noise[0])
    assert a["cells"]==b["cells"]
    for k in p["priors"]:
        for method,r in a["rules"][k].items():
            other = b["rules"][k][method]
            assert all(other[v]==r[v] for v in ("alpha","beta"))
            assert r["losses"][:8]==other["losses"][:8]
            assert r["losses"][8:]!=other["losses"][8:]
        for v in ("alpha","beta"):
            assert a["rules"][k]["shared"][v]==a["rules"]["measured"]["shared"][v]


def test_pair_of_extremes():
    rule = read(RULE)
    pilots = np.ones((2,224))
    y = np.exp(.007j*np.arange(2048)**2).reshape(2,-1)
    for model in ("measured","ring"):
        for alpha,beta in [(0.,1.),(1.,.25)]:
            bits,d = work((model,(alpha,)*4),12.,rule,.6,(beta,)*4,y,pilots)
            assert bits.shape==(2,96) and (d["beta"]==beta).all()
