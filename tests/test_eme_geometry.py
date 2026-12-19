"""核对星历时间、几何极限和缩放前后的能量与回归路径。"""
import numpy as np
import pytest

from eme_geometry.horizons import PLAN, summary, spread
from eme_geometry.law import GEO, learn, rank_for, width
from eme_geometry.receiver import build
from eme_compact.receiver import CompactReceiver
from eme_soft.online import Setting
from eme_tail.model import prior_bank
from eme_moments.experiment import read


def test_horizons_table():
    archive = read(GEO/"ephemerides.json")
    plan = read(PLAN)
    assert archive["plan"] == plan
    assert sum(q["rows"] for q in archive["requests"]) == sum(len(t) for t in archive["table"].values())
    out = summary(plan,archive["table"])
    expect = read(GEO/"summary.json")
    for k,row in out.items():
        for field,value in row.items():
            assert abs(expect[k][field]-value)<1e-8
        assert abs(row["width"]-row["half_5min"]) < .01
    # 虚拟匀速赤道运动。单站宽度应为 4 f R ω/c 的数值差分。
    table = {"dwingeloo":{"2025-01-01 00:00":[-.003,0],"2025-01-01 00:02":[.003,0]}}
    ref = 4*1.3e9*1737400*np.deg2rad(.003)/60/299792458.
    assert np.isclose(spread(table,"2025-01-01 00:01","dwingeloo",1300),ref,rtol=1e-8)
    table["other"] = {k:[-v[0],0] for k,v in table["dwingeloo"].items()}
    assert spread(table,"2025-01-01 00:01","other",1300) == 0.


@pytest.mark.parametrize("rate",[10,20,40,50])
def test_mass_time_and_delay(rate):
    f = width("zenodo" if rate!=50 else "stockert_bpsk")
    raw = learn(rate)
    w = learn(rate,f)
    product = learn(rate,f,True)
    np.testing.assert_allclose(raw.mass,prior_bank(rate,"joint"),atol=1e-14)
    np.testing.assert_allclose(w.mass.sum(2),raw.mass.sum(2),atol=1e-14)
    np.testing.assert_allclose(product.mass.sum(1),w.mass.sum(1),atol=1e-14)
    np.testing.assert_allclose(product.mass.sum(2),w.mass.sum(2),atol=1e-14)
    np.testing.assert_allclose(w.correlation([0])[:,0],raw.mass.sum(2),atol=1e-14)
    assert rank_for(w)=={10:6,20:4,40:4,50:2}[rate]
    if rate==50:
        assert np.array_equal(w.mass,raw.mass)
    for invalid in (0,-1,np.nan,np.inf):
        with pytest.raises(ValueError):
            learn(rate,invalid)


@pytest.mark.parametrize("rate",[10,50])
def test_original_and_scaled_paths(rate):
    rank = 4 if rate==10 else 2
    ref = CompactReceiver(rate,.5,Setting(rank=rank))
    obj = build(rate,.5,rank=rank,native=False)
    t = np.arange(1024)
    x = np.where(np.cos(.07*np.arange(224)**2)<0,1.,-1.)
    y = np.sin(.021*t**2)+1j*np.cos(.51*t)
    for _ in range(2):
        a,d = ref.step(y,x)
        b,e = obj.step(y,x)
        np.testing.assert_allclose(a,b,atol=2e-7)
        assert abs(d["hz"]-e["hz"])<1e-9
    z = build(rate,.5,target_hz=width("zenodo"),native=False)
    assert z.step(y,x)[0].shape==(768,)
