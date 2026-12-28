"""最小相对熵校准、采样边界和两批检验。"""
import numpy as np
import pytest

from eme_modelcase.channel import distribution
from eme_projection.prior import J,CELL,SIZES,tilt,fit,inflate,calibrate,totals
from eme_projection.analysis import combined
from eme_projection.run import PLAN,read


def test_frequency_mass_and_moment_constraints():
    models,stats = fit()
    e = models["E"].mass
    q = totals(e)
    assert list(models)==read(PLAN)["arms"]
    assert np.array_equal(SIZES,np.r_[4,[5]*99,82])
    assert np.array_equal(CELL[distribution()[1]],np.arange(100))
    assert CELL[498]==99 and CELL[499]==100
    assert np.isclose(q[-1],stats["tail"])
    target = q[:-1]@J/(1.-q[-1])
    assert np.isclose(stats["mean_cell"],target)
    for key in ("P0","P","U"):
        r,u = (models[key+k].mass for k in ("R","M"))
        assert np.isclose(r.sum(),1.) and np.isclose(u.sum(),1.)
        v = totals(r)
        np.testing.assert_allclose(v,totals(u),atol=1e-15)
        assert np.isclose(v[-1],q[-1])
        if key=="P0":
            np.testing.assert_allclose(v[:-1]/(1-v[-1]),distribution()[2])
        else:
            assert abs(v[:-1]@J/(1-v[-1])-target)<1e-10
        np.testing.assert_allclose(u/(v[CELL,None]),e/(q[CELL,None]),atol=1e-14)
        np.testing.assert_allclose(r.sum(1),v[CELL]/SIZES[CELL],atol=1e-14)
        for v0 in models.values():
            assert v0.centers==models["E"].centers
            assert v0.alpha==models["E"].alpha and v0.discount==models["E"].discount


def test_projection_orthogonality():
    r = distribution()[2]
    q,a = tilt(r,r@J)
    np.testing.assert_allclose(q,r)
    assert abs(a)<1e-12
    p,a = tilt(r,8.)
    assert a<0 and np.isclose(p@J,8.)
    # 与 p 同一均值的可行分布，直接核对 KL 的勾股恒等式。
    x = p.copy()
    x[:3] += np.array([.005,-.010,.005])
    def kl(u,v):
        return u@np.log(u/v)
    assert kl(x,r)>kl(p,r)
    assert abs(kl(x,r)-kl(x,p)-kl(p,r))<1e-12
    with pytest.raises(ValueError):
        tilt(r,0.)
    with pytest.raises(ValueError):
        calibrate(10.,1.)
    with pytest.raises(ValueError):
        inflate(np.ones(101))


def test_combined_holm_covers_both_groups():
    p = read(PLAN)
    e = np.zeros((76,4,2,8,96),dtype=np.int16)
    e[:,:,:,2] = 1
    dates = np.array(["a"]*21+["b"]*55)
    s = combined(p,e,dates)
    assert s["replicated"]==["cal_R"]
    for k,n,m in [("A",21,15),("B",55,16)]:
        t = s["cohorts"][k]["tests"]
        assert t["cal_R"]["wins"]==n and t["cal_R"]["holm"]==m*2.**(-n)
        assert t["shape_R"]["ties"]==n
        assert not t["shape_R"]["supported"]
