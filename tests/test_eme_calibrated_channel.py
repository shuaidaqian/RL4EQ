"""百径来源、功率守恒、最近邻结构与估噪阈值。"""
import numpy as np
import pytest

from eme_modelcase.channel import distribution
from eme_projection.prior import CELL
from eme_calibrated_prior.channel import constants, factor
from eme_calibrated_prior.receiver import selection,front


def test_receiver_projection():
    power,d,k,info=constants()
    cell=np.bincount(CELL,weights=power)
    ref=distribution()[2]
    q=ref*np.exp(info["theta_p"]*np.arange(100))
    np.testing.assert_allclose(q/q.sum(),cell[:-1]/cell[:-1].sum(),rtol=1.e-11)
    assert np.isclose(cell[-1],info["tail"])
    np.testing.assert_allclose(d*d+k*k,1.,atol=1.e-14)
    np.testing.assert_allclose(d[:-1]*k[1:],info["rho"],rtol=1.e-13)
    assert np.isclose(np.sum(np.sqrt(power[1:]*power[:-1])*d[:-1]*k[1:]),info["cross"])


def test_target_covariance():
    d,k=factor(.24,15)
    f=np.diag(d)+np.diag(k[1:],-1)
    v=np.eye(15)+np.eye(15,k=1)*.24+np.eye(15,k=-1)*.24
    np.testing.assert_allclose(f@f.T,v,atol=1.e-14)
    with pytest.raises(ValueError):
        factor(.55,581)


def test_decision_uses_original_slot():
    centers=front().centers
    assert [selection(x) for x in centers]==[(0,False),(1,False),(2,True),(3,True)]
    t=np.sqrt(centers[1]*centers[2])
    assert selection(t)==(1,False)
    assert selection(np.nextafter(t,np.inf))==(2,True)
    for bad in (0.,-1.,np.nan):
        with pytest.raises(ValueError):
            selection(bad)
