"""独立用线性高斯状态预测式核对单位折扣与复相位坐标。"""
import numpy as np
import pytest

from eme_linear.run import FIT, RULE, designs, read, checks
from eme_linear.receiver import device,work
from eme_transition.gaussian import adjoint,conditional,Message
from eme_transition.train import paired


@pytest.mark.parametrize("span",[4.1,8.,20.5])
def test_stationary_prediction_is_regularized_kalman(span):
    d = device("stationary",span,read(RULE),.3,1.)
    p,c = d.joint.pair(None,-3.8,6.)
    np.testing.assert_allclose(p,d.refiner.covs[0],atol=1.e-14,rtol=1.e-12)
    # 直接从未加微量对角项的平稳矩计算预测和创新协方差。
    f = c @ np.linalg.inv(p)
    q = p-f@p@adjoint(f)
    assert np.linalg.eigvalsh(q).min()>=-1.e-12
    mean = np.tile([.01-.008j,.0002+.0008j],(len(p),1))
    v = .37*p
    center,cov = conditional(p,p,c,Message(mean,v,p,6.),1.)
    np.testing.assert_allclose(center,(f@mean[...,None])[...,0],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(cov,q+f@v@adjoint(f),rtol=0,atol=2.e-9)
    assert np.allclose(c,d.joint.C*np.exp(2j*np.pi*6*1024/50000))


def test_fixed_first_frame_and_beta():
    wave = np.exp(2j*np.pi*np.arange(2048).reshape(2,-1)**2/827)
    pilots = np.sign(np.sin(.25+np.arange(448))).reshape(2,-1)
    methods = designs(read(FIT))
    groups = [work(k,14.,read(RULE),.5,opt,wave,pilots) for k,opt in methods]
    log = paired(groups,[r[0] for r in methods],np.ones((2,768)))
    checks(log[None],np.array([.5]),2,methods)
    assert np.array_equal(log["beta"][:,1],[.25,.5,.75,1.]*2)
