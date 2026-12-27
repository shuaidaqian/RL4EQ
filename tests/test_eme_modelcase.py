"""给每条径指定确定方位，核对物理延迟、功率、相位方向与卷积下标。"""
import numpy as np

from eme_modelcase.channel import C,RADIUS,design,distribution,propagate,synthesize
from eme_modelcase.run import PLAN,read


class ZeroPhase:
    def random(self,shape=()):
        return np.zeros(shape)


def test_physical_delay_and_convolution():
    tau,taps,power = distribution()
    np.testing.assert_array_equal(taps,1+5*np.arange(100))
    assert abs(power.sum()-1)<1e-14 and abs(power[0]-.14899740315998572)<1e-12
    np.testing.assert_allclose(tau*50000,taps-1,rtol=0,atol=1e-10)
    h = synthesize(24,120,1,ZeroPhase())
    np.testing.assert_allclose(np.sum(abs(h)**2,axis=1),1.,rtol=1e-12)
    assert not np.any(h[:,0]) and not np.any(h[:,497:])
    x = np.where(np.arange(1604)%13<5,1.,-1.)
    y = propagate(h,50000,x)
    i = np.arange(1024)
    tone = 12*np.sqrt(1-(1-C*tau/(2*RADIUS))**2)
    phase = np.exp(2j*np.pi*(1+i[:,None]/50000.)*tone[None,:])
    expected = ((x[580+i[:,None]-taps]*phase) @ np.sqrt(power))
    np.testing.assert_allclose(y,expected,rtol=0,atol=3e-5)


def test_prior_isolation_and_nominal_gains():
    p = read(PLAN)
    models = design(p)
    _,taps,power = distribution()
    base = models["measured"]
    for v in models.values():
        assert v.centers==base.centers and v.alpha==base.alpha and v.discount==base.discount
        assert not v.mass.flags.writeable
    def shape(v):
        return v.mass/v.mass.sum(1,keepdims=True)
    np.testing.assert_allclose(shape(models["exponential"]),shape(models["model"]),atol=1e-14)
    np.testing.assert_allclose(shape(base),shape(models["conditional"]),atol=1e-14)
    ideal = np.zeros(581)
    ideal[taps] = power
    for key in ("model","conditional"):
        raw = models[key].mass.sum(1)-p["epsilon"]*models["exponential"].mass.sum(1)
        np.testing.assert_allclose(raw/(1-p["epsilon"]),ideal,atol=1e-14)
