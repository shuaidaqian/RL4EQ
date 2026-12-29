"""以显式卷积矩阵与 BPSK 标量特例核对仅作事后解释的解析界。"""
import numpy as np
import pytest
from scipy.special import erfc

from eme_integrated.event import columns,bound,instant
from eme_chirp.replay import HOP,propagate


def test_columns_remove_future_rows():
    a = (np.arange(60).reshape(12,5)+1j)/20
    mat = np.zeros((12,12),complex)
    for i in range(12):
        for k in range(12):
            if 0<=i-k<5:
                mat[i,k] = a[i,i-k]
    np.testing.assert_allclose(columns(a),np.sum(abs(mat)**2,axis=0))
    assert columns(a)[-1]==abs(a[-1,0])**2


def test_single_symbol_complex_noise():
    power = np.array([0.,1.,2.])
    sigma2 = np.array([1.,.1])
    expected = .5*erfc(np.sqrt(power[None,:]/sigma2[:,None]))
    np.testing.assert_allclose(bound(power,sigma2),expected.mean(1),rtol=1e-13)
    with pytest.raises(ValueError):
        bound(power,np.zeros(2))


def test_interpolation_rebuilds_an_offset_frame():
    t = np.arange(21)
    h = np.zeros((len(t),581),complex)
    h[:,[1,17,580]] = np.exp(1j*t[:,None]*np.array([.1,.2,.35]))
    x = np.where(np.arange(3000)%7<3,1.,-1.)
    first = 6*HOP
    y = propagate(h,first,x)
    j = 631
    a = instant(h,first+j,1024)
    ref = np.lib.stride_tricks.sliding_window_view(x[j:j+1604],581)[:,::-1]
    np.testing.assert_allclose(np.sum(a*ref,axis=1),y[j:j+1024],atol=1e-11,rtol=0)
    with pytest.raises(ValueError):
        instant(h,0,1024)
