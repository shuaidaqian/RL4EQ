"""匹配预训练规模和仿射系数部署的可复算约束。"""
import numpy as np
from eme_transfercheck.fit import slim, design, params, DIM
from eme_neural.feature import apply


def test_sample_count():
    a=np.arange(3*33*2).reshape(-1,2)
    f=slim(a)
    np.testing.assert_array_equal(f,a[np.arange(len(a))%33!=32])
    assert len(f)*33==len(a)*32


def test_complex_projection():
    a=np.cos(.23*np.arange(581*(DIM+11)).reshape(581,-1))
    a[:,-5:]=.5+.4*a[:,-5:]
    u,v,w=design(a)
    coef=np.exp(.21j*np.arange(3*(DIM+1)))
    z=a[:,DIM:DIM+3]+1j*a[:,DIM+3:DIM+6]
    pred=apply((a[:,:DIM],z,a[:,-5],a[:,-4]),"F",params(coef))
    np.testing.assert_allclose(u@coef-v,pred-(a[:,-3]+1j*a[:,-2]),atol=1.e-13)
    np.testing.assert_array_equal(w,a[:,-1])
