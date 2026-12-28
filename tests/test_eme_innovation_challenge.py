"""不使用随机载荷，验证变化边界、因果输入和整数效应方向。"""
import numpy as np
import pytest

from eme_innovation.run import PLAN,read
from eme_innovation.analysis import check
from eme_innovation.challenge import variants
from eme_innovation.receiver import DTYPE


@pytest.mark.parametrize("i",range(4))
def test_event_timing_and_shared_prefix(i):
    p = read(PLAN)
    x = np.ones((64,1024),complex)
    y = x*1j
    out = variants(p,i,x,y).reshape(5,-1)
    k = 32*1024+p["offsets"][i]
    assert np.all(out[:,:k]==1)
    natural,slope,jump,gain,path = out
    assert np.all(natural==1) and slope[k]==1
    assert np.isclose(np.angle(slope[k+1])*50000/(2*np.pi),p["signs"][i]*7)
    assert np.allclose(jump[k:],p["signs"][i]*1j)
    assert np.all(gain[k:k+8192]==.5) and np.all(gain[k+8192:]==1)
    assert path[k]==1. and np.all(path[k+1023:]==1j)
    assert np.allclose(abs(path),1.) and np.all(np.diff(path[k:].imag)>=0)


def test_synthetic_archive_guards():
    shape = (4,4,5,6,64)
    di = np.zeros(shape,DTYPE)
    di["strength"] = .5
    di["tested"][...,[1,2,4,5],1:] = True
    wrong = np.zeros((*shape,96),dtype=np.uint8)
    pack = dict(diag=di,wrong=wrong,noise=np.ones(4))
    wrong[1,3,1,2,32,0] = 255
    assert check(pack).sum()==8
    wrong[1,3,1,2,31,0] = 1
    with pytest.raises(ValueError):
        check(pack)
    wrong[1,3,1,2,31,0] = 0
    di["renewed"][2,2,1,4,35] = True
    with pytest.raises(ValueError):
        check(pack)
