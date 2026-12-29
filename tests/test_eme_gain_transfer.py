"""额外变化的坐标、幅度、持续长度与共享噪声。只用解析向量检验代数。"""
import numpy as np
import pytest

from eme_gain.transfer import extend,PLAN,read
from eme_innovation.challenge import variants


def test_extension():
    p = read(PLAN)
    t = np.arange(128*1024).reshape(2,64,1024)
    clean = np.exp(3j*t/855)
    other = np.exp(-.8j*t)
    add = .4*np.exp(1.13j*t)
    raw = np.stack([variants(p,i,y,z) for i,(y,z) in enumerate(zip(clean,other,strict=True))])
    orig = raw+add[:,None]
    a = extend(p,orig,clean,add)
    assert a.shape==(2,7,64,1024)
    np.testing.assert_array_equal(a[:,:5],orig)
    for i in range(2):
        onset = 32*1024+512*i
        for j,amp,duration in ((3,.5,8),(5,.7,4),(6,.35,12)):
            mask = np.arange(64*1024)-onset
            active = ((mask>=0)&(mask<1024*duration)).reshape(64,1024)
            assert active.sum()==1024*duration
            np.testing.assert_array_equal(a[i,j][active],(clean[i]*amp+add[i])[active])
            np.testing.assert_array_equal(a[i,j][~active],a[i,0][~active])
    with pytest.raises(ValueError):
        extend(p,orig,clean,add*2)
