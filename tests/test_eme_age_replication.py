"""对不同命中率下的界以及严格小于一位的分辨门槛做边界检查。"""
import numpy as np
from scipy.stats import binom

from eme_age.replicate import upper,stability


def test_heterogeneous_bound():
    for n in [2,5,12,55]:
        for w in range(n+1):
            assert binom.sf(w-1,n,.5)<=upper(w,n)+1e-14
    assert upper(55,55)==2**-55 and upper(27,55)==1


def test_one_bit_is_excluded():
    e = np.zeros((55,4,15,3,93),dtype=np.int16)
    dates = np.repeat(["a","b","c"],[5,37,13])
    e[0,:,:,0,59] = 1
    e[1,:,:14,0,59] = 1
    e[2:5,:,:,1,59] = 1
    s = stability(e,dates,[0,5,10,15])
    assert s["own_0"]["hits"]==54
    assert s["own_0"]["supported"]
    assert s["gap_0"]["hits"]==51
    assert s["gap_0"]["holm"]<.05 and not s["gap_0"]["supported"]
