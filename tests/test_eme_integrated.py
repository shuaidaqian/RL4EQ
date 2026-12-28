"""验证实录与合成两种入口都只替换接收先验，传给工作进程的内容相同。"""
import numpy as np
import pytest

from eme_integrated.run import PR,PriorPool,age,raw,receive
from tests.test_eme_age import inputs


class Recorder:
    def submit(self,*args):
        return args


def test_frozen_projection_and_label_boundary():
    pool = PriorPool(Recorder())
    y,p = inputs(1)
    for fn,source in [(age.receive,age.BUNDLE),(raw.worker,50)]:
        cmd = pool.submit(fn,source,7.9,.37,"joint",y[None],p[None])
        assert cmd[:5]==(receive,PR,7.9,.37,"joint") and len(cmd)==7
        assert np.array_equal(cmd[5],y[None]) and np.array_equal(cmd[6],p[None])
    with pytest.raises(ValueError):
        pool.submit(raw.worker,40,7.9,.37,"joint",y[None],p[None])
    with pytest.raises(ValueError):
        pool.submit(age.receive,PR,7.9,.37,"joint",y[None],p[None])


def test_same_start_and_two_frame_prefix():
    waves,pilots = (np.stack(v) for v in zip(*(inputs(i) for i in range(6)),strict=True))
    bits = [receive(PR,7.9,.37,arm,waves,pilots)[0] for arm in ("joint","anchor","fresh")]
    assert np.array_equal(bits[0][:2],bits[1][:2])
    assert np.array_equal(bits[0][0],bits[2][0])
    assert not np.array_equal(bits[0],bits[1])
    with pytest.raises(ValueError):
        receive(PR,7.9,.37,"joint",waves,np.zeros((6,256)))
