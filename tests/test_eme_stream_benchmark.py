"""队列按上一帧结束时刻递推，复位前后判决可核对。"""
import numpy as np
import pytest

from eme_stream.benchmark import queue, summarize


def test_deadline_and_busy_queue():
    p = 20.48
    times = [1.5*p, p, .25*p, .5*p]
    np.testing.assert_allclose(queue(times, p), np.array([1.5, 1.5, .75, .5])*p)
    result = summarize(times, 50)
    assert result["period"] == p
    assert result["over"] == 1 and result["missed"] == 2
    for x in ([np.nan], [], [-1], [0]):
        with pytest.raises(ValueError):
            queue(x, p)
