"""验证估噪输入、帧前缀、臂间指标顺序以及方向判定。"""
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pytest

from eme_validation.analysis import holm, inference, labels
from eme_validation.run import PLAN, LAYOUT, evaluate, read
from eme_validation.receiver import submit


def test_multiple_directions_and_days():
    np.testing.assert_allclose(holm([.4, .02, .01, .2]), [.4, .06, .04, .4])
    a = {str(i): np.ones(12) for i in range(9)}
    a["0"][-4:] = -.1
    a["1"][:] = 0.
    a["2"][0] = 0.
    row = inference(a)
    assert row["3"]["supported"] and row["2"]["supported"]
    assert not row["0"]["supported"] and row["1"]["bound"] == 1.
    assert row["2"]["ties"] == 1 and row["3"]["bound"] == 1/4096
    with pytest.raises(ValueError):
        inference({"single": np.ones(12)})


@pytest.mark.skipif(not os.getenv("EME_FFTW"), reason="需要原生内核")
def test_common_prefix_and_scoring():
    plan = dict(read(PLAN), event_frame=2, after=2)
    n = 6
    rule = dict(centers=[.05, .12, .35, 1.], alpha=[0., 0., .5, 1.], rounds=2, damping=.5)
    t = np.arange(1024*n)
    x = np.where((t*17 % 31) < 14, -1., 1.).reshape(n, -1)
    rx = (np.exp(.047j*t)+.03*np.sin(.13*t)).reshape(n, -1)
    alt = rx*np.exp(.001j*np.maximum(0, t-2560)).reshape(n, -1)
    p = x[:, LAYOUT.pilots].copy()
    with ThreadPoolExecutor(1) as pool:
        a, b, d = evaluate(pool, plan, rule, 8., .4, (rx, alt), p, x)
    assert a.shape == (len(labels(plan)), 6) and b.shape == (2, 5)
    np.testing.assert_array_equal(a[0]["errors"][:2], b[0]["errors"][:2])
    assert d.shape == (len(plan["devices"]), n, 3)
    assert d[0, 0, 0] == .5
    with pytest.raises(ValueError):
        submit(plan["devices"]["calibrated"], rule, 8., .4, rx, x)
