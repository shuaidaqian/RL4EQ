"""检验共享噪声分档的拟合边界、目标和异常处理。"""
import numpy as np
import pytest

from eme_learned.calibrate import PLAN, centers, index, learn, read


def test_noise_threshold_and_bounds():
    ref = [1., 4., 16., 64.]
    assert index(2., ref) == 0
    np.testing.assert_array_equal(index([.2, 2., 2.1, 17., 101.], ref), [0, 0, 1, 2, 3])
    with pytest.raises(ValueError):
        index(np.nan, ref)
    with pytest.raises(ValueError):
        centers(np.ones((8, 4)))


def test_policy_and_partition():
    cfg = read(PLAN)
    src = dict(fit_indexes=list(range(8)), check_indexes=[8, 9, 10])
    n = np.tile([1., .32, .12, .06], (11, 1))
    e = np.full((11, 4, 2, 3, 3), 36)
    d = np.ones((11, 4, 2, 3, 6))
    for j, v in enumerate((2, 1, 1, 0)):
        e[:, j, :, v, 1] = 1
    rule, rows = learn(cfg, src, e, n, d)
    assert rule["alpha"] == [0., .5, .5, 1.] and rule["rounds"] == 1
    assert rule["candidates"] == 45 and rule["training_errors"] == 64
    assert np.sum(rows["check"]["selected_errors"]) == 24
    e[8:] = 0
    n[8:] *= 10
    assert learn(cfg, src, e, n, d)[0] == rule
    e[:] = 12
    tie = learn(cfg, src, e, n, d)[0]
    assert tie["alpha"] == [0.]*4 and tie["rounds"] == 0
