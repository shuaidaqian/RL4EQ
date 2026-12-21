"""固定帧龄配对、留组和误码方向的确定性测试。"""
import numpy as np
import pytest

from eme_restart.analysis import score
from eme_restart.run import PLAN, read, slices


def test_phase_window_boundaries():
    plan = read(PLAN)
    for phase in plan["phases"]:
        a = slices(plan, phase)
        assert a.shape == (18, 50) and a.min() >= 50 and a.max() < 1000
        np.testing.assert_array_equal(a.ravel(), np.arange(50+phase, 950+phase))
    with pytest.raises(ValueError):
        slices(plan, 99)


def test_mutually_exclusive_errors():
    truth = np.ones((1, 1, 8), bool)
    a = np.array([[[0b11100101]]], np.uint8)
    b = np.array([[[0b11110001]]], np.uint8)
    np.testing.assert_array_equal(score(a, b, truth), [[[3, 3, 1, 1]]])
    np.testing.assert_array_equal(score(a, np.packbits(truth, axis=-1), truth), [[[3, 0, 3, 0]]])
