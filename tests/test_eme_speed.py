"""压缩使用最大特征值及对应的完整协方差块。"""
import numpy as np
import pytest

from eme_geometry.law import learn
from eme_stream.cost import Fitted, MODELS, paired
from eme_stream.speed import truncate


def test_truncation_is_offline_rank_two():
    fitted = Fitted.load(MODELS / "r40.npz")
    small = truncate(fitted, 2)
    basis, cov = learn(40, fitted.span_hz).projection(2)
    # 相位自由度不影响每个时延上的重建时间协方差。
    grid = np.arange(0, 1024, 128)
    x = small.basis[grid] @ small.cov @ small.basis[grid].conj().T
    y = basis[grid] @ cov @ basis[grid].conj().T
    np.testing.assert_allclose(x, y, atol=2e-12)
    assert fitted.rank == 4 and small.rank == 2
    assert truncate(fitted, 4) is fitted
    with pytest.raises(ValueError):
        truncate(fitted, 5)


def test_bit_disagreements_are_paired():
    bits = [np.array([[0, 1, 0]]), np.array([[1, 1, 1]])]
    d = paired(bits, np.array([[1, 0, 0]]))
    assert d.tolist() == [[[2, 0, 0]], [[2, 1, 1]]]
