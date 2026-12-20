"""检查时滞文件的一致性、断开训练文件后的在线使用及四个对照。"""
from pathlib import Path

import numpy as np
import pytest

from eme_geometry.law import width
from eme_high.receiver import create
from eme_high.run import PLAN, read
from lunar_stream import Model, fit


def test_reject_wrong_moment_table_and_invalid_method():
    a = fit(50, 8.)
    b = fit(50, 17.)
    with pytest.raises(ValueError, match="不匹配"):
        Model(a.fitted, b.moments)
    with pytest.raises(ValueError):
        a.receiver(.4, method="unknown")
    with pytest.raises(ValueError):
        a.receiver(0., method="combine")


@pytest.mark.parametrize("method", ("point", "post", "predict", "combine"))
def test_receiver_is_independent_without_training_files(tmp_path, monkeypatch, method):
    span = width("stockert_bpsk")
    expected = create(span, .28, read(PLAN)["arms"][method], native=False)
    path = tmp_path / "stream.npz"
    model = fit(50, span)
    model.save(path)
    with pytest.raises(FileExistsError):
        model.save(path)
    m = Model.load(path)

    def reject(*args, **kwargs):
        raise AssertionError("接收阶段不得重新读取文件")
    monkeypatch.setattr(np, "load", reject)
    monkeypatch.setattr(Path, "read_text", reject)
    a = m.receiver(.28, method=method)
    b = m.receiver(.28, method=method)
    t = np.arange(1024)
    y = np.exp(.002j*t*t)+.2*np.sin(.43*t)
    k = np.sign(np.cos(np.arange(224)*.639))
    first, _ = a.step(y, k)
    np.testing.assert_array_equal(first, expected.step(y, k)[0])
    np.testing.assert_array_equal(a.step(y*1j, k)[0], expected.step(y*1j, k)[0])
    assert b.previous is b.model.weight is b.refiner.edge is None
    a.reset()
    np.testing.assert_array_equal(a.step(y, k)[0], first)
    assert not m.moments.flags.writeable
