"""导出后的模型不得依赖观测文件，多个会话应有独立的在线状态。"""
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from eme_transition.gaussian import moments
from eme_validation.receiver import training
from lunar_transition import Offline
from lunar_transition.__main__ import export

BUNDLE = Path(__file__).resolve().parents[1]/"docs/results/eme_transition_train01/receiver.npz"


def test_training_to_projection(tmp_path):
    fresh = export()
    file = tmp_path/"test.npz"
    fresh.save(file)
    with pytest.raises(FileExistsError):
        fresh.save(file)
    obj = Offline.load(BUNDLE)
    assert np.array_equal(obj.mass, Offline.load(file).mass)
    assert obj.centers == fresh.centers and obj.alpha == fresh.alpha and obj.discount == fresh.discount
    assert not obj.mass.flags.writeable
    for span in (5.63, 7.8944, 18., 23.46):
        ref = training("track", span)
        b = obj.project(span)
        assert np.array_equal(b.adjacent, moments("track", span))
        assert np.array_equal(b.model.moments, ref.moments)
        for name in ("prior", "basis", "cov", "obs", "pred"):
            assert np.array_equal(getattr(b.model.fitted, name), getattr(ref.fitted, name))


def test_no_training_reads(monkeypatch):
    obj = Offline.load(BUNDLE)

    def blocked(*args, **kwargs):
        raise AssertionError("投影阶段不能访问训练文件")

    monkeypatch.setattr(np, "load", blocked)
    monkeypatch.setattr(Path, "read_text", blocked)
    b = obj.project(8.)
    assert [b.parameters(n)[1] for n in obj.centers] == [.5, .5, .75, .75]


def test_invalid_parameters():
    obj = Offline.load(BUNDLE)
    with pytest.raises(ValueError):
        replace(obj, mass=obj.mass*.5)
    with pytest.raises(ValueError):
        replace(obj, centers=(1., 2., 3., 2.))
    with pytest.raises(ValueError):
        replace(obj, alpha=(.5, np.nan, .5, .5))
    b = obj.project(9.)
    for x in (0., -2., np.nan, np.inf, [1.], 2j):
        with pytest.raises(ValueError):
            obj.project(x)
        with pytest.raises(ValueError):
            b.parameters(x)

@pytest.mark.skipif(not os.environ.get("EME_FFTW"), reason="需要原生数值库")
def test_sessions_can_be_interleaved(monkeypatch):
    obj = Offline.load(BUNDLE)
    b = obj.project(12.4)

    def blocked(*args, **kwargs):
        raise AssertionError("均衡过程不能访问训练文件")

    monkeypatch.setattr(np, "load", blocked)
    monkeypatch.setattr(Path, "read_text", blocked)
    sessions = [b.receiver(.3), b.receiver(.3)]
    y = np.exp(.79j*np.arange(1024)**2)
    p = np.sign(np.cos(.17*np.arange(224)**2))
    first = sessions[0].step(y, p)[0]
    second = sessions[0].step(y*1j, -p)[0]
    assert sessions[1].message is None
    assert np.array_equal(sessions[1].step(y, p)[0], first)
    assert np.array_equal(sessions[1].step(y*1j, -p)[0], second)
    sessions[0].reset()
    assert sessions[1].message is not None
    assert np.array_equal(sessions[0].step(y, p)[0], first)
