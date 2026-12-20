"""检验无训练目录的离线模型装载、独立会话和可选原生路径。"""
from ctypes.util import find_library
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest

from eme_geometry.law import width
from eme_geometry.receiver import build
from lunar_eq import Fitted, Receiver, fit
from lunar_eq.build import LIBRARY,SIX


def signals():
    t = np.arange(1024)
    return np.exp(.043j*t*t)+.42*np.sin(t*.24),np.sign(np.cos(t[:224]**2*.37))


@pytest.mark.parametrize("rate",[10,20,40,50])
def test_frozen_model(rate, tmp_path, monkeypatch):
    span = width("stockert_bpsk" if rate==50 else "zenodo")
    fitted = fit(rate,span)
    path = tmp_path/"rx.npz"
    fitted.save(path)
    with pytest.raises(FileExistsError):
        fitted.save(path)
    loaded = Fitted.load(path)
    assert loaded.rank == {10:6,20:4,40:4,50:2}[rate]
    with pytest.raises(ValueError):
        replace(loaded,cov=-loaded.cov)
    ref = build(rate,.42,target_hz=span,native=False)

    def reject(*args,**kwargs):
        raise AssertionError("在线路径不可再次读取磁盘文件")
    monkeypatch.setattr(Path,"read_text",reject)
    monkeypatch.setattr(np,"load",reject)
    a = Receiver(loaded,.42)
    b = Receiver(loaded,.42)
    y,p = signals()
    with pytest.raises(ValueError):
        a.step(y,np.ones(1024))
    first,d = a.step(y,p)
    np.testing.assert_allclose(first,ref.step(y,p)[0],atol=1e-7)
    assert first.shape==(768,) and not d["propagated"]
    u,d = a.step(y*1j,p)
    np.testing.assert_allclose(u,ref.step(y*1j,p)[0],atol=1e-7)
    assert d["propagated"] and d["history"] and d["strength"]==.5
    assert b.previous is b.model.weight is b.refiner.edge is None
    a.reset()
    np.testing.assert_allclose(a.step(y,p)[0],first)
    np.testing.assert_allclose(b.step(y,p)[0],first)


@pytest.mark.skipif(not LIBRARY.is_file() or not SIX.is_file() or
                    not (os.getenv("EME_FFTW") or find_library("fftw3")),
                    reason="需要本地加速库与 FFTW3 接口")
@pytest.mark.parametrize("rate",[10,20,40,50])
def test_accelerated(rate):
    f = fit(rate,width("stockert_bpsk" if rate==50 else "zenodo"))
    a = Receiver(f,.56)
    b = Receiver(f,.56,native=True)
    y,p = signals()
    for i in range(3):
        args = (np.roll(y,i*7),np.roll(p,i*11))
        u,d = a.step(*args)
        v,z = b.step(*args)
        np.testing.assert_allclose(v,u,atol=1e-6)
        np.testing.assert_allclose(b.refiner.edge.mean,a.refiner.edge.mean,atol=1e-6)
        assert abs(d["hz"]-z["hz"]) < 1e-8 and z["residual"]<=1.05e-5
