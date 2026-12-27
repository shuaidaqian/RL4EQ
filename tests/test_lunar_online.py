"""面向使用者的接口、文件安全、标签边界和独立包内容。"""
from pathlib import Path
import json
import numpy as np
import pytest

from lunar_online import Stream
from lunar_online.__main__ import process
from scripts.package_lunar import contents


def inputs(n):
    t = np.arange(n*1024).reshape(n,1024)
    y = np.exp(2j*np.pi*t*t/827)
    p = np.sign(np.sin(.25+np.arange(n*224))).reshape(n,224)
    return y,p


def test_positions_and_strict_input_before_state_update():
    ix,dx = Stream.positions()
    assert np.array_equal(ix,np.flatnonzero(np.arange(1024)%256<56))
    assert np.array_equal(dx,np.flatnonzero(np.arange(1024)%256>=64))
    s = Stream(15.1,.5)
    y,p = inputs(2)
    z,_ = s.step(y[0],p[0])
    assert s.frames==1 and z.shape==(768,)
    for invalid in (p, np.r_[p[1],np.ones(32)],np.zeros(224),np.ones(224,dtype=complex)):
        with pytest.raises(ValueError):
            s.step(y[1],invalid)
    with pytest.raises(ValueError):
        s.step(y[1].real,p[1])
    assert s.frames==1
    after,_ = s.step(y[1],p[1])
    s.reset()
    assert s.frames==0
    np.testing.assert_array_equal(s.step(y[0],p[0])[0],z)
    np.testing.assert_array_equal(s.step(y[1],p[1])[0],after)


def test_mapped_file_interface(tmp_path):
    y,p = inputs(3)
    a,b,c = (tmp_path/name for name in ["s.npy","p.npy","decoded.npy"])
    np.save(a,y)
    np.save(b,p)
    settings = dict(span_hz=11.3,noise=.25,tracking="switching",budget="two")
    assert process(a,b,c,**settings)==3
    d = np.load(c,allow_pickle=False)
    s = Stream(**settings)
    for i in range(3):
        z,r = s.step(y[i],p[i])
        assert np.array_equal(d["bits"][i],z>0)
        assert np.array_equal(d["soft"][i],z)
        assert d["hz"][i]==r["hz"]
    with pytest.raises(FileExistsError):
        process(a,b,c,**settings)
    assert np.array_equal(d,np.load(c,allow_pickle=False))
    p[1,0]=0.
    np.save(b,p)
    failed = tmp_path/"failed.npy"
    with pytest.raises(ValueError):
        process(a,b,failed,**settings)
    assert not failed.exists()


def test_export_has_only_parameters_and_sources():
    files = contents()
    meta = json.loads(files["manifest.json"])
    assert set(meta["files"])==set(files)-{"manifest.json"}
    assert [key for key in files if key.endswith(".npz")]==["lunar_online/receiver.npz"]
    assert all(Path(key).suffix in {".py",".cpp",".md",".npz",".txt",".json"} for key in files)
    assert not any(".git" in k or ".." in k or k.startswith(("/","artifacts","docs","tests")) for k in files)
    assert not any("seed_registry" in k or k.endswith("/train.py") for k in files)
    assert b"fit_table" not in files["eme_tail/model.py"]
    assert b"prior_bank" in files["eme_tail/model.py"]
