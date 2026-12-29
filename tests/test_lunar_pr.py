"""确定性输入核对独立接口、归一化、边界和文件读写。"""

import numpy as np
import pytest

from eme_innovation.receiver import receive
from lunar_pr import Stream,noise_from_prefix,scale_from_quiet
from lunar_pr.__main__ import process
from lunar_pr.stream import default_weights
from scripts.fit_eme_pr import reproduce


def sample():
    n = np.arange(4*1024).reshape(4,1024)
    y = np.exp(2j*np.pi*n**2/827)
    p = np.sign(np.cos(.25+np.arange(4*224))).reshape(4,224)
    return y,p


@pytest.mark.parametrize("mode,link,gate",[("joint","joint","keep"),("switch","switch","keep"),
                                          ("evidence","switch","test")])
def test_match_receiver(mode,link,gate):
    y,p = sample()
    bits,diag = receive(default_weights(),13.2,.5,(link,gate),y,p)
    rx = Stream(13.2,.5,mode=mode)
    for i,(a,b) in enumerate(zip(y,p,strict=True)):
        z,info = rx.step(a,b)
        np.testing.assert_array_equal(np.packbits(z>0),bits[i])
        for key in ("hz","residual","strength","reset_probability"):
            assert info[key]==diag[key][i]
        assert info.get("renewed",False)==diag["renewed"][i]
        assert rx.frames==i+1
    rx.reset()
    assert rx.frames==0
    assert np.array_equal(np.packbits(rx.step(y[0],p[0])[0]>0),bits[0])


def test_input_and_state():
    a,b = Stream.positions()
    assert len(a)==224 and len(b)==768 and len(set(a)|set(b))==992
    y,p = sample()
    rx = Stream(13.2,.5)
    for bad in (np.nan,1j,0,False,[.1],"1",np.inf):
        with pytest.raises(ValueError):
            Stream(13.2,bad)
    with pytest.raises(ValueError):
        Stream(13.2,.5,mode="unknown")
    for obs,known in ((y[0].real,p[0]),(y[0],p[0]*0),(y[0],np.ones(256)),(y[0][:-1],p[0]),
                      (y[0]*np.nan,p[0]),(y[0],p[0].astype(complex))):
        with pytest.raises(ValueError):
            rx.step(obs,known)
    assert not rx.frames
    assert scale_from_quiet(np.ones(64,complex),np.ones(50,complex)*2)==(np.sqrt(3),1/3)
    with pytest.raises(ValueError):
        scale_from_quiet(y[0]*0,y[1])
    with pytest.raises(ValueError):
        noise_from_prefix(p[0],y[0])


def test_cli_preserves_output(tmp_path):
    y,p = sample()
    a,b,c = [tmp_path/x for x in ("samples.npy","known.npy","dest.npy")]
    np.save(a,y)
    np.save(b,p)
    opts = dict(span_hz=13.2,noise=.5)
    assert process(a,b,c,**opts)==len(y)
    with pytest.raises(FileExistsError):
        process(a,b,c,**opts)
    data = np.load(c,allow_pickle=False)
    assert np.array_equal(data["bits"],data["soft"]>0) and not data["renewed"].any()
    p[2,1] = 0
    np.save(b,p)
    bad = tmp_path/"partial.npy"
    with pytest.raises(ValueError):
        process(a,b,bad,**opts)
    assert not bad.exists() and c.is_file()


def test_offline_reproduction(tmp_path):
    path = tmp_path/"model.npz"
    assert .7463 < reproduce(path)["mean_ms"] < .7465
    assert path.is_file()
    with pytest.raises(FileExistsError):
        reproduce(path)
