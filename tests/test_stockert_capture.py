"""确定性捕获、双路合成与跨帧插值边界校验。"""
import json
import numpy as np
import pytest

from eme_stockert.archive import ROOT
from eme_stockert.front import align, combine_weights, power, calibration
from eme_stockert.acquire import capture, HEADER, SPS, FS


def test_front_block_and_single_pass_agree():
    t = np.arange(18000)
    raw = np.stack([np.round(200*np.sin(t)),np.round(300*np.cos(t*.32))],axis=1).astype("<i2")
    for f in [-1700.,0.,1550.]:
        whole = align(raw,33,f,0,2048)
        pieces = np.r_[align(raw,33,f,0,1024),align(raw,33,f,1024,1024)]
        np.testing.assert_allclose(whole,pieces,atol=1e-10)


def test_no_signal_and_eigen_combining():
    q = np.array([[1.,1.],[1.,-1.]],complex)
    with pytest.raises(ValueError):
        calibration(q,q*.5)
    a = np.array([[1.,-1j],[1.,-1j]],complex)*4 + q
    w,_ = combine_weights(q,a)
    assert power(a@w)/power(q@w) >= max(power(a[:,j])/power(q[:,j]) for j in range(2))


def test_known_burst_and_read_bound():
    from scipy.signal import max_len_seq
    h = (2.*max_len_seq(13)[0][:HEADER]-1)
    raw = np.zeros((4*FS,2),dtype="<i2")
    first = round(3.40*FS)
    z = np.repeat(h,SPS)*np.exp(-2j*np.pi*1750*np.arange(HEADER*SPS)/FS)
    raw[first:first+len(z)] = np.rint(3000*np.stack([z.real,z.imag],axis=1))
    # 只改已知段之后的接收样本，不得改变定位。
    hit = capture(raw,h)
    raw[first+len(z):] = 10000
    assert hit == capture(raw,h)
    assert abs(hit["peak"]-first) <= 1
    assert abs(hit["hz"]+1750) <= 1.5
    assert hit["last_read"] <= hit["start"]+HEADER*SPS


def test_stockert_dev_only():
    report = json.loads((ROOT/"docs/results/eme_stockert_capture01/summary.json").read_text(encoding="utf8"))
    split = json.loads((ROOT/"docs/protocols/eme_stockert_split01.json").read_text(encoding="utf8"))
    assert list(report["results"])==split["development"]
    for hit in report["results"].values():
        assert max(p["last_read"] for p in hit["peaks"]) <= hit["start"]+HEADER*SPS
        assert 2.35 < hit["lag_s"] < 2.75
        assert hit["eigenvalues"][1] >= hit["eigenvalues"][0]
