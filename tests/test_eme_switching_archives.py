"""独立按第一个完全受扰帧重建方向和窗口。"""
import numpy as np

from tests.test_eme_linear_eval_archive import records,equal,verify


def test_switching():
    p,s,e = records("eme_switching01")
    assert e.shape==(21,4,6,3,3,160)
    pieces = []
    for j,offset in enumerate(p["offsets"]):
        first = (p["event_frame"]*1024+offset+1023)//1024
        pieces.append(e[:,:,j,:,:,first:first+64])
    windows = np.stack(pieces,axis=1)
    short = windows[...,:15].sum(-1)
    equal(short.mean((0,1))/(15*768),s["first15"])
    equal(e[:,:,:,0].mean((0,2,4))/768,s["natural"])
    for day,d in s["by_day"].items():
        mask = [k.startswith(day) for k in s["rows"]]
        equal(e[mask,:,:,0].mean((0,2,4))/768,d["natural"])
        equal(short[mask].mean((0,1))/(15*768),d["first15"])
    for a,b in [(1,1),(2,4),(5,8),(9,15),(16,32),(33,64)]:
        equal(windows[...,a-1:b].mean((0,1,5))/768,s["windows"][f"{a}-{b}"])
    amp = np.array([r["amplitudes"] for r in s["rows"].values()])
    assert np.array_equal(amp,np.array([3,7,11])[(np.arange(21)[:,None]+np.arange(6))%3])
    diffs = {}
    for value in (3,7,11):
        x = short[amp==value]
        equal(x.mean(0)/(15*768),s["by_amplitude"][str(value)])
        y = x.reshape(21,2,4,3,3)[:,:,:,1:,:]
        diffs[f"step_{value}"] = (y[...,0]-y[...,1]).mean((1,2,3))/(15*768)
    shifted = short[:,:,:,1:]
    extra = shifted-short[:,:,:,0:1]
    diffs["old"] = (shifted[...,2]-shifted[...,1]).mean((1,2,3))/(15*768)
    diffs["extra"] = (extra[...,0]-extra[...,1]).mean((1,2,3))/(15*768)
    verify(s,diffs)
