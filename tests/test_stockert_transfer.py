"""冻结前用人工短输入检查保留组回放管线，不打开预留记录。"""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

import eme_stockert.transfer as transfer
from eme_soft.online import Setting
from eme_stockert.acquire import HEADER, FRAME, SPS
from dataclasses import asdict


def test_temporal_segments():
    rows = [dict(frame=i,arm="online",bits=768,errors=int(i==244),
                 arm_only=0,online_only=0,residual=0.) for i in range(250)]
    r, = transfer.performance(rows)
    assert r["frames"]==250
    assert [w["frames"] for w in r["windows"]]==[245,5]
    assert r["worst_start"]==195
    assert r["ber"]==1/(768*250)


def test_whole_pipeline_on_substitute(monkeypatch,tmp_path):
    class Dummy:
        frames = 2
        hz = 0.
        weights = {"both":np.array([1.,0.])}
        noise = {"both":.1}
        scale = {"both":1.}
        stats = {}
        def __init__(self,session):
            self.x = np.sign(np.cos(np.arange(HEADER+2*FRAME)**2))
            self.tx = np.stack([np.zeros(len(self.x)),self.x*32767],axis=1).repeat(SPS,axis=0)
        def block(self,a,n):
            return np.stack([self.x[a:a+n]*(.5+.5j),np.zeros(n)],axis=1)
    monkeypatch.setattr(transfer,"Front",Dummy)
    plan = json.loads(transfer.PLAN.read_text(encoding="utf8"))
    assert plan["default"]==asdict(Setting())
    with ThreadPoolExecutor(1) as pool:
        report = transfer.one(dict(id="fixture"),plan,2,tmp_path,pool)
    assert report["row_count"]==2*len(plan["arms"])
    assert all(r["errors"]==0 for r in report["results"])
