"""独立检查计时设计和跨轮积压的计算边界。"""
from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from scripts import time_lunar_online as timing


def test_orders():
    p = timing.read(timing.PLAN)
    arms = set(p["settings"])
    assert len(arms)==4
    for group in [*p["order"],*zip(*p["order"],strict=True)]:
        assert set(group)==arms
    pairs = Counter((a,b) for group in p["order"] for a,b in zip(group,group[1:]))
    assert pairs==Counter(permutations(arms,2))


def test_deadline_and_tail():
    p = timing.read(timing.PLAN)
    t = np.array([60.,8.,62.,1.])
    r = timing.metrics(t,p)
    delays = t.cumsum()-20.48*np.arange(4)
    assert r["over"]==2 and r["missed"]==4
    assert r["missed_two"]==int((delays>40.96).sum())
    assert r["missed_three"]==int((delays>61.44).sum())
    assert r["peak_delay"]==pytest.approx(delays.max())


def test_fresh_queue_at_each_run(tmp_path,monkeypatch):
    p = dict(timing.read(timing.PLAN),settings={"tiny":["joint","two"]})
    entries = [("r1_tiny","tiny",2,"abc"),("r2_tiny","tiny",2,"def"),("long","tiny",2,"ghi")]
    monkeypatch.setattr(timing,"jobs",lambda plan:entries)
    for stem,mode,frames,ref in entries:
        np.savez(tmp_path/(stem+".npz"),ms=[1.,70.],decisions=ref)
    stats = timing.summarize_archive(p,tmp_path)
    assert stats["pooled"]["tiny"]["missed"]==2
    assert stats["pooled"]["tiny"]["peak_delay"]==70.
    assert stats["pooled"]["long"]["missed"]==1
    np.savez(tmp_path/"r1_tiny.npz",ms=[1.,70.],decisions="不同")
    with pytest.raises(ValueError,match="判决"):
        timing.summarize_archive(p,tmp_path)
