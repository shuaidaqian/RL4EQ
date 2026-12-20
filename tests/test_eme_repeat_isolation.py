"""复测的掩码、知情时序与方案输入检查，不访问后段波形。"""
import numpy as np

from eme_moments.experiment import DTYPE
from eme_repeat import evaluation as ev


def test_no_truth_until_all_decisions(monkeypatch):
    plan = ev.read(ev.PLAN)
    row = ev.records(plan)[0]
    n = row["frames"]
    y = np.zeros((n,1024),complex)
    draft = object()
    completed = []

    def labels(tx, size, pos):
        assert tx is draft
        if pos.shape == (n,224):
            assert not completed and np.all(pos%256<56)
        else:
            assert pos.shape==(n,768) and np.all(pos%256>=64)
            assert len(completed)==len(plan["arms"])
        return np.ones(pos.shape)

    class FakeFuture:
        def result(self):
            completed.append(True)
            return np.ones((n,768),bool),np.zeros(n,dtype=DTYPE)

    class FakePool:
        @staticmethod
        def submit(func,rate,noise,width,rank,options,samples,pilot):
            assert func is ev.decide and samples is y and pilot.shape==(n,224)
            assert 0 < width < 100 and rank==6
            return FakeFuture()

    monkeypatch.setattr(ev,"labels",labels)
    data = ev.submit_and_score(plan,row,y,draft,1,FakePool())
    assert data.shape == (len(plan["arms"]),n) and not data["errors"].any()


def test_preflight_and_lock():
    plan = ev.read(ev.PLAN)
    assert ev.manifest(plan)==ev.read(ev.LOCK)
    assert [r["frames"] for r in ev.records(plan) if not r["complete"]]==[8,8,17]
