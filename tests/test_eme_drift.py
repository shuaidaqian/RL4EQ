"""公共频偏变化的相位边界、后验重置、恢复与真实回放复现。"""
import json

import numpy as np
from scipy.special import softmax

from measured_eme.calibrate import reset_update
from measured_eme.drift import impaired, recovery
from measured_eme.observations import ROOT
from measured_eme.receiver import N, RATE


def test_phase_continuity():
    y = np.ones(N,complex)
    frames = list(impaired([(None,y)]*4,4.,1))
    assert [v for _,_,v in frames] == [4.,4.,-4.,-4.]
    for earlier,later in zip(frames,frames[1:]):
        np.testing.assert_allclose(later[1][0]/earlier[1][-1],np.exp(2j*np.pi*earlier[2]/RATE))
    assert recovery([dict(hz=h,injected=2.) for h in (1,2,6,1,2,3)],1) == 2
    assert recovery([dict(hz=h,injected=2.) for h in (1,2,6,1,2)],1) is None


def test_reset_retains_an_alternative():
    pi = np.array([-1., 0., -1.])
    s = np.array([[2.,1.,-3.],[0.,.4,1.]])
    initial = reset_update(None,pi,s,.02)
    np.testing.assert_allclose(initial,softmax(pi+s))
    np.testing.assert_allclose(reset_update(initial,pi,s,1.),initial)
    next_score = np.zeros_like(s)
    next_score[0,0] = 1e4
    other = reset_update(initial,pi,next_score,.02)
    assert other[0,0] == 1.
    assert reset_update(other,pi,-next_score,.02)[0,0] == 0.


def test_drift_and_original_iq_agree():
    old = ROOT/"docs/results/eme_calibrate_dev01"
    new = ROOT/"docs/results/eme_drift_dev02"
    all_rows = [json.loads(s) for s in (new/"frames.jsonl").read_text().splitlines()]
    old_rows = [json.loads(s) for s in (old/"frames.jsonl").read_text().splitlines()]
    assert len(all_rows) == 7230
    assert len({(r["session"], r["frame"], r["mode"], r["history"]) for r in all_rows}) == 7230
    prev = {(r["session"],r["frame"],"discount" if r["history"] else "current"):r
            for r in old_rows if r["mode"] == "joint_cfo"}
    assert len(prev)==332
    for row in all_rows:
        if row["session"].startswith("real_") and row["history"] in ("discount","current"):
            ref = prev.pop((row["session"][5:],row["frame"],row["history"]))
            assert row["errors"] == ref["errors"]
            np.testing.assert_allclose(row["hz"],ref["hz"],atol=1e-10)
    assert not prev
    report = json.loads((new/"summary.json").read_text(encoding="utf8"))
    for arm in report["paired"]:
        np.testing.assert_allclose(arm["ber"],np.mean(arm["per_seed"]))
        assert len(arm["recovery"]) == 8
