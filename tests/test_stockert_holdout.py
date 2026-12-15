"""只读检查冻结后的记录级留出回放。"""
import json
from pathlib import Path
import numpy as np

from eme_stockert.archive import ROOT
from eme_stockert.transfer import PLAN, performance


def test_heldout_records():
    d = ROOT/"docs/results/eme_stockert_transfer01"
    result = json.loads((d/"summary.json").read_text(encoding="utf8"))
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    assert json.loads((d/"run.json").read_text(encoding="utf8"))["protocol"] == plan
    assert [s["session"] for s in result["sessions"]]==plan["sessions"]
    assert result["status"]=="completed"
    for group,n in zip(result["sessions"],plan["expected_frames"],strict=True):
        session = group["session"]
        capture = json.loads((d/session/"capture.json").read_text(encoding="utf8"))["frontend"]
        assert capture["frames"]==n
        assert max(p["last_read"] for p in capture["peaks"])<=capture["start"]+5*5120
        part = [json.loads(s) for s in (d/session/"frames.jsonl").read_text().splitlines()]
        assert group["row_count"]==len(part)==n*len(plan["arms"])
        assert group["results"]==performance(part)
        assert [r["arm"] for r in group["results"]]==list(plan["arms"])
        overall = {r["frame"]:r for r in part if r["arm"]=="online"}
        assert len(overall)==n
        for r in part:
            assert r["session"]==session and r["bits"]==768
            assert 0<=r["first"]<=192 and r["first"]<=r["errors"]<=768
            assert r["errors"]-overall[r["frame"]]["errors"]==r["arm_only"]-r["online_only"]
            if r["frame"]==0 and r["arm"] in ("local","frequency","tail"):
                assert r["online_only"]==r["arm_only"]==0
            assert r["residual"]<=1.05e-5
        for r in group["results"]:
            assert sum(w["errors"] for w in r["windows"])==r["errors"]
            assert sum(w["frames"] for w in r["windows"])==n
            assert np.isfinite(r["ber"])
