"""基于归档检查真实开发集的配对、首帧和参考分支一致性。"""
import json

from eme_bridge.replay import ROOT, results


def test_archive_consistency():
    directory = ROOT/"docs/results/eme_bridge_dev01"
    read = lambda p: [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]
    rows = read(directory/"frames.jsonl")
    report = json.loads((directory/"summary.json").read_text(encoding="utf8"))
    prior = read(directory.parent/"eme_memory_dev01"/"frames.jsonl")
    per_frame = {(r["session"], r["frame"]): r["errors"] for r in prior if r["arm"]=="online"}
    assert len(per_frame)==472 and len(rows)==472*8==report["row_count"]
    assert results(rows)==report["results"]
    for r in rows:
        ref = per_frame[r["session"], r["frame"]]
        assert r["errors"]-ref==r["arm_only"]-r["online_only"]
        if r["arm"]=="online" or (not r["frame"] and r["arm"] in ("bridge","half","local_phase","no_tail")):
            assert r["arm_only"]==r["online_only"]==0
        if r["arm"]!="online":
            assert r["propagated"] == bool(r["frame"])
        assert 0<=r["first"]<=min(192, r["errors"]) and r["residual"]<=1.05e-5
