"""对照上一轮开发记录，检查历史更新及配对统计。"""
import json

from eme_bridge.replay import ROOT, results


def test_development_arms():
    root = ROOT/"docs/results"
    def load(experiment):
        return [json.loads(s) for s in (root/experiment/"frames.jsonl").read_text(encoding="utf8").splitlines()]
    previous = {(r["session"], r["frame"], r["arm"]): r["errors"] for r in load("eme_bridge_dev01")}
    rows = load("eme_guard_dev01")
    assert len(rows)==472*9
    report = json.loads((root/"eme_guard_dev01/summary.json").read_text(encoding="utf8"))
    assert results(rows)==report["results"]
    for r in rows:
        key = r["session"], r["frame"]
        if r["arm"] in ("online", "half"):
            assert r["errors"]==previous[(*key, r["arm"])]
        assert r["errors"]-previous[(*key, "online")]==r["arm_only"]-r["online_only"]
        if "continuity" in r:
            if r["frame"]:
                assert 0<=r["continuity"]<=1.0000001
            else:
                assert r["continuity"] is None and r["arm_only"]==r["online_only"]==0
