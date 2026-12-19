"""只读复核同波形比较和原接收机的逐帧一致性。"""
import json
from eme_frequency.replay import PLAN, ROOT, metrics


def test_grid_replay():
    root = ROOT/"docs/results"
    def frames(folder):
        return [json.loads(s) for s in (root/folder/"frames.jsonl").read_text().splitlines()]
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    data = frames("eme_grid_dev01")
    ref = {(r["session"], r["frame"]): r for r in frames("eme_bridge_dev01")
           if r["rate"]==50 and r["arm"]=="half"}
    report = json.loads((root/"eme_grid_dev01/summary.json").read_text(encoding="utf8"))
    assert len(data)==3060 and report["results"]==metrics(plan, data)
    coarse = {(r["session"], r["frame"], r["offset"]):r for r in data if r["arm"]=="coarse"}
    assert len(coarse)==1530
    for r in data:
        key = r["session"], r["frame"]
        match = coarse[*key, r["offset"]]
        assert r["errors"]-match["errors"]==r["arm_only"]-r["coarse_only"]
        assert r["bits"]==768 and r["residual"]<=1.05e-5
        if not r["offset"]:
            assert match["errors"]==ref[key]["errors"]
            assert abs(match["hz"]-ref[key]["hz"])<1e-8
