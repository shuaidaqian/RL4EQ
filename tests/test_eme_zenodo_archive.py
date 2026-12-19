"""新增真实 BPSK 回放的逐位差、首帧和覆盖率审计。"""
import json
from eme_zenodo.holdout import PLAN, LOCK, ROOT, summarize, text_hash


def test_complete_holdout():
    folder = ROOT/"docs/results/eme_zenodo_holdout02"
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    run = json.loads((folder/"run.json").read_text(encoding="utf8"))
    report = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    assert run["plan"]==plan and run["lock"]==text_hash(LOCK)
    rows = [json.loads(line) for line in (folder/"frames.jsonl").read_text().splitlines()]
    recomputed = summarize(plan, rows)
    for k in ("by_file", "results"):
        assert report[k]==recomputed[k]
    assert len(report["audit"])==13 and len(rows)==518*8
    ref = {(r["session"], r["frame"]): r for r in rows if r["arm"]=="dense"}
    assert len(ref)==518
    assert len({r["rx_hash"] for r in report["audit"]})==13
    for rate in (10, 40):
        # 同一速率的已知符号来自同一发送参考，不能当作不同业务载荷。
        assert len({r["pilot_hash"] for r in report["audit"] if r["rate"]==rate})==1
    for r in rows:
        base = ref[r["session"], r["frame"]]
        assert r["session"] not in plan["failed"] and r["residual"]<=1.05e-5
        assert 0<=r["errors"]<=r["bits"]==768
        assert r["errors"]-base["errors"]==r["arm_only"]-r["dense_only"]
        if (r["arm"]=="coarse" and r["rate"]==10) or (
                r["frame"]==0 and r["arm"] in ("online", "local")):
            assert r["arm_only"]==r["dense_only"]==0
        if r["arm"]=="online":
            assert abs(r["hz"]-base["hz"])<1e-9
