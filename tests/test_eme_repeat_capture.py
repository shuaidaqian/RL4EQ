"""检查二次发射候选的来源、非重叠、捕获时序和完整性。"""
import json
from pathlib import Path

from eme_repeat.capture import PLAN, N, BASE, FS, items, candidates


def test_later_slots():
    out = Path(__file__).resolve().parents[1]/"docs/results/eme_repeat_capture01"
    preflight = json.loads((out/"preflight.json").read_text(encoding="utf8"))
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    assert plan == preflight["plan"]
    schedule = candidates(plan)
    files = {row["session"]:row for row in items()}
    rows = preflight["rows"]
    assert [(r["session"],r["offset"]) for r in rows] == [
        (name,s) for name,times in schedule.items() for s in times]
    assert len(rows)==14 and len(schedule)==10
    for row in rows:
        item = files[row["session"]]
        assert row["status"]=="captured" and row["rate"]==item["rate"]
        assert row["direct_peak"]>=plan["direct_min"] and row["peak"]>=plan["echo_min"]
        assert plan["lag_s"][0]<=row["lag_s"]<=plan["lag_s"][1]
        assert row["last_search"]<=row["budget"]<=row["header_stop"]
        assert row["origin"]+row["k"]*N == row["header_stop"]
        assert row["origin"] == row["echo"]-row["shift"]*row["k"]
        assert row["k"]*row["rate"]*1000==BASE and row["noise"]>0 and row["rms"]>0
        stop = (row["offset"]*FS + (row["origin"]+(1+row["frames"])*N*row["k"])*10)
        assert row["offset"]>=6 and stop <= min((row["offset"]+6)*FS,item["bytes"]//8)
        assert row["complete"] == (row["frames"]==2500*row["rate"]//N-1)
        if not row["complete"]:
            assert stop+N*row["k"]*10>item["bytes"]//8
    assert sum(q["frames"] for q in rows) == 505
