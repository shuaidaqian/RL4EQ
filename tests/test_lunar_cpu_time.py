"""不重测本机时钟。用每次耗时独立重建先进先出队列。"""
from pathlib import Path
import json
import numpy as np

RESULTS = Path(__file__).resolve().parents[1]/"docs/results"
TIMES = RESULTS/"eme_cpu_time01"
DEV = RESULTS/"eme_cpu_dev01"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_time_runs_match_scored_decisions_and_queue():
    run = load(TIMES/"run.json")
    prior = load(DEV/"run.json")
    for k in ["environment","inputs","plan"]:
        assert run[k]==prior[k]
    plan = run["plan"]
    scored = load(DEV/(plan["long"]+".json"))
    table = load(TIMES/"summary.json")
    assert set(table)==set(plan["cases"])
    for name,rows in table.items():
        assert len(rows)==plan["repeat"]==3
        for i,row in enumerate(rows):
            data = load(TIMES/f"{name}_{i}.json")
            assert data["decisions"]==scored["results"][name]["decisions"]
            t = np.array(data["times"])
            assert t.size==row["frames"]==scored["frames"]==1459
            assert np.all(np.isfinite(t) & (t>0))
            arrival = np.arange(t.size)*1024/plan["rate"]
            finish = 0.
            delay = []
            for start,dt in zip(arrival,t,strict=True):
                finish = max(finish,start)+dt
                delay.append(finish-start)
            assert np.isclose(row["period"],20.48)
            assert row["over"]==int((t>20.48).sum())
            assert row["missed"]==sum(x>20.48 for x in delay)
            for k,x in dict(mean=t.mean(),p50=np.median(t),p95=np.percentile(t,95),p99=np.percentile(t,99),
                            maximum=t.max(),peak_delay=max(delay),final_delay=delay[-1],
                            queue_p99=np.percentile(delay,99)).items():
                assert np.isclose(row[k],x,atol=1e-8,rtol=1e-10)
