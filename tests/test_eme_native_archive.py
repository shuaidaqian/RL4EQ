"""即便本机未编译内核，也要能复核数值与虚拟队列的归档。"""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from scripts.benchmark_eme_native import inputs


def test_native_archive():
    root = Path(__file__).resolve().parents[1]
    out = root/"docs/results/eme_native_dev01"
    spec = root/"docs/protocols/eme_native_dev01.json"
    run = json.loads((out/"run.json").read_text(encoding="utf8"))
    plan = json.loads(spec.read_text(encoding="utf8"))
    assert run["inputs"] == inputs(spec) and run["protocol"] == plan
    assert set(run["env"]["threads"].values()) == {"1"}
    sizes = {"zenodo_10":23, "zenodo_20":47, "zenodo_40":96, **dict.fromkeys(plan["sessions"],102)}
    by, ref = defaultdict(list), {}
    for raw in (out.parent/"eme_compact_dev01/frames.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(raw)
        if r["arm"] == ("half" if r["rate"] == 50 else "light"):
            ref[r["session"], r["frame"]] = r["errors"]
    for raw in (out/"frames.jsonl").read_text(encoding="utf8").splitlines():
        x = json.loads(raw)
        by[x["session"], x["arm"], x["order"]].append(x)
        tol = plan["arms"][x["arm"]] or 1e-5
        assert 0 <= x["residual"] <= 1.05*tol and 0 <= x["hz_diff"] < 1e-7
        assert np.isfinite(x["ms"]) and x["ms"] > 0
        delta = x["errors"]-ref[x["session"],x["frame"]]
        assert abs(delta) <= x["flips"] <= 768 and (x["flips"]+delta)%2 == 0
        if x["arm"] in ("reference", "exact"):
            assert x["max_diff"] < 1e-7 and x["flips"] == 0
    assert set(by) == {(s, a, i) for s in sizes for i, arms in enumerate(plan["orders"]) for a in arms}
    summary = json.loads((out/"summary.json").read_text(encoding="utf8"))
    assert summary["status"] == "completed"
    for x in summary["results"]:
        rows = by.pop((x["session"],x["arm"],x["order"]))
        assert [r["frame"] for r in rows] == list(range(sizes[x["session"]]))
        assert x["bits"] == len(rows)*768
        ms = np.array([r["ms"] for r in rows])
        budget = 1024/x["rate"]
        q = 0.
        for r in rows:
            assert r["rate"] == x["rate"]
            q = max(0.,q+r["ms"]-budget)
            assert abs(q-r["queue"]) < 1e-8
        assert x["max_queue"] == max(r["queue"] for r in rows) and x["end_queue"] == q
        assert x["errors"] == sum(r["errors"] for r in rows)
        assert x["flips"] == sum(r["flips"] for r in rows)
        assert x["max_diff"] == max(r["max_diff"] for r in rows)
        assert x["over"] == sum(ms > budget)
        np.testing.assert_allclose([x["mean_ms"], x["p95_ms"]], [ms.mean(),np.percentile(ms,95)])
    assert not by
