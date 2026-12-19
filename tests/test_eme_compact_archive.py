"""核对全帧初始化的开发记录与协议。"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.replay_eme_compact import inputs


def test_compact_development():
    root = Path(__file__).resolve().parents[1]
    out = root/"docs/results/eme_compact_dev01"
    spec = root/"docs/protocols/eme_compact_dev01.json"
    plan = json.loads(spec.read_text(encoding="utf8"))
    run = json.loads((out/"run.json").read_text(encoding="utf8"))
    assert run["inputs"] == inputs(spec) and run["protocol"] == plan
    summary = json.loads((out/"summary.json").read_text(encoding="utf8"))
    by = defaultdict(list)
    for raw in (out/"frames.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(raw)
        assert 0 <= row["errors"] <= 768 and 0 <= row["residual"] <= 1.05e-5
        assert len(row["iterations"]) == (3 if row["arm"] == "short" else 4)
        assert np.isfinite([row["ms"], row["q2"], row["hz"]]).all() and row["ms"] > 0
        by[row["session"], row["arm"]].append(row)
    assert summary["status"] == "completed"
    sizes = {"zenodo_10": 23, "zenodo_20": 47, "zenodo_40": 96, **dict.fromkeys(plan["sessions"], 102)}
    assert set(by) == {(s, a) for s in sizes for a in plan["arms"]}
    for s, n in sizes.items():
        assert len({by[s, a][0]["errors"] for a in ("local","online","light","half","full")}) == 1
        reference = by[s, "online"]
        for a in ("light","half","full","rank4","short"):
            for x, y in zip(reference, by[s, a], strict=True):
                assert x["hz"] == y["hz"] and x["q2"] == y["q2"]
    for rec in summary["results"]:
        s = rec["session"]
        rows = by.pop((s, rec["arm"]))
        assert [r["frame"] for r in rows] == list(range(sizes[s]))
        assert rec["bits"] == sizes[s]*768
        assert rec["errors"] == sum(r["errors"] for r in rows)
        assert all(r["rate"] == rec["rate"] for r in rows)
        np.testing.assert_allclose([rec["median_ms"], rec["p95_ms"]],
                                   np.percentile([r["ms"] for r in rows], [50,95]))
    assert not by
