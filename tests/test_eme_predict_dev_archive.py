"""用独立随机场归档重算两端速率的条件导频开发比较。"""
from hashlib import sha256

import numpy as np

from eme_predict.experiment import LOCK, PLAN, ROOT, analyze, load_rate, manifest, read, span


def test_development_archive():
    plan = read(PLAN)
    base = ROOT / "docs/results" / plan["experiment"]
    run = read(base / "run.json")
    assert run["plan"] == plan
    assert run["inputs"] == manifest() == read(LOCK)
    results = read(base / "summary.json")
    registry = read(ROOT / "docs/protocols/continual_v2_seed_registry.json")
    rec, = [x for x in registry["experiments"] if x["experiment"] == plan["experiment"]]
    assert rec["status"] == "completed" and rec["purpose"] == "development"
    assert rec["seeds"] == plan["seeds"] and rec["details"]["commit"] == run["commit"]
    assert rec["details"]["lock"] == sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for rate in plan["rates"]:
        assert analyze(plan, base, rate) == results[str(rate)]
        data, _, sessions = load_rate(plan, base, rate)
        assert len(sessions) == 48
        assert all(s["span"] == span(s["scene"][1]) for s in sessions)
        np.testing.assert_array_equal(data["hz"][:, :, 0], data["hz"][:, :, 1])
        names = list(plan["arms"])
        gain = data["errors"][:, :, names.index("post")]-data["errors"][:, :, names.index("combine")]
        assert (gain.sum((1, 2)) > 0).sum() == (46 if rate == 50 else 25)
