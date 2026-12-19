"""核对开发全因子归档、计时口径、首帧因果性及重叠项逐帧复现。"""
from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts.sweep_eme_rank import inputs


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/results/eme_rank_dev01"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_rank_archive():
    run = read(OUT / "run.json")
    protocol = ROOT / "docs/protocols/eme_rank_dev01.json"
    p = read(protocol)
    assert run["protocol"] == p and run["inputs"] == inputs(protocol)
    expected = set(product(p["ranks"], p["steps"], p["strengths"]))
    summary = read(OUT / "summary.json")
    assert summary["status"] == "completed"
    actual = []
    for name, size in {"zenodo_10": 23, "zenodo_20": 47, "zenodo_40": 96,
                       "11_32_25": 102, "11_32_40": 102, "11_32_56": 102}.items():
        records = read(OUT / f"{name}.json")
        assert len(records) == len(expected)
        assert {(r["rank"], r["steps"], r["strength"]) for r in records} == expected
        first = {}
        for r in records:
            errors, ms = r.pop("per_frame"), r.pop("ms")
            assert r["session"] == name
            assert r["rate"] == (int(name.split("_")[1]) if name.startswith("zenodo") else 50)
            assert len(errors) == len(ms) == size
            assert all(0 <= e <= 768 for e in errors)
            assert sum(errors) == r["errors"] and r["bits"] == size * 768
            assert 0 <= r["max_residual"] <= 1.05e-5
            assert min(ms) > 0 and np.isfinite(ms).all()
            assert np.isclose(np.median(ms), r["median_ms"])
            assert np.isclose(np.percentile(ms, 95), r["p95_ms"])
            key = (r["rank"], r["steps"])
            assert first.setdefault(key, errors[0]) == errors[0]
            actual.append(r)
            if key != (4, 3) or r["strength"] != .5 or r["rate"] not in (10, 50):
                continue
            source, arm = ("bridge", "half") if r["rate"] == 10 else ("grid", "dense")
            path = OUT.parent / f"eme_{source}_dev01/frames.jsonl"
            rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
            prior = {v["frame"]: v["errors"] for v in rows if v["session"] == name
                     and v["arm"] == arm and v.get("offset", 0) == 0}
            assert dict(enumerate(errors)) == prior
    assert sorted(actual, key=str) == sorted(summary["results"], key=str)
