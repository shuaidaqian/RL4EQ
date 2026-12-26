"""只读逐帧档案，独立核对同一实录的分母、判决与汇总。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_cpu_dev01"
REF = OUT.parent/"eme_transition_real01"


def load(f):
    return json.loads(f.read_text(encoding="utf8"))


def test_development_recordings_match_reference():
    plan = load(ROOT/"docs/protocols/eme_cpu01.json")
    assert plan == load(OUT/"run.json")["plan"]
    matches = load(REF/"summary.json")
    total = {arm: 0 for arm in plan["cases"]}
    frames = 0
    assert len(matches) == 6
    for name, prev in matches.items():
        record = load(OUT/f"{name}.json")
        assert all(prev[k] == v for k, v in record["inputs"].items())
        n = record["frames"]
        assert n == prev["frames"]
        frames += n
        data = record["results"]
        assert data.keys() == total.keys()
        path = REF/(name+".npz")
        assert sha256(path.read_bytes()).hexdigest() == prev["sha256"]
        with np.load(path, allow_pickle=False) as f:
            assert np.array_equal(f["data"]["errors"][0], data["reference"]["errors"])
        for arm, item in data.items():
            assert len(item["errors"]) == n
            assert item["total"] == sum(item["errors"])
            assert all(0 <= e <= 768 for e in item["errors"])
            total[arm] += item["total"]
            change = sum(abs(a-b) for a, b in zip(item["errors"], data["reference"]["errors"], strict=True))
            assert change <= item["disagreements"] <= n*768
            assert (item["disagreements"]-change) % 2 == 0
            if arm in ("native", "reference"):
                assert item["disagreements"] == 0
                assert item["decisions"] == data["reference"]["decisions"]
                assert item["residual"] <= 1.05e-5
            else:
                assert item["residual"] <= 1.05e-2
    assert frames == 1969 and total["reference"] == 84997
    assert load(OUT/"summary.json") == {"frames": frames, "errors": total}
