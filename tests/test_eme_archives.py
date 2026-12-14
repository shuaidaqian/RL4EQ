"""仅核验归档结果的完整性和配对关系，不重抽任何模拟种子。"""
import json

import pytest

from measured_eme.observations import ROOT

RESULTS = ROOT/"docs/results"


@pytest.mark.parametrize("name,count", [
    ("blocks",1104),("rates",2656),("onset",2421),
    ("switch",9216),("calibrate",1162)
])
def test_archive(name, count):
    d = RESULTS/f"eme_{name}_dev01"
    run = json.loads((d/"summary.json").read_text(encoding="utf8"))
    assert run["status"] == "completed" and run["purpose"] == "development"
    assert run["row_count"] == count
    items = {}
    keys = ("session","q","clusters","mode","history")
    for line in (d/"frames.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        assert 0 <= row["matched_errors"] <= row["errors"] <= row["bits"] == 768
        assert row["matched_bits"] == (416 if name == "blocks" else 768)
        key = tuple(row[k] for k in keys)
        group = items.setdefault(key,{})
        assert row["frame"] not in group
        group[row["frame"]] = row
    assert sum(map(len,items.values())) == count
    assert len(items) == len(run["results"])
    for method in run["results"]:
        key = tuple(method[k] for k in keys)
        group = items[key]
        assert set(group) == set(range(len(group)))
        assert sum(r["errors"] for r in group.values()) == method["errors"]
        assert method["ber"] == pytest.approx(method["errors"]/len(group)/768)
        assert sum(r["matched_errors"] for r in group.values()) == method["matched_errors"]
        if method["history"] and key[:-1]+(False,) in items:
            assert group[0]["errors"] == items[key[:-1]+(False,)][0]["errors"]
        if name == "calibrate":
            for row in group.values():
                assert all(0 <= p <= 1.00000001 for p in row["q_mass"])
                assert sum(row["q_mass"]) == pytest.approx(1.)


def test_switch_arms_are_paired_and_registered():
    report = json.loads((RESULTS/"eme_switch_dev01/summary.json").read_text(encoding="utf8"))
    registry = json.loads((ROOT/"docs/protocols/continual_v2_seed_registry.json").read_text(encoding="utf8"))
    record, = [e for e in registry["experiments"] if e["experiment"] == "eme_switch_dev01"]
    assert record["status"] == "completed"
    assert record["seeds"] == report["protocol"]["seeds"]
    assert record["details"]["hashes"].items() <= report["hashes"].items()
    for result in report["paired"]:
        assert result["ber"] == pytest.approx(sum(result["per_seed"])/len(record["seeds"]))
        assert result["ber"] == pytest.approx(sum(
            (b-a)*result["windows"][key]["ber"] for key,(a,b) in report["protocol"]["windows"].items()
        ) / report["protocol"]["frames"])
