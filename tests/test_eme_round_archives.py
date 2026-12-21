"""从逐帧档案重建高速随机场、虚拟载荷的全部已登记统计。"""
from hashlib import sha256

import numpy as np

from eme_direct import run as direct
from eme_high import run as high
from eme_moments.experiment import ROOT, load_rate, read


def inputs(module):
    p = read(module.PLAN)
    folder = ROOT / "docs/results" / p["experiment"]
    run = read(folder / "run.json")
    assert run["inputs"] == module.manifest() == read(module.LOCK)
    assert run["plan"] == p
    registry = read(ROOT / "docs/protocols/continual_v2_seed_registry.json")
    item, = [x for x in registry["experiments"] if x["experiment"] == p["experiment"]]
    assert item["status"] == "completed" and item["purpose"] == p["purpose"]
    assert item["seeds"] == p["seeds"] and item["details"]["commit"] == run["commit"]
    assert item["details"]["lock"] == sha256(module.LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return p, folder, run


def test_high_archive():
    p, folder, _ = inputs(high)
    summary = high.analyze(p, folder)
    assert summary == read(folder / "summary.json")
    data, _, runs = load_rate(p, folder, 50)
    assert len(runs) == 64 and all(x["first_equal"] for x in runs)
    assert data.shape == (64, 4, 7, 640)
    assert len(summary["primary"]) == 9
    assert np.isclose(summary["alpha"]*9, p["alpha"])
    for label, t in summary["primary"].items():
        assert t["n"] == (32 if label.endswith("early_switch") else 64)
        assert t["improved"] + t["ties"] + t["worse"] == t["n"]
        assert t["supported"] == (t["lower"] > 0)
        assert np.isclose(np.mean(t["per_session"]), t["mean"])


def test_direct_archive():
    p, folder, run = inputs(direct)
    summary = direct.analyze(p, folder)
    assert summary == read(folder / "summary.json")
    trace = read(folder.parent / p["trajectories"] / "summary.json")["records"]
    rows = summary["records"]
    assert len(rows) == 6 and list(rows) == list(trace)
    assert run["trajectories"] == {s:t["trajectory_sha256"] for s,t in trace.items()}
    audit = read(folder / "audit.json")
    for stamp, meta in audit.items():
        assert [z["delta"] for z in meta["trials"]] == p["delta_hz"]
        assert meta["span_hz"] == trace[stamp]["geo"]["span_hz"]
    for name, arm in summary["total"].items():
        for cond in p["conditions"]:
            t = arm[cond]
            assert t["bits"] == 12*4*1000*768
            assert t["errors"] == sum(r[name][cond]["errors"] for r in rows.values())
            assert t["errors"] - summary["total"]["combine"][cond]["errors"] == t["arm_only"]-t["ref_only"]
            assert np.isclose(t["ber"], np.mean(t["by_snr"]))
            assert np.isclose(t["ber"], np.mean([r[name][cond]["ber"] for r in rows.values()]))
        assert 0 <= arm["wait"] <= 14 and 0 <= arm["censored"] <= 48
