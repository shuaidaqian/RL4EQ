"""逐帧核对交叉试验的开发录音、同频路径与新随机场。"""
from pathlib import Path

import numpy as np

from eme_moments.development import PLAN, analyze, check_pilots
from eme_moments.experiment import digest, inputs, read, validate


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_moments_dev01"


def test_moments_manifests():
    p = read(PLAN)
    lock = read(PLAN.with_suffix(".lock.json"))
    assert inputs(PLAN) == lock
    for mode in ("real","sim"):
        run = read(OUT/mode/"run.json")
        assert run["inputs"]==lock
        assert run["plan"] == {k:v for k,v in p.items() if mode=="sim" or k!="seeds"}
    reg = read(PLAN.parent/"continual_v2_seed_registry.json")
    entry, = [x for x in reg["experiments"] if x["experiment"]==p["experiment"]]
    assert entry["seeds"]==p["seeds"] and entry["status"]=="completed"
    assert entry["details"]["commit"]==read(OUT/"sim/run.json")["commit"]


def test_moments_simulation():
    p = read(PLAN)
    summary = analyze(p,OUT/"sim")
    assert summary == read(OUT/"sim/summary.json")
    for rate, group in summary.items():
        arms = group["arms"]
        # 两项平均主效应的和等于从 JJ 到 PP 的总增量。
        delta = np.array(arms["JJ"]["snr"])-arms["PP"]["snr"]
        np.testing.assert_allclose(np.array(group["pilot"])+group["channel"],delta,atol=1e-12)
        for opt in arms.values():
            assert opt["wins"]+opt["losses"]+opt["ties"]==32
            assert opt["bits"]==32*4*128*(int(rate)//10)*768
            assert np.isclose(opt["ber"],opt["errors"]/opt["bits"],atol=1e-12)


def test_moments_real():
    plan = read(PLAN)
    sessions = read(OUT/"real/audit.json")
    assert [x["name"] for x in sessions] == ["zenodo_10","zenodo_20","zenodo_40",*plan["real"]["sessions"]]
    for s in sessions:
        path = OUT/"real"/(s["name"]+".npz")
        assert s["sha256"]==digest(path)
        with np.load(path,allow_pickle=False) as f:
            data = f["data"]
        validate(data)
        check_pilots(plan["arms"],data)
        assert data.shape == (len(plan["arms"]),s["bits"]//768)
        assert data["errors"].sum(1).tolist()==s["errors"]
        with np.load(OUT.parent/"eme_feedback_dev01/real"/path.name,allow_pickle=False) as f:
            prior = f["data"]
        for i,j in ((0,3),(3,8),(9,2)):
            np.testing.assert_array_equal(data["errors"][i],prior["errors"][j])
