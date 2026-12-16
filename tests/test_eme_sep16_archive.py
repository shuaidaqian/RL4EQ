"""逐会话重新核对冻结结论、胜负、评分量与频率网格的事后诊断。"""
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from eme_sep16.analysis import PLAN, analyze, first_lock, read_rate

FOLDER = Path(__file__).resolve().parents[1]/"docs/results/eme_sep16_confirm01"


def test_complete_frozen_report():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    summary = json.loads((FOLDER/"summary.json").read_text(encoding="utf8"))
    assert analyze(FOLDER)==summary
    assert len(summary["primary"])==4 and len(summary["descriptive"])==56
    for test in summary["primary"]:
        rate = test["rate"]
        roles = list(plan["arms"])
        delta = []
        for info in json.loads((FOLDER/f"r{rate}"/"audit.json").read_text(encoding="utf8"))["runs"]:
            with np.load(FOLDER/f"r{rate}"/f"{info['seed']}.npz") as f:
                a = f["data"]["errors"]
            count = int(a[:, roles.index(test["control"])].sum())-int(a[:, roles.index("half")].sum())
            delta.append(count/(4*a.shape[2]*768))
        n = len(delta)
        lo = mean(delta)-stdev(delta)*t.isf(.05/4, n-1)/np.sqrt(n)
        assert abs(test["lower"]-lo)<1e-12 and test["passed"]==(lo>.001)
        assert test["wins"]==sum(x>0 for x in delta)==n
        np.testing.assert_allclose(test["per_session"], delta, atol=1e-14)
    assert sum(r["bits"] for r in summary["descriptive"] if r["arm"]=="half")==88080384


def test_posthoc_frequency_resolution():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    data, hz, runs = read_rate(FOLDER, plan, 50)
    np.testing.assert_array_equal(data["hz"][:, :, 0], data["hz"][:, :, 1])
    stats = np.zeros((2, 5), int)
    step = 50000/1024/10
    for i, run in enumerate(runs):
        for event in run["path"]["events"]:
            start = event//1024+1
            target = hz[i, start]
            group = int(abs(target-step*np.rint(target/step))>1.5)
            stats[group, 0] += 1
            for j in range(4):
                errors = abs(data["hz"][i, j, 0, start:start+80]-target)
                stats[group, j+1] += first_lock(errors.reshape(16, 5).mean(1)) is None
    np.testing.assert_array_equal(stats, [[24, 1, 1, 3, 3], [8, 5, 8, 8, 8]])
