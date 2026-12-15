"""逐会话重算全部开发统计，不复用模拟种子。"""
import json

import numpy as np

from eme_report.trajectory import aggregate, read
from measured_eme.observations import ROOT


def test_recompute_development():
    folder = ROOT/"docs/results/eme_stress_dev01"
    args = read(folder)
    plan, data, hz, runs = args
    assert len(set(plan["seeds"]))==16 and data.size==81920
    report = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    assert aggregate(*args)==report["results"]
    for name in ("local", "tail", "bridge", "half", "quarter"):
        arm = list(plan["arms"]).index(name)
        s = data[:, :, arm, 0]
        assert not np.any(s["arm_only"]+s["online_only"])
    assert sum(len(r["path"]["events"]) for r in runs)==16
    for run in runs:
        assert len(set(r["rx_hash"] for r in run["calibration"]))==4
    assert hz.shape==(16, 128)
