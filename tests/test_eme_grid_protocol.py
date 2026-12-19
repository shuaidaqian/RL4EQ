"""按确定性轨迹验证事件截尾与逐会话推断。"""
import json
import numpy as np
import pytest

from eme_frequency.confirmation import PLAN, DETAIL, N, assignments, analyze, waiting


def test_censor_and_first_valid_start():
    x = np.full(80, 3.)
    x[:10] = 0.
    assert waiting(x, 1.5)==14
    x[-15:] = 1.5
    assert waiting(x, 1.5)==13
    x[10:15] = 1.
    assert waiting(x, 1.5)==0


def test_per_trajectory_scoring():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    records = np.zeros((32, 4, 2, 640), DETAIL)
    records[:, :, 0]["hz"] = 2.
    records[:, 0, 0]["errors"] = 3
    records[:, 0, 1]["online_only"] = 3
    runs = []
    for seed, scene in assignments(plan):
        count = {"step":1, "repeat":3}.get(scene[-1], 0)
        runs.append(dict(seed=seed, scene=scene, path=dict(events=[120*N, 290*N, 490*N][:count])))
    hz = np.zeros((32, 640))
    result = analyze(plan, records, hz, runs)
    assert result["primary"]["wait"]["mean"]==14
    assert result["primary"]["wait"]["n"]==16
    assert result["primary"]["ber"]["n"]==32
    assert result["primary"]["ber"]["mean"]==pytest.approx(3/4/768)
    assert result["descriptive"][0]["censored"]==32
    assert result["descriptive"][1]["censored"]==0
    records[2, 0, 1]["online_only"] = 0
    with pytest.raises(ValueError):
        analyze(plan, records, hz, runs)
