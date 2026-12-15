"""不读取或生成待确认随机会话。以确定性轨迹核对冻结统计。"""
from collections import Counter
import json

import numpy as np
import pytest

from eme_sep16.experiment import PLAN, N, Path, DETAIL, assignments, schedule, decode
from eme_sep16.analysis import events, primary


def test_independent_assignment_and_fixed_duration():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    jobs = assignments(plan)
    assert len({j[0] for j in jobs})==len(jobs)==96
    for rate in plan["rates"]:
        group = [scene for _, scene in jobs if scene[0]==rate]
        assert len(group)==(64 if rate==10 else 32)
        c = Counter(scene[1] for scene in group)
        assert c["stockert"]==c["ata0"]+c["ata1"]
    test = Path("step", -3.3, 4.2, (56*N+89,))
    for scale in (1, 5):
        event, f = schedule(test, scale)
        assert len(f)==129*N*scale and event.events[0]==test.events[0]*scale
        assert np.flatnonzero(f==4.2)[0]==(test.events[0]+N)*scale


def test_primary_uses_one_observation_per_random_field():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    data = np.zeros((4, 4, len(plan["arms"]), 16), DETAIL)
    names = list(plan["arms"])
    data["errors"][:, 0, names.index("local"), :] = 4
    data["errors"][:, :, names.index("online"), :] = np.arange(4)[:, None, None]
    test, other = primary(plan, 10, data)
    assert test["count"]==4 and test["alpha"]==.0125
    assert test["passed"] and test["lower"]==pytest.approx(1./768)
    assert other["lower"]<0 and not other["passed"]
    data["errors"][:, 0, names.index("local"), :] = 3
    assert not primary(plan, 10, data)[0]["passed"]


def test_event_uses_equal_physical_windows():
    for scale in (1, 5):
        values = np.zeros((1, 128*scale), DETAIL)
        event = 50*scale
        values["hz"][0, event+1:event+1+scale] = 3.
        values["errors"][0, event+1:event+1+3*scale] = 12
        r = events(values, np.zeros_like(values["hz"]),
                   [{"path": {"events": [event*N+473]}}], scale)
        assert r["median_observed"]==1 and r["after3"]==12/768 and r["next8"]==0.


def test_two_rates_without_data_or_true_snr():
    y = np.exp(.11j*np.arange(2*N)).reshape(2, N)
    known = np.sign(np.sin(.2+np.arange(448)**2)).reshape(2, 224)
    for rate in (10, 50):
        z, stats = decode(rate, {"strength": .5}, .4, y, known)
        assert z.shape==(2, 768) and np.all(stats["residual"]<1.05e-5)
