"""以手算轨迹核验帧边界、统计单位和截尾约定。"""
import numpy as np

from eme_report.trajectory import BITS, event_rows, first_lock, paired, summarize_events
from eme_stress.run import DETAIL
from eme_stress.wave import N


def test_recovery_index_and_right_censoring():
    error = np.full(16, 4.)
    error[:2] = 0.
    assert first_lock(error) is None
    error[-3:] = [1., -1., 1.5]
    assert first_lock(error)==13
    error[2] = 1.5
    assert first_lock(error)==0


def test_event_scoring_and_summary():
    data = np.zeros((1, 100), DETAIL)
    data["errors"][0] = np.arange(100)
    data["hz"][0, 21:23] = 2.
    data["hz"][0, 61:77] = 2.
    runs = [dict(seed=0, path=dict(events=[20*N+113, 60*N]))]
    events = event_rows(data, np.zeros((1, 100)), runs)
    assert events[0]["recovery"]==2 and events[1]["recovery"] is None
    assert events[0]["offset"]==113 and events[0]["before"]==15.5/BITS
    assert events[0]["event"]==20/BITS and events[0]["after3"]==22/BITS
    assert events[0]["next8"]==27.5/BITS
    s = summarize_events(events)
    assert s["censored"]==1 and s["count"]==2 and s["median_observed"]==2.


def test_paired_descriptions_are_per_session():
    x = paired([1, 0, -1, 2])
    assert x["wins"]==2 and x["losses"]==1 and x["ties"]==1
    assert x["mean"]==.5 and x["interval"][0]<0<x["interval"][1]
