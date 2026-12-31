"""预测历史遵守原始边界，真实帧的标签不会进入方法。"""
import numpy as np
import pytest

from eme_age.receiver import predict_without_observation, receive as history
from eme_neural.data import LAYOUT, PR, PLAN as TRAIN, read, training_plan, waveform
from eme_transfercheck.receive import process
from eme_historycheck.common import PLAN
from eme_historycheck.receiver import Anchor, receive


@pytest.fixture(scope="module")
def case():
    p = read(TRAIN)
    row = next(training_plan(p))
    _, x, y, n = waveform(row, p)
    return row["span"], n[1], read(PLAN)["arms"], y[1, :4], x[:4, LAYOUT.pilots]


def test_compare_with_frozen_reference(case):
    span, noise, arms, w, k = case
    b, h, r = receive(*case)
    a, f, _ = history(PR, span, noise, "anchor", w, k)
    j, g, _ = process(*case)
    assert np.array_equal(a, b[0]) and np.array_equal(h, f) and r <= 1.05e-5
    assert np.array_equal(j[:, :2], b[:, :2]) and np.array_equal(g[:2], h[:2])
    assert np.any(j[:, 2:] != b[:, 2:])
    y, p = w.copy(), k.copy()
    y[-1] *= -1
    p[-1] *= -1
    c, u, _ = receive(span, noise, arms, y, p)
    assert np.array_equal(c[:, :-1], b[:, :-1]) and np.array_equal(u[:-1], h[:-1])
    with pytest.raises(ValueError):
        receive(span, noise, arms, y, k[:, :223])


def test_post_frame_prediction_and_tail(case):
    span, noise, arms, w, k = case
    s = Anchor(span, noise, arms)
    base = Anchor(span, noise, ["A"])
    s.step(w[0], k[0])
    base.step(w[0], k[0])
    rx = s.stream.rx
    weight, message, edge = predict_without_observation(rx)
    s.step(w[1], k[1])
    base.step(w[1], k[1])
    assert np.array_equal(weight, rx.model.weight)
    assert np.array_equal(message.mean, rx.message.mean)
    assert np.array_equal(message.variance, rx.message.variance)
    assert np.array_equal(edge.mean, rx.refiner.edge.mean)
    assert np.array_equal(rx.previous, base.stream.rx.previous)
    assert s.stream.age == 2
