"""训练目标、非负插值、交卷隔离、逐位不变性及同一校准预算。"""
import numpy as np
import pytest

from eme_neural.data import PLAN as SECOND, training_plan, waveform
from eme_scorecal.common import LAYOUT, PLAN, methods, read, sources
from eme_scorecal.fit import objective, solve
from eme_scorecal.receiver import adjust, basis, coefficients, combine, receive


def test_gradient_and_convex_solution():
    # 四个不重叠的节点，各自恰有 3:1 的正负软值，最优温度系数为 log(3)。
    design = np.eye(4)
    sample = np.tile([1., 1., 1., -1.], (1, 4, 1))
    one = solve(sample, design)
    assert np.allclose(one["weights"], np.log(3.), atol=1.e-6)
    pair = np.concatenate((sample, -sample))
    x = np.linspace(.1, .8, 8)
    _, g = objective(x, pair, design)
    for i, v in enumerate(np.eye(8)*1.e-6):
        diff = (objective(x+v, pair, design)[0]-objective(x-v, pair, design)[0])/2.e-6
        assert abs(g[i]-diff) < 1.e-8
    two = solve(pair, design)
    assert np.allclose(np.subtract(*two["weights"]), np.log(3.), atol=1.e-6)
    assert abs(two["nll"]-one["nll"]) < 1.e-10
    assert two["projected_gradient"] < 1.e-7


def fixture(p):
    return dict(centers=[.05, .1, .2, .4],
                single={k: dict(weights=[[1., 1., 2., 2.]]) for k in p["base"]},
                pair={k: dict(weights=[[1., .5, .5, 0.], [0., .5, .5, 1.]]) for k in p["base"][1:]})


def test_noise_and_agreement():
    p = read(PLAN)
    f = fixture(p)
    x = basis([.001, np.sqrt(.005), 2.], f["centers"])
    assert np.allclose(x, [[1, 0, 0, 0], [.5, .5, 0, 0], [0, 0, 0, 1]])
    for noise in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError):
            basis(noise, f["centers"])
    a, b = np.meshgrid([-2., 0., 3.], [-3., 0., 7.])
    for q in (0., .13, .5, 1.):
        v = combine(a, b, [q, 1-q])
        assert np.all(((a > 0) != (b > 0)) | ((v > 0) == (b > 0)))
    f["pair"]["C"]["weights"][0][2] = -1.
    with pytest.raises(ValueError):
        coefficients(f, .2)


def test_receive_and_schedule():
    p = read(PLAN)
    study = read(SECOND)
    item = next(training_plan(study))
    _, x, y, nv = waveform(item, study)
    w, k = y[1, :3], x[:3, LAYOUT.pilots]
    f = fixture(p)
    args = item["span"], nv[1], w, k, p
    raw, fr, _ = receive(*args, None)
    fitted, freq, _ = receive(*args, f)
    assert np.array_equal(adjust(raw, f, nv[1], p), fitted)
    assert np.array_equal(fr, freq)
    assert np.array_equal(raw > 0, fitted[:len(raw)] > 0)
    scores = dict(zip(methods(p), fitted, strict=True))
    for key in p["mix"]:
        assert not np.any(((scores[key] > 0) != (raw[0] > 0)) &
                          ((raw[0] > 0) == (scores[key[1:]] > 0)))
    w[-1] *= -1
    k[-1] *= -1
    other, _, _ = receive(*args, f)
    assert np.array_equal(other[:, :2], fitted[:, :2])
    rows = [r for g in ("training", "stockert", "wsrt") for r in sources(p, g)]
    assert len(rows) == len({r["stimulus"] for r in rows}) == 33+76+16
    assert all(r["id"].startswith(p["train_day"]) == (i < 33) for i, r in enumerate(rows))
