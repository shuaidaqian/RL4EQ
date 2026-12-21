"""复频率保号、时间原点消除与资料分组边界。"""
import numpy as np
import pytest

from eme_tracks.prepare import groups, names
from eme_tracks.train import HZ, fit, periodogram
from lunar_stream import Model


def test_no_repeated_stamp():
    plan = groups()
    assert len({s[:10] for s in plan["evaluation"]}) == 3
    for stamp in plan["evaluation"]:
        if stamp.startswith("2025-09-11"):
            assert all(p.startswith("2025-09-10/stockert_radar_2025_09_11") for p in names(stamp))


def test_signed_spectrum_and_normalization():
    # 两个窄带回波相对公共载波的频率为负 1 和正 3 Hz。共同频率偏移为 2 Hz。
    h = np.zeros((2400, 581), complex)
    t = np.arange(2400)*.01
    h[:, 0] = np.sqrt(3)*np.exp(2j*np.pi*t)
    h[:, 200] = np.exp(2j*np.pi*5*t)
    a, d = periodogram(h, 16.)
    assert abs(d["center_hz"]-2.) < 1e-8
    assert d["outside"] < 1e-10
    np.testing.assert_allclose(a.sum(), 1.)
    np.testing.assert_allclose(a[[0, 200]].sum(1), [.75, .25])
    np.testing.assert_allclose(a[[0, 200]] @ HZ, [-.75, .75], atol=1e-8)
    with pytest.raises(ValueError):
        periodogram(h, 0.)


def test_fixed_q2_can_reload(tmp_path):
    model = fit(7., "q2")
    assert np.array_equal(*model.fitted.prior)
    p = tmp_path / "model.npz"
    model.save(p)
    copy = Model.load(p)
    for name in ("basis", "pred", "obs", "cov", "prior"):
        a, b = (getattr(m.fitted, name) for m in (model, copy))
        assert np.array_equal(a, b)
        assert a.strides == b.strides
    with pytest.raises(ValueError):
        fit(12., "invalid")
