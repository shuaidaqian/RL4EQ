"""只检查预检边界、配置、确定性解调及合成输入，不读取新录音的载荷。"""
import json
import numpy as np
import pytest

from eme_zenodo.holdout import PLAN, validate, decode, receiver
from eme_zenodo.front import SearchSamples, labels, downsample, capture


def test_pairing_and_preflight():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    pairs = validate(plan)
    assert len(pairs)==13 and sum(r["frames"] for _, r in pairs)==518
    assert all(c["header_stop"]>=c["last_search"] for _, c in pairs)
    with pytest.raises(ValueError):
        validate(dict(plan, failed=[]))
    with pytest.raises(ValueError):
        capture(None, 10, np.ones(1025), 25000)


def test_prefix_and_slice():
    raw = np.exp(2j*np.pi*np.arange(500)/10)
    s = SearchSamples(raw)
    np.testing.assert_allclose(s[3:37], np.ones(34), atol=1e-12)
    assert s.stop==37
    np.testing.assert_allclose(s[0:2], downsample(raw, 0, 2))
    assert s.stop==37
    idx = np.array([0, 2, 3])
    z = np.array([1, np.nan, -1, 1.])
    np.testing.assert_array_equal(labels(z, 1, idx), z[idx])


def test_grid_controls_and_first_frame():
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    rx = np.exp(.07j*np.arange(1024))*np.sin(.113*np.arange(1024)**2)
    known = np.sign(np.cos(.4+np.arange(224)**2))
    for rate in (10, 40):
        factor = plan["rates"][str(rate)]["factor"]
        outputs = {}
        for arm in ("dense", "coarse", "local", "online", "base"):
            receiver0 = receiver(rate, .4, factor, plan["arms"][arm])
            assert len(receiver0.model.freq)==(33 if arm=="coarse" else 32*factor+1)
            outputs[arm] = receiver0.step(rx, known)[0]
        for arm in ["online", "local"]:
            np.testing.assert_allclose(outputs["dense"], outputs[arm], atol=2e-8)
        if rate==10:
            np.testing.assert_array_equal(outputs["dense"], outputs["coarse"])
