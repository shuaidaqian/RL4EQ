"""复核资料边界、时标、功率与预测统计，无需获取原始大文件。"""
import numpy as np

from eme_chirp.extract import (LOCK, PLAN, OUTPUT, ROOT, SOURCE, digest, key, manifest, read,
                               TAPS, RATE)
from eme_chirp.source import files


def test_split_and_measured_trajectory_profiles():
    plan = read(PLAN)
    selected = read(SOURCE)
    configs = read(OUTPUT)["configs"]
    assert manifest() == read(LOCK)
    seen = set()
    for mode in ("development", "evaluation"):
        out = ROOT / "docs/results" / plan["experiment" if mode == "evaluation" else mode]
        run = read(out / "run.json")
        assert run["inputs"] == manifest() and run["selected"] == selected[mode] and run["mode"] == mode
        assert run["tx"]["max_error"] <= 5e-5
        data = read(out / "summary.json")
        assert data["profiles_sha256"] == digest(out / "profiles.npz")
        assert list(data["records"]) == selected[mode]
        with np.load(out / "profiles.npz", allow_pickle=False) as profiles:
            for stamp, info in data["records"].items():
                assert info == read(out / (key(stamp)+".json"))
                assert [x["name"] for x in info["files"]] == files(stamp)
                for x in info["files"]:
                    assert x["data"]["sha256"] not in seen
                    seen.add(x["data"]["sha256"])
                assert info["geo"] == configs[stamp]
                assert info["closure"]["count"] == 22*RATE
                assert info["closure"]["relative_rms"] < 1e-5
                assert info["checks"]["gaps"]["scored"] == 12000
                assert info["checks"]["gaps"]["withheld"] == 13920
                pdp = profiles[key(stamp)+"_pdp"]
                power = profiles[key(stamp)+"_power"]
                assert pdp.shape == (TAPS,) and power.shape == (2400,)
                assert np.all(pdp >= 0.) and np.all(power >= 0.)
                np.testing.assert_allclose(pdp.sum(), power.mean(), atol=1e-12)
                values = info["estimated"]
                assert np.isclose(pdp.sum(), values["mean_power"])
                assert np.isclose(pdp[:50].sum()/pdp.sum(), values["early_power_fraction"])
                assert np.isclose(np.searchsorted(pdp.cumsum(), pdp.sum()*.9)/50,
                                  values["delay_90_ms"])
                np.testing.assert_allclose(np.percentile(power, (5, 50, 95)), values["ten_ms_power_percentiles"])
    assert len(seen) == 14
