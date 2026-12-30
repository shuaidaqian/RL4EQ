"""离线先验比较的成对统计和归档复核。"""
import numpy as np

from eme_abc.common import OUT, PLAN, read
from scripts.report_eme_abc import holm, summarize, render


def test_stepdown():
    np.testing.assert_allclose(holm([.05, .001, .04, .7]), [.12, .004, .12, .7])


def test_exact_results():
    s = summarize(OUT, read(PLAN))
    assert s == read(OUT/"stats.json")
    assert render(s) == (OUT/"tables.md").read_text(encoding="utf8")
    t, r = s["trace"], s["real"]
    assert t["bits"] == 76*4*192*768
    assert r["bits"] == 1969*768
    assert t["errors"][:3] == [2228866, 2232671, 2232985]
    assert r["errors"][:3] == [84981, 85060, 85009]
    assert not any(x["support"] for x in t["tests"])
    for x in t["tests"]:
        assert x["net"] == sum(x["by_day"].values()) == sum(x["by_snr"])
    assert t["tests"][0]["wins"] == 18
    assert r["differences"]["A-C"] == [-7, 7, -24, 3, 26, -33]
    assert sum(v[0]-v[2] for v in r["prefixes"].values()) == 44
    assert np.array_equal(np.sum(list(t["windows"].values()), axis=0), t["by_snr"])
