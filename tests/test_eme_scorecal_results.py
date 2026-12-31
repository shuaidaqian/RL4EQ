"""重算本轮所有方向，避免将站内显著性、两站一致和默认采用条件混淆。"""
from math import comb
import numpy as np
from eme_scorecal.analysis import all_stats
from eme_scorecal.common import OUT, PLAN, REGISTRY, LOCK, read


def test_paired():
    s = all_stats()
    assert s == read(OUT/"stats.json")
    decisions = s["decisions"]
    assert {k for k, v in decisions["cross_site"].items() if v} == {"A_TC", "TF_TCR"}
    assert not decisions["high"] and not decisions["candidate"] and not decisions["pretraining"]
    assert s["real"]["all"]["bits"] == 1512192
    assert s["real"]["all"]["changes"]["C_TC"]["net"] == -73
    p = read(PLAN)
    for key, n, ac, at, neural in [("stockert", 76, 14861, 15962, 1513),
                                  ("wsrt", 16, 4275, 3971, 594)]:
        x = s[key]
        whole = x["all"]
        assert whole["bits"] == n*4*192*768
        assert whole["changes"]["A_C"]["net"] == ac
        assert whole["changes"]["A_TC"]["net"] == at
        assert whole["changes"]["TF_TCR"]["net"] == neural
        for arm, value in whole["errors"].items():
            assert sum(x[str(p["snr"][j])]["errors"][arm] for j in p["primary"]) == value
            assert sum(t["errors"][arm] for t in x["days"].values()) == value
        for pair, test in x["tests"].items():
            v = whole["changes"][pair]
            assert test["p"] == sum(comb(n, j) for j in range(v["wins"], n+1))/2**n
            if test["supported"]:
                assert test["holm"] < .05 and min(test["by_date"].values()) > 0 and v["net"] > 0
                assert key != "wsrt" or x["extra"]["changes"][pair]["net"] > 0
        r, = (z for z in read(REGISTRY)["experiments"] if z["experiment"] == "eme_abc08_"+key)
        assert r["status"] == "completed" and r["seeds"] == [
            row["stimulus"] for row in read(LOCK)["items"][key]]
    assert s["stockert"]["10"]["changes"]["A_TC"]["net"] == -306
    assert s["stockert"]["15"]["changes"]["A_TC"]["net"] == 33


def test_compressed_differences():
    for g in ("real", "stockert", "wsrt"):
        s = read(OUT/(g+".json"))
        for k in [min(s["rows"]), max(s["rows"])]:
            with np.load(OUT/g/(k+".npz"), allow_pickle=False) as z:
                a = z["base"]
                errors = np.concatenate([a[:, None], z["delta"] ^ a[:, None]], axis=1)
                observed = np.unpackbits(errors, axis=-1).sum(axis=(-1, -2))
                assert observed.tolist() == s["rows"][k]["errors"]
                c, tc = [errors[:, s["arms"].index(q)] for q in ("C", "TC")]
                assert not np.any((a ^ tc) & ~(a ^ c))
