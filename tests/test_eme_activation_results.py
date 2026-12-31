"""独立从位掩码复核关键增量，检查日期反向时不得用总体结果替代原判据。"""
from math import comb
import numpy as np

from eme_activation.analysis import all_stats, OUT, read
from eme_activation.common import CAL, REGISTRY
from scripts.report_eme_decisions import report


def test_results():
    s = all_stats()
    assert s == read(OUT/"stats.json") and report(9) == (OUT/"tables.md").read_text(encoding="utf8")
    assert not any(s["decisions"]["cross_site"].values())
    for site, size, baseline, raw, calibrated, ref in (
            ("stockert", 76, 14597, 1276, 1263, 1043), ("wsrt", 16, 4045, 658, 749, 697)):
        study = s[site]
        x = study["all"]
        assert x["bits"] == size*4*192*768
        for k, n in (("A_C", baseline), ("CRI_CR", raw), ("TCRI_TCR", calibrated), ("TF_TCR", ref)):
            assert x["changes"][k]["net"] == n
            assert n == sum(study[b]["changes"][k]["net"] for b in ("0", "5", "10", "15"))
            assert n == sum(v["changes"][k]["net"] for v in study["days"].values())
        entry, = (r for r in read(REGISTRY)["experiments"] if r["experiment"] == "eme_abc09_"+site)
        assert entry["status"] == "completed" and entry["seeds"] == [
            r["stimulus"] for r in read(CAL)["items"][site]]
        for key, v in study["tests"].items():
            assert v["p"] == sum(comb(size, i) for i in range(v["wins"], size+1))/2**size
            ok = (v["holm"] < .05 and min(v["by_date"].values()) > 0 and
                  x["changes"][key]["net"] > 0 and (site != "wsrt" or v["extra"] > 0))
            assert ok == v["supported"]
    assert s["stockert"]["days"]["20250916"]["changes"]["TCRI_TCR"]["net"] == -180
    assert not s["stockert"]["tests"]["TF_TCR"]["supported"]
    assert s["wsrt"]["tests"]["TF_TCR"]["supported"]
    assert s["real"]["all"]["changes"]["TCRI_TCR"]["net"] == 18


def test_raw_disagreements():
    s = read(OUT/"stats.json")
    for site in ("stockert", "wsrt", "real"):
        src = read(OUT/(site+".json"))
        group = s[site]["all"]
        corrected = introduced = 0
        for k in group["ids"]:
            with np.load(OUT/site/(k+".npz"), allow_pickle=False) as f:
                i, j = [src["arms"].index(a)-1 for a in ("TCRI", "TCR")]
                delta = f["delta"]
                a = np.unpackbits(f["base"] ^ delta[:, i], axis=-1)
                b = np.unpackbits(f["base"] ^ delta[:, j], axis=-1)
                corrected += int(((a == 1) & (b == 0)).sum())
                introduced += int(((a == 0) & (b == 1)).sum())
        case = group["changes"]["TCRI_TCR"]
        assert (corrected, introduced) == (case["corrected"], case["introduced"])
