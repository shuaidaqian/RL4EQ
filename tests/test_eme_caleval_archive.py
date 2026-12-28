"""独立核算离线分档评估的 15 组方法、12 项比较与同表项等价条件。"""
import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal,records,verify


def test_caleval_counts_and_tests():
    p,s,e = records("eme_caleval01")
    assert e.shape==(21,4,15,768)
    assert s["bits_per_arm"]==21*4*768*768 and len(s["tests"])==12
    equal(e.sum((0,1,3))/s["bits_per_arm"],s["ber"])
    equal(e.mean((0,3))/768,s["by_snr"])
    assert set(s["by_day"])==set(k[:8] for k in s["rows"])
    for day,d in s["by_day"].items():
        equal(e[[k.startswith(day) for k in s["rows"]]].mean((0,3))/768,d)
    diffs = {k:(e[:,:,i]-e[:,:,j]).mean((1,2))/768 for k,(i,j) in p["comparisons"].items()}
    verify(s,diffs)
    fit = read(ROOT/"results/eme_calfit01/summary.json")["policy"]
    config = read(ROOT/"results/eme_calreal01/run.json")
    assert config["inputs"]==read(ROOT/"protocols/eme_caleval01.lock.json")
    assert len(config["arms"])==15
    for i,row in enumerate(s["rows"].values()):
        for j,n in enumerate(row["noise"]):
            slot = np.argmin(abs(np.log(np.array(fit["centers"])/n)))
            seen = {}
            for h,((prior,a),b) in enumerate(config["arms"]):
                key = (prior,a[slot],b[slot])
                assert np.array_equal(seen.setdefault(key,e[i,j,h]),e[i,j,h])
