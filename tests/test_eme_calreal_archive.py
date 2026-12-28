"""复核各段估噪所选参数以及实录旧主方法的逐帧输出。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal


def test_real_tables_and_reference():
    folder = ROOT/"results/eme_calreal01"
    s = read(folder/"summary.json")
    run = read(folder/"run.json")
    arms = read(ROOT/"protocols/eme_caleval01.json")["arms"]
    assert run["inputs"]==read(ROOT/"protocols/eme_caleval01.lock.json")
    old = ROOT/"results/eme_transition_real01"
    ref = read(old/"summary.json")
    fit = read(ROOT/"results/eme_calfit01/summary.json")["policy"]
    assert len(s)==6 and list(s)==list(ref) and len(run["arms"])==len(arms)==15
    assert sum(row["frames"] for row in s.values())==1969
    active = set()
    for k,r in s.items():
        path,base = folder/(k+".npz"),old/(k+".npz")
        assert sha256(path.read_bytes()).hexdigest()==r["sha256"]
        assert sha256(base.read_bytes()).hexdigest()==ref[k]["sha256"]
        assert r["noise"]==ref[k]["noise"] and r["frames"]==ref[k]["frames"]
        slot = np.argmin(abs(np.log(np.array(fit["centers"])/r["noise"])))
        active.add(int(slot))
        with np.load(path,allow_pickle=False) as f,np.load(base,allow_pickle=False) as g:
            a = f["data"]
            assert a.shape==(15,r["frames"])
            for field in ("errors","first","hz","residual","beta","reset","q2"):
                assert np.array_equal(a[field][14],g["data"][field][0])
        assert a["errors"].sum(1).tolist()==r["errors"]
        seen = {}
        for i,((prior,mode),((q,alpha),beta)) in enumerate(zip(arms,run["arms"],strict=True)):
            assert q==prior
            if mode in fit["rules"][q]:
                equal(fit["rules"][q][mode]["alpha"],alpha)
                equal(fit["rules"][q][mode]["beta"],beta)
            elif mode=="published":
                equal(alpha,[0,0,.5,1])
                equal(beta,[.5,.5,.75,.75])
            else:
                equal(alpha,[0]*4)
                equal(beta,[.5 if mode=="half" else 1.]*4)
            assert np.all(a["beta"][i]==beta[slot])
            key = (q,alpha[slot],beta[slot])
            assert np.array_equal(seen.setdefault(key,a[i]),a[i])
    # 该组实录实际只检验了一个表项。
    assert active=={2}
