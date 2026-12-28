"""直接枚举允许的分档参数表，验证后 3 段没有进入 8 段训练目标。"""
from hashlib import sha256
from itertools import product

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal


def optimum(grid,cells,mode):
    # 联合规则也穷举全部 12^4 个候选，以便与生产程序逐列选择交叉检查。
    def rank(i):
        a,b = grid[i]
        return abs(b-.5),b,a

    def key(q):
        vals = [rank(i) for i in q]
        loss = sum(cells[k,i] for k,i in enumerate(q))
        if mode=="alpha":
            return loss,vals[0][:2],vals
        if mode=="beta":
            return loss,vals[0][2],vals
        return loss,vals

    def valid(q):
        A,B = zip(*(grid[i] for i in q))
        return ((mode not in ("fixed","beta") or len(set(A))==1)
                and (mode not in ("fixed","alpha") or len(set(B))==1))

    return min(filter(valid,product(range(len(grid)),repeat=4)),key=key)


def test_calfit_independent_selection():
    folder = ROOT/"results/eme_calfit01"
    file = ROOT/"protocols/eme_calfit01.json"
    p,bank,s = read(file),read(folder/"bank.json"),read(folder/"summary.json")
    fit = s["policy"]
    assert bank["inputs"]==read(file.with_suffix(".lock.json"))
    assert list(s["rows"])==list(bank["rows"]) and len(s["rows"])==11
    assert [r["seed"] for r in bank["rows"].values()]==p["seeds"]
    assert p["fit"]==8 and p["frames"]==192
    grid = list(product(p["alphas"],p["betas"]))
    cells = np.zeros((4,2,12),np.int64)
    loss = np.empty((11,4,2,12),np.int64)
    for i,(stamp,row) in enumerate(s["rows"].items()):
        assert stamp.startswith("20250910")
        path = folder/(stamp+".npz")
        assert sha256(path.read_bytes()).hexdigest()==row["sha256"]
        with np.load(path,allow_pickle=False) as d:
            equal(d["noise"],row["noise"])
            slots = np.argmin(abs(np.log(d["noise"][:,None]/fit["centers"])),axis=1)
            assert slots.tolist()==fit["slots"][i]
            data = d["data"]
            assert data.shape==(4,24,192)
            assert np.all(data["beta"]==np.array([b for a,b in grid]*2)[None,:,None])
            e = data["errors"].astype(np.int64)
            assert e.min()>=0 and e.max()<=768
            assert row["errors"]==e.sum(-1).tolist()
            loss[i] = e.sum(-1).reshape(4,2,12)
            if i<8:
                np.add.at(cells,slots,loss[i])
    assert fit["cells"]==cells.tolist()
    for j,prior in enumerate(p["priors"]):
        for mode in p["rules"]:
            costs = cells.sum(1) if mode=="shared" else cells[:,j]
            ids = optimum(grid,costs,mode)
            rec = fit["rules"][prior][mode]
            assert list(zip(rec["alpha"],rec["beta"]))==[grid[k] for k in ids]
            for i,slots in enumerate(fit["slots"]):
                assert rec["losses"][i]==[int(loss[i,h,j,ids[k]]) for h,k in enumerate(slots)]
