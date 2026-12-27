"""脱离原接收代码，从逐帧归档复核平稳预测的离线折扣训练。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs"
RESULTS = ROOT/"results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def files(folder,rows):
    errors = []
    for stamp,record in rows.items():
        path = folder/(stamp+".npz")
        assert sha256(path.read_bytes()).hexdigest()==record["sha256"]
        with np.load(path,allow_pickle=False) as f:
            v = f["data"]["errors"].astype(np.int64)
        assert v.sum(-1).tolist()==record["errors"]
        assert np.all((0<=v)&(v<=768))
        errors.append(v)
    return errors


def experiment(kind):
    name = "eme_linear_"+kind+"01"
    plan = read(ROOT/"protocols"/(name+".json"))
    folder = RESULTS/name
    bank = read(folder/"bank.json")
    assert bank["inputs"]==read(ROOT/"protocols"/(name+".lock.json"))
    assert [a["seed"] for a in bank["rows"].values()]==plan["seeds"]
    result = read(folder/"summary.json")
    assert list(bank["rows"])==list(result["rows"])
    return plan,result,np.stack(files(folder,result["rows"]))


def test_fitted_coefficients():
    p,r,e = experiment("fit")
    assert e.shape==(11,4,8,192)
    tab = e.sum(-1).reshape(11,4,2,4)
    fit = r["policy"]
    slots = np.asarray(fit["slots"])
    for s in range(4):
        loss = tab[:8][slots[:8]==s].sum(0)
        assert fit["training"][s]["counts"]==loss.tolist()
        for i,kind in enumerate(p["kinds"]):
            # 按距半值从近到远排序，等距离优先较小值。
            j = min([1,0,2,3],key=lambda a:loss[i,a])
            assert p["discounts"][j]==fit["discount"][kind][s]
            assert np.array_equal(tab[slots==s][:,i,j],np.asarray(fit["selected_errors"])[slots==s][:,i])
