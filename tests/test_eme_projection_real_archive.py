"""核对固定传播表校准后八个先验的身份、实录帧数与参照判决。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal


def test_archived_power_constraints():
    folder = ROOT/"results/eme_projection_fit01"
    lock = read(ROOT/"protocols/eme_projection01.lock.json")
    stats = read(folder/"summary.json")
    p = read(ROOT/"protocols/eme_projection01.json")
    data = {}
    for key in p["arms"]:
        path = folder/(key+".npz")
        assert sha256(path.read_bytes()).hexdigest()==lock["docs/results/eme_projection_fit01/"+path.name]
        with np.load(path,allow_pickle=False) as f:
            data[key] = f["mass"]
    ix = np.minimum((np.arange(581)+1)//5,100)
    marginal = {k:np.bincount(ix,weights=d.sum(1)) for k,d in data.items()}
    e = marginal["E"]
    equal(stats["tail"],e[-1])
    mean = e[:-1]@np.arange(100)/e[:-1].sum()
    equal(mean,stats["mean_cell"])
    src = read(ROOT/"results/continual_v2_physical_mapping_20261119/audit.json")["first_point"]
    power = 10**(np.array(src["average_path_gains_db"])/10.)
    for k,t,v in [("P0",0.,power),("P",stats["theta_p"],power),("U",stats["theta_u"],np.ones(100))]:
        u = v*np.exp(np.arange(100)*t)
        u *= (1-e[-1])/u.sum()
        equal(marginal[k+"R"],np.r_[u,e[-1]])
        equal(marginal[k+"R"],marginal[k+"M"])
        if t!=0:
            np.testing.assert_allclose(u@np.arange(100)/u.sum(),mean,atol=1e-12,rtol=0)


def test_projection_raw_reference():
    folder = ROOT/"results/eme_projection_real01"
    rows = read(folder/"summary.json")
    assert read(folder/"run.json")["inputs"]==read(ROOT/"protocols/eme_projection01.lock.json")
    base = ROOT/"results/eme_switch_real01"
    refs = read(base/"summary.json")["rows"]
    assert set(rows)==set(refs) and sum(r["frames"] for r in rows.values())==1969
    for name,r in rows.items():
        src,old = (p/(name+".npz") for p in (folder,base))
        assert sha256(src.read_bytes()).hexdigest()==r["sha256"]
        assert sha256(old.read_bytes()).hexdigest()==refs[name]["sha256"]
        with np.load(src,allow_pickle=False) as a,np.load(old,allow_pickle=False) as b:
            assert a["wrong"].shape==(8,r["frames"],96)
            assert a["decisions"][0]==b["decisions"][0,0]
            e = np.unpackbits(a["wrong"],axis=-1).sum(-1,dtype=np.int64)
            assert np.array_equal(e[0],b["data"][0,0]["errors"])
            assert r["errors"]==e.sum(1).tolist()
            assert np.isfinite(a["hz"]).all()
            assert 0<=a["residual"].min()<=a["residual"].max()<=1.05e-5
