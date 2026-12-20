"""按权重、掩码与先验交叉对照核验几何适配归档。"""
from hashlib import sha256
import numpy as np

from eme_geometry.development import PLAN, ROOT, auxiliary, codes, learn, rank_for, read, width
from eme_moments.experiment import validate


def test_geometry_archive():
    folder = ROOT/"docs/results/eme_geometry_dev01"
    p = read(PLAN)
    run = read(folder/"run.json")
    assert p == run["plan"] and run["inputs"] == codes()
    saved = read(folder/"covariance.json")
    for k,row in auxiliary().items():
        for method,report in row.items():
            for field,x in report.items():
                np.testing.assert_allclose(x,saved[k][method][field],atol=1e-12)
    names = list(p["arms"])
    summary = read(folder/"summary.json")
    assert [t["session"] for t in summary] == ["zenodo_10","zenodo_20","zenodo_40",*p["sessions"]]
    for t in summary:
        rate = t["rate"]
        key = "stockert_bpsk" if rate==50 else "zenodo"
        assert t["width"] == width(key)
        assert t["rank"] == rank_for(learn(rate,t["width"]))
        path = folder/(t["session"]+".npz")
        assert t["sha256"]==sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as fp:
            data = fp["data"]
        validate(data)
        assert data.shape == (len(names), t["bits"]//768)
        assert data["errors"].sum(1).tolist() == t["errors"]
        ref = folder.parent/"eme_feedback_dev01/real"/path.name
        with np.load(ref,allow_pickle=False) as fp:
            np.testing.assert_array_equal(data["errors"][names.index("raw")],fp["data"]["errors"][3])
        for name,opt in p["arms"].items():
            k = names.index(name)
            assert np.all(data["beta"][k]==opt.get("strength",.5))
            if name in ("online","local","light","strong"):
                assert data["errors"][k,0] == data["errors"][names.index("full"),0]
            if name in ("online","light","strong","same_rank"):
                np.testing.assert_allclose(data["hz"][k],data["hz"][names.index("full")],atol=1e-8)
            if name in ("time_only","raw_rich"):
                np.testing.assert_allclose(data["hz"][k],data["hz"][names.index("raw")],atol=1e-8)
