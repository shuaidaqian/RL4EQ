"""只用归档材料复核跨年测试，无需重新下载原始探测。"""
import numpy as np

from eme_moments.experiment import validate
from eme_october.run import LOCK, OUT, PLAN, SKY, digest, key, manifest, read


def test_october_inputs():
    assert manifest() == read(LOCK) == read(OUT / "run.json")["inputs"]
    chosen = read(SKY)["chosen"]
    bank = read(OUT / "bank.json")
    assert len(chosen) == len(bank) == 9
    assert len(set(read(PLAN)["seeds"])) == len(bank)
    for row, seed in zip(chosen, read(PLAN)["seeds"], strict=True):
        name = key(row["stamp"])
        info = read(OUT / (name + ".json"))
        assert info["hash"] == bank[name]["source"]
        assert bank[name]["seed"] == seed
        assert bank[name]["span"] == row["geo"]["span_hz"]
        assert row["geo"] == info["geo"]
        assert info["checks"]["closure"] < 1e-6
        assert info["checks"]["skill"] > 0
        left, right = info["receivers"]
        assert left["capture"] == right["capture"]
        assert left["sha256"] != right["sha256"]


def test_october_scores():
    results = read(OUT / "summary.json")
    assert results.keys() == read(OUT / "bank.json").keys()
    for name, row in results.items():
        path = OUT / (name + ".npz")
        assert digest(path) == row["sha256"]
        with np.load(path, allow_pickle=False) as archive:
            data = archive["data"]
            assert data.shape == (4, 5, 1000)
            assert np.all(archive["noise"] > 0)
            validate(data)
            assert np.array_equal(data["errors"].sum(-1), row["errors"])
            for field in ("arm_only", "ref_only"):
                assert not data[field][:, 2, 0].any()
