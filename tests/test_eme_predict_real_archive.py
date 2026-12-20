"""重算条件导频在六段回放上的配对错位和首帧隔离。"""
import numpy as np

from eme_predict.experiment import PLAN, ROOT, LOCK, check, digest, manifest, read


def test_six_record_replay():
    p = read(PLAN)
    folder = ROOT / "docs/results" / p["real_experiment"]
    run = read(folder / "run.json")
    assert run["plan"] == {k:v for k,v in p.items() if k != "seeds"}
    assert manifest() == read(LOCK) == run["inputs"]
    reference = read(folder.parent / "eme_export_dev01/summary.json")
    replay = read(folder / "summary.json")
    assert list(replay) == [r["session"] for r in reference]
    for r in reference:
        name = r["session"]
        info = replay[name]
        path = folder / f"{name}.npz"
        assert digest(path) == info["sha256"]
        with np.load(path, allow_pickle=False) as f:
            d = f["data"]
        check(p, d)
        assert info["bits"] == r["bits"] == 768*d.shape[1]
        assert info["numerical"]["flips"] == 0
        assert info["errors"]["point"] == r["errors"]
        assert d["errors"].sum(1).tolist() == list(info["errors"].values())
