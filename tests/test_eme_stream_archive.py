"""对照旧实测采样指纹，重算长短记录的错误和分窗。"""
import numpy as np

from eme_stream.replay import PLAN, ROOT, digest, manifest, read, summarize


def test_stream_archive():
    plan = read(PLAN)
    folder = ROOT / "docs/results" / plan["experiment"]
    run = read(folder / "run.json")
    assert run["plan"] == plan and run["inputs"] == manifest()
    groups = read(folder / "summary.json")
    for name, count in zip(plan["sessions"], plan["expected_frames"], strict=True):
        a = groups[name]
        old = read(folder.parent / plan["source"] / name / "capture.json")
        for k in ("receive_hash", "pilot_hash", "noise"):
            assert a["capture"][k] == old[k]
        path = folder / f"{name}.npz"
        assert digest(path) == a["sha256"]
        with np.load(path, allow_pickle=False) as data:
            frame = data["data"]
        assert frame.shape == (len(plan["arms"]), count)
        assert summarize(plan, frame) == a["arms"]
        for v in a["arms"].values():
            assert v["saved"] == v["arm_only"] - v["ref_only"]
            assert v["saved"] == v["errors"] - a["arms"]["geometry"]["errors"]
            assert sum(w["saved"] for w in v["windows"]) == v["saved"]
        assert a["arms"]["product"]["saved"] < 0 < a["arms"]["raw"]["saved"]
        assert all(w["saved"] > 0 for w in a["arms"]["online"]["windows"])
