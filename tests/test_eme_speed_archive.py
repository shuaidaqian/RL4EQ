"""核对基准判决、三次耗时和逐位差额。"""
import numpy as np

from eme_stream.cost import PLAN, ROOT, analyze, digest, inputs, read, settings


def test_cost_replay():
    plan = read(PLAN)
    folder = ROOT / "docs/results" / plan["experiment"]
    run = read(folder / "run.json")
    assert run["inputs"] == inputs() and run["plan"] == plan
    groups = read(folder / "summary.json")
    assert list(groups) == plan["sessions"]
    for name, item in groups.items():
        rate = item["rate"]
        cfg = settings(plan, rate)
        info = read(folder / f"{name}.json")
        assert [i["name"] for i in info] == list(cfg)
        assert info[0]["trials"][0]["decisions"] == read(
            folder.parent / "eme_stream_bench01" / f"{name}.json")[0]["decisions"]
        for arm in info:
            assert max(t["max_residual"] for t in arm["trials"]) <= 1.05*cfg[arm["name"]]["tolerance"]
        path = folder / f"{name}.npz"
        assert digest(path) == item["sha256"]
        with np.load(path, allow_pickle=False) as f:
            data = f["data"]
        stats = analyze(info, data, rate)
        for key, values in stats.items():
            expected = item["arms"][key]
            for field in values:
                if field != "runs":
                    np.testing.assert_allclose(values[field], expected[field], rtol=1e-12)
            for a, b in zip(values["runs"], expected["runs"], strict=True):
                np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=1e-12)
