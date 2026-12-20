"""从所有后续发射逐帧数组重建同源配对结论。"""
from eme_repeat.evaluation import ROOT, PLAN, check, read


def test_repeat_results():
    p = read(PLAN)
    folder = ROOT/"docs/results"/p["experiment"]
    out = check(folder)
    assert out == read(folder/"summary.json")
    for rate,group in out.items():
        spec = p["expected"][rate]
        for name,stats in group.items():
            assert len(stats["files"]) == spec["files"]
            assert stats["all"]["bits"] == spec["frames"]*768
            assert stats["first"]["bits"] == spec["slots"]*768
            assert stats["last5"]["bits"] == spec["slots"]*768*5
            for key in ("bits","errors","geometry_only","other_only","saved"):
                assert sum(q[key] for q in stats["files"].values()) == stats["all"][key]
            for split in ("all","first","last5","complete"):
                assert stats[split]["errors"]-group["geometry"][split]["errors"] == stats[split]["saved"]
                assert stats[split]["other_only"]-stats[split]["geometry_only"] == stats[split]["saved"]
