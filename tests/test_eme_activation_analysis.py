"""在固定小样本上检查双方均可能增错、条件联立和初末时间窗。"""
import numpy as np
import eme_activation.analysis as study
from eme_activation.calibration import items
from eme_activation.common import PLAN, read, earlier


def test_windows_and_disagreement(monkeypatch):
    p = read(PLAN)
    names = earlier.methods(p)
    z = np.zeros((4, len(names), 12, 96), np.uint8)
    z[:, names.index("CRI"), :, 0] = 0b10110110
    z[:, names.index("CR"), :, 0] = 0b11010000
    monkeypatch.setattr(study, "unpack", lambda *args: (z, None))
    r = study.summarize("stockert", {"frames": 12}, p)
    for window, size in (("all", 12), ("early", 5), ("late", 6), ("last", 5)):
        result = study.totals(p, {"a": r, "b": r}, [0, 1, 2, 3], window)
        v = result["changes"]["CRI_CR"]
        assert result["bits"] == 2*4*size*768
        assert v["corrected"] == 3*8*size and v["introduced"] == 8*size
        assert v["net"] == 2*8*size and v["wins"] == 2
        assert v["leave"] == [8*size, 8*size]
        assert result["changes"]["TCRI_TCR"]["ties"] == 2


def test_constraints_and_protocol():
    p = read(PLAN)
    assert all(k in earlier.methods(p) for pair in study.pairs(p) for k in pair)
    rows = {k: items(k) for k in ("training", "stockert", "wsrt")}
    assert [len(v) for v in rows.values()] == [33, 76, 16]
    assert len({x["stimulus"] for q in rows.values() for x in q}) == 125
    assert [k["id"] for k in rows["training"]] == list(read(earlier.OUT/"training.json")["rows"])
    assert len({k["id"] for k in rows["stockert"]} & {k["id"] for k in rows["wsrt"]}) == 9
    states = {site: {"tests": {a+"_"+b: {"supported": True} for a, b in p["tests"]}}
              for site in ("stockert", "wsrt")}
    assert study.decisions(states, p)["activation"]
    states["wsrt"]["tests"]["TCRI_TCR"]["supported"] = False
    assert not study.decisions(states, p)["activation"]
    assert study.decisions(states, p)["replication"]
    states["stockert"]["tests"]["TC0_TC"]["supported"] = False
    assert not study.decisions(states, p)["pretraining"]
