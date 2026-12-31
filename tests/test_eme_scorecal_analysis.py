"""用固定小样本核实逐位正负方向、时间窗、跨站限制和先验诊断。"""
import numpy as np

import eme_scorecal.analysis as analysis
from eme_scorecal.common import OUT, PLAN, methods, read
from eme_scorecal.diagnosis import diagnose


def test_metrics(monkeypatch):
    p = read(PLAN)
    names = methods(p)
    wrong = np.zeros((7, len(names), 12, 96), np.uint8)
    wrong[:, names.index("A"), :, 0] = 0b01111000
    wrong[:, names.index("TC"), :, 0] = 0b00110001
    wrong[:, names.index("C"), :, 0] = 0b00110001
    ce = np.arange(len(names))[None, :, None] * np.ones((7, 1, 12))
    monkeypatch.setattr(analysis, "unpack", lambda *args: (wrong, {"nll": ce}))
    row = analysis.one_record("stockert", {"frames": 12}, p)
    for label, n in (("all", 12), ("early", 5), ("late", 6)):
        x = analysis.totals({"x": row, "y": row}, ["x", "y"], [0, 1, 5, 6], label, p)
        assert x["bits"] == 8*n*768 and x["nll"]["TC"] == names.index("TC")
        v = x["changes"]["A_TC"]
        assert v["corrected"] == 2*n*8 and v["introduced"] == n*8
        assert v["net"] == n*8 and v["wins"] == 2 and v["leave"] == [n*4, n*4]
        assert x["changes"]["C_TC"]["ties"] == 2


def test_no_average_override():
    p = read(PLAN)
    group = {"changes": {"A_TC": {"net": 1}}}
    wins = {a+"_"+b: {"supported": True} for a, b in p["tests"]}
    station = {"tests": wins, "boundary": group, "10": group, "15": group}
    r = {"stockert": dict(station), "wsrt": dict(station), "real": {"all": group}}
    assert analysis.decisions(r, p)["candidate"]
    r["wsrt"]["15"] = {"changes": {"A_TC": {"net": -1}}}
    assert not analysis.decisions(r, p)["candidate"]
    wins["TC0_TC"]["supported"] = False
    assert not analysis.decisions(r, p)["pretraining"]


def test_channel_vs_bit():
    x = diagnose()
    assert x == read(OUT/"diagnosis.json")
    a = x["2"]["comparisons"]["C"][2]
    assert a["snr"] == 10 and a["mse_wins"] == 74 and a["conflicts"] == 73 and a["net"] == -1311
    b = x["5"]["comparisons"]["C"][5]
    assert b["snr"] == 10 and b["ber_wins"] == 4 and b["net"] == 325
