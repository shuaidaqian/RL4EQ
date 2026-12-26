"""用解析样本检查发射边界和非整频栅，测试不读取新接收数据。"""
import numpy as np
import pytest

from eme_long.source import records, read, old, name, ideal, Q, LENGTH, RATE
from eme_long.extract import Grid, TAPS, check, separated


def test_selection_and_prefix():
    rows = records()
    assert len(rows)==7
    assert len(set(p for r in rows for p in r["rx"]))==14
    for r in rows:
        log = read(old(r))
        assert [p["name"] for p in log["receivers"]]==[name(f) for f in r["rx"]]
        assert all(p["seconds"]==32 for p in log["receivers"])
    with pytest.raises(ValueError):
        name("a/../b.sigmf-meta")


def test_no_phase_seam():
    t = np.arange(-590,600)
    for i in (1,2,3):
        assert np.array_equal(ideal(t,LENGTH,Q),ideal(t+i*LENGTH,LENGTH,Q))


def test_delay_demodulation_crossing_period_boundary():
    b = Grid(2*RATE,1,11.3,RATE*Q/LENGTH)
    a = np.zeros((TAPS,len(b.offsets)),complex)
    a[[0,2,400,580],[1,12,21,39]] = [1.,.7j,.2-.45j,-.9]
    h = separated(a,b,59)
    assert h.shape==(200,581)
    assert check(h,a,b,59)<1e-7
    with pytest.raises(ValueError,match="保留频带"):
        check(h,a,b,58)
