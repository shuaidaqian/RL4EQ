"""严格区分晚窗、起始阶段及最差一千帧的历史增量。"""
import numpy as np
import pytest

from eme_integrated import long_run as study


def test_long_windows():
    e = np.zeros((2,4,2,10000),np.int32)
    e[:,:,1,2:5] = 2
    e[:,:,1,5000:] = 5
    e[1,:,0,1000:2000] = 3
    d = study.metrics(e)
    assert np.allclose(d["late"],5/768)
    assert np.allclose(d["growth"],3/768)
    assert np.allclose(d["own"],0)
    assert np.allclose(d["sustained"],[0,-3/768])
    with pytest.raises(ValueError):
        study.metrics(e[:,:,:,:9999])


def test_source_times_and_shape():
    p = study.read(study.PLAN)
    assert p["prior"]=="PR" and p["arms"]==["joint","anchor"]
    assert p["frames"]==10000 and p["snrs"]==[0,5,10,15]
    rows = study.original.sources()
    ref = study.read(study.original.OUT/"bank.json")["rows"]
    assert len(rows)==7 and list(rows)==list(ref)
    assert all(v["source"]==ref[k]["source"] for k,v in rows.items())
    assert len(set(p["seeds"]))==len(rows)
