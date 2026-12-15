"""用独立稠密方程检查可见抽头压缩、迟到回波与复共轭约定。"""
from pathlib import Path
import json
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from eme_tail.model import N, PilotModel, prior_bank
from eme_tail.detect import Detector, joint_solve
from eme_tail.replay import summarize
from measured_eme.online import OnlineReceiver
from measured_eme.observations import ROOT


def test_late_colored_against_dense():
    j = np.arange(35).reshape(7,5)
    h = np.cos(j**2)+1j*np.sin(j)
    b = np.sin(j[:,:3])+.3j*np.cos(j[:,:3]/2)
    y = np.exp(.3j*np.arange(7))
    v = np.linspace(.3,1.,7)
    u,r,_ = joint_solve(y,v,csr_matrix(h),csr_matrix(b))
    c = np.diag(v) + b@b.conj().T
    lhs = (h.conj().T @ np.linalg.solve(c,h)).real + .5*np.eye(5)
    rhs = (h.conj().T @ np.linalg.solve(c,y)).real
    np.testing.assert_allclose(u[:5],np.linalg.solve(lhs,rhs),atol=2e-5)
    assert r < 1e-5


@pytest.mark.parametrize("rate,rank",[(10,56),(20,88),(40,175),(50,278)])
def test_covariance_energy_and_baseline(rate,rank):
    m = PilotModel(rate,.25,prior_bank(rate,"joint"))
    d = Detector(m)
    assert len(m.visible)==rank
    tx = np.sign(np.cos(np.arange(N)**2))
    rx = tx*np.exp(1.8j*np.arange(N)/N)
    post = m.update(rx,tx[m.positions])
    b,p = d.components(post,3)
    np.testing.assert_allclose(np.asarray(b.multiply(b.conj()).sum(1)).ravel(),p,atol=1e-12)
    if rate==10:
        original = OnlineReceiver(10,.25)
        a,_ = original.step(rx,tx[m.positions])
        z,_,_ = d.solve(d.form(rx,post),post)
        np.testing.assert_allclose(a,z[m.layout.data],atol=1e-7)


def test_archive_pairing():
    root = ROOT/"docs/results"
    path = root/"eme_tail_dev01"
    rows = [json.loads(s) for s in (path/"frames.jsonl").read_text().splitlines()]
    assert len(rows)==len({(r["session"],r["frame"],r["mode"],r["nodes"]) for r in rows})==4248
    assert summarize(rows)==json.loads((path/"summary.json").read_text(encoding="utf8"))["results"]
    ref = {}
    for line in (root/"eme_fair_dev01/frames.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["arm"] in ("joint","product","single_gauss"):
            ref[r["rate"],r["frame"],r["arm"]] = r
    for r in rows:
        if r["rate"]!=50 and r["nodes"]==0:
            a = ref.pop((r["rate"],r["frame"],r["mode"]))
            assert a["errors"] == r["errors"]
            assert a["hz"] == pytest.approx(r["hz"],abs=1e-8)
    assert not ref
