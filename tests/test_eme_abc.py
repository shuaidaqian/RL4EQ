"""不读取任何测评分数即可验证的捕获输入、网络部署与消融约束。"""
import numpy as np
import pytest

from eme_abc.common import PR, OUT, PLAN, digest, read
from eme_abc.features import features, prefix
from eme_abc.replay import weights, cell_powers, seal, LOCK
from eme_projection.prior import totals, inflate
from lunar_transition import Offline


def test_only_authorized_prefix():
    with pytest.raises(ValueError):
        prefix(np.ones(2561), np.ones((1, 2561)))
    with pytest.raises(ValueError):
        prefix(np.zeros(2560), np.ones((1, 2560)))
    with pytest.raises(ValueError):
        prefix(np.ones(2560), np.ones((2, 2561)))


def test_branch_priors():
    arms = read(PLAN)["arms"]
    w = weights(arms)
    z = features(np.ones((4, 581))*.0003, np.array([.02, .1, .3, 1.]))
    base = Offline.load(PR)
    masses = cell_powers(w, z, base)
    assert masses.shape == (4, 6, 101)
    np.testing.assert_allclose(totals(base.mass), masses[0, 0], atol=1.e-14)
    np.testing.assert_allclose(inflate(masses[0, 0]), base.mass, atol=1.e-14)
    assert np.all(masses[:, :, -1] == masses[0, 0, -1])
    np.testing.assert_allclose(masses.sum(axis=-1), 1., atol=1.e-14)
    for k in ("B", "B0", "C", "C0"):
        assert {a:b.shape for a,b in w[k].items()} == {a:b.shape for a,b in w["C"].items()}
        assert w[k]["w0"].shape == (3, 32, 13)
    for i in range(4):
        np.testing.assert_allclose(cell_powers(w,z[i:i+1],base)[0], masses[i])
    assert not np.allclose(masses[0, 1], masses[0, 2])


def test_data_versus_hybrid_offsets():
    w = {k:np.zeros_like(a) for k, a in weights(["A", "C"])["C"].items()}
    x = np.zeros((1, 100, 13))
    c = cell_powers({"B":w, "C":w}, x, Offline.load(PR))[0]
    np.testing.assert_allclose(c[0], c[2])
    np.testing.assert_allclose(c[1, :-1], np.repeat((1.-c[0, -1])*.01, 100))


def test_seal_and_training_day():
    assert read(LOCK)["files"] == seal()
    assert all(k.startswith("2025-09-10T") for k in
               read(OUT.parent/"eme_tracks_train01/summary.json")["records"])
    fit = read(OUT/"fit.json")
    for k, v in fit["files"].items():
        assert digest(OUT/(k+".npz")) == v
    for rows in fit["trace"].values():
        assert len(rows) == 3
        assert all(r["export_max_abs"] < 2.e-6 for r in rows)
    for k in ("B", "C", "L"):
        assert all(len(r["loss"]["sim"]) == 45 for r in fit["trace"][k])
    for k in ("B0", "C0"):
        assert all(set(r["loss"]) == {"measured"} for r in fit["trace"][k])
