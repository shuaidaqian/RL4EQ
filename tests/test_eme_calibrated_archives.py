"""不需要私有大文件，独立复核开发、校准和预留档案的一致性。"""
from math import comb
from pathlib import Path

import numpy as np

from eme_learned.calibrate import archive, applied, learn, index, PLAN as TRAIN
from eme_moments.experiment import validate
from eme_validation.run import PLAN, RULE, LOCK, FOLDER, digest, read
from eme_validation.analysis import analyze, labels
from scripts.summarize_eme_prior import MODELS, joint, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"


def test_heldout_rebuild_and_exact_tests():
    plan = read(PLAN)
    report = read(FOLDER / "summary.json")
    assert analyze(FOLDER, plan) == report
    assert report["bits_per_arm"] == 12*2*4*1000*768
    assert report["arms"]["calibrated"]["errors"] == 3960974
    assert [k for k, v in report["comparisons"].items() if v["supported"]] == ["history", "edge", "algorithm"]
    for v in report["comparisons"].values():
        p = sum(comb(12, j) for j in range(v["wins"], 13))/4096
        assert p == v["bound"] and v["holm"] >= p
        assert np.isclose(np.mean(list(v["days"].values())), v["mean"])


def test_preserved_seals_and_paired_counts():
    plan, rule = read(PLAN), read(RULE)
    bank = read(FOLDER / "bank.json")
    assert read(FOLDER / "run.json")["inputs"] == read(LOCK)
    before = read(RESULTS / "eme_calibrated_real01/run.json")
    assert dict(before["plan"], seeds=plan["seeds"]) == plan
    changes = [k for k, v in before["inputs"].items() if read(LOCK)[k] != v]
    assert changes == ["docs/protocols/eme_validation01.json"]
    assert len({r["sha256"] for r in bank.values()}) == 24
    assert set(map(int, bank)) == set(plan["seeds"])
    assert set(before["plan"]["seeds"]).isdisjoint(plan["seeds"])
    names = labels(plan)
    errors = np.zeros((4, len(names)), dtype=np.int64)
    for stamp, record in read(FOLDER / "audit.json").items():
        assert record["lock"] == digest(LOCK)
        path = FOLDER / (stamp.replace("-", "").replace(":", "")+".npz")
        with np.load(path, allow_pickle=False) as data:
            a = data["natural"]
            errors += a["errors"].sum((0, -1))
            for j in ("local", "slow", "post"):
                assert np.max(a[:, :, names.index(j), 0]["ref_only"]) == 0
                assert np.max(a[:, :, names.index(j), 0]["arm_only"]) == 0
            for j, ref in enumerate(plan["shock"]):
                for f in ("errors", "hz", "first"):
                    np.testing.assert_array_equal(a[:, :, names.index(ref), :499][f],
                                                  data["shock"][:, :, j, :499][f])
            for j, trial in enumerate(record["trials"]):
                assert bank[str(trial["seed"])]["stamp"] == stamp
                assert trial["delta"] == plan["delta_hz"][j]
                for i, condition in enumerate(trial["snrs"]):
                    idx = index(condition["noise"], rule["centers"])
                    assert np.all(data["extra"][j, i, 0, :, 0] == rule["alpha"][idx])
    report = read(FOLDER / "summary.json")
    for j, name in enumerate(names):
        assert errors[:, j].sum() == report["arms"][name]["errors"]
        np.testing.assert_allclose(100*errors[:, j]/18432000, report["arms"][name]["snrs"])


def test_training_and_real_counts():
    cfg = read(TRAIN)
    source = read(ROOT / "docs/protocols/eme_confidence_train01.json")
    e, n, d = archive(cfg, RESULTS / cfg["sweep"])
    rule, scores = learn(cfg, source, e, n, d)
    assert rule == read(RULE)
    assert scores == read(RULE.with_name("results.json"))
    assert np.sum(applied(e, n, rule, cfg["alpha_grid"])[8:], axis=(0, 1)).tolist() == [95121, 95725]
    real = RESULTS / "eme_calibrated_real01"
    rows = read(real / "summary.json")
    for stamp, r in rows.items():
        path = real / (stamp+".npz")
        assert digest(path) == r["sha256"]
        with np.load(path, allow_pickle=False) as obj:
            a = obj["data"]
            validate(a)
            assert a["errors"].sum(-1).tolist() == r["errors"]
            assert a.shape == (12, r["frames"])
    assert np.sum([r["errors"] for r in rows.values()], axis=0)[:2].tolist() == [92570, 96507]


def test_diagnostic_and_prior_controls():
    for name, (arms, frames) in zip(MODELS, joint(), strict=True):
        assert stats(arms, frames) == read(RESULTS / name / "paired.json")
    folder = RESULTS / "eme_confidence_diag01"
    values = []
    for row in read(folder / "summary.json").values():
        p = folder / (str(row["seed"])+".npz")
        assert digest(p) == row["sha256"]
        with np.load(p, allow_pickle=False) as f:
            m = f["gram"][:, 0, 0].real
            values.append(np.stack([m[:, 2, 2]+m[:, 3, 3]-2*m[:, 2, 3], f["power"][:, 0, 0, 0]]))
    err, variance = np.sum(values, axis=0)
    np.testing.assert_allclose(err/variance, [8.38, 2.14, 1.28, 1.14], atol=.006)
