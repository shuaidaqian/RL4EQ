"""从逐帧数据独立检查训练分组、配对控制与真实 BPSK 同波形对照。"""
import numpy as np

from eme_transition import train, benchmark as dev, real
from eme_transition.train import digest, read, validate


def load_rows(folder, rows, shape):
    bank = read(folder/"bank.json")["rows"]
    assert set(bank) == set(rows)
    logs, noise = [], []
    for stem, row in sorted(rows.items()):
        path = folder/(stem+".npz")
        assert digest(path) == row["sha256"]
        with np.load(path, allow_pickle=False) as f:
            a = f["data"]
            assert a.shape == shape
            validate(a)
            assert np.array_equal(a["errors"].sum(-1), row["errors"])
            assert np.isfinite(f["noise"]).all() and np.all(f["noise"] > 0)
            logs.append(a)
            noise.append(f["noise"])
    return np.stack(logs), np.stack(noise)


def test_train_archive():
    plan = read(train.PLAN)
    summary = read(train.OUT/"summary.json")
    data, n = load_rows(train.OUT, summary["rows"], (4, 8, 192))
    assert data.shape[0] == 11
    assert train.select(plan, data["errors"].sum(-1), n, read(train.RULE)) == summary["policy"]
    assert [v["seed"] for _,v in sorted(read(train.OUT/"bank.json")["rows"].items())] == plan["seeds"]


def test_five_days():
    plan = read(dev.PLAN)
    rows = read(dev.OUT/"summary.json")
    assert len(rows) == 21 and len({t[:8] for t in rows}) == 5
    assert not any(t.startswith("20250910") for t in rows)
    data, noise = load_rows(dev.OUT, rows, (4, 8, 1000))
    policy = read(dev.POLICY)["policy"]
    for i, signal in enumerate(noise):
        for j, n in enumerate(signal):
            a = data[i, j]
            for name in ("arm_only", "ref_only"):
                assert not a[name][[0, 1, 2, 3, 7], 0].any()
            for k, (kind, method) in enumerate(plan["arms"]):
                beta = dev.options(method, kind, n, policy)
                assert np.all(a["beta"][k] == (.5 if beta is None else beta))
            if a["beta"][0, 0] == .5:
                assert np.array_equal(a[0], a[3])
                assert np.array_equal(a[1], a[2])
            if a["beta"][4, 0] == a["beta"][5, 0]:
                assert np.array_equal(a[4], a[5])
    assert np.array_equal(data["errors"].sum((0, 1, 3)),
                          [3321753, 3521881, 3626222, 3413887, 3510834, 3499453, 3460375, 4418126])


def test_real_development():
    rows = read(real.OUT/"summary.json")
    before = read(real.OLD/"summary.json")
    assert set(rows) == set(before) and len(rows) == 6
    assert read(real.OUT/"run.json")["arms"] == read(dev.PLAN)["arms"]
    for name, row in rows.items():
        path = real.OUT/(name+".npz")
        assert digest(path) == row["sha256"]
        for k in ("noise", "frames", "receive_hash", "pilot_hash"):
            assert before[name][k] == row[k]
        with np.load(path, allow_pickle=False) as f:
            a = f["data"]
            assert a.shape == (8, row["frames"])
            validate(a)
            real.check_original(name, before[name], a)
            assert np.array_equal(a["errors"].sum(1), row["errors"])
            for k in ("arm_only", "ref_only"):
                assert not a[k][[0, 1, 2, 3, 7], 0].any()
    assert sum(r["frames"] for r in rows.values()) == 1969
