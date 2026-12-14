"""月面实测统计及接收机边界。"""
import json

import numpy as np

from measured_eme.observations import DATA


def test_training_sources_disjoint():
    src = json.loads((DATA / "sources.json").read_text(encoding="utf8"))["camras"]
    dates = lambda role: {row["name"].split("2025_")[1][:5] for row in src if row["role"] == role}
    assert dates("train") and dates("development")
    assert not dates("train") & dates("development")
    with np.load(DATA / "maps.npz") as maps:
        for q in (1, 2):
            train = []
            for row in src:
                w = maps[f"{row['id']}_q{q}"]
                assert w.shape == (117, 65) and np.all(w >= 0)
                assert np.isclose(w.sum(), 1)
                if row["role"] == "train":
                    train.append(w)
            np.testing.assert_allclose(maps[f"train_q{q}"], np.mean(train, axis=0))
