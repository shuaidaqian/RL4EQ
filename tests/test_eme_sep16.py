"""外部图的来源、坐标、存档和训练数据分离。"""
import json

import numpy as np

from eme_sep16.extract import SEAL, SPEC, align
from measured_eme.observations import DATA, digest


def test_observation_sources_and_marginals():
    spec = json.loads(SPEC.read_text(encoding="utf8"))
    seal = json.loads(SEAL.read_text(encoding="utf8"))
    training = json.loads((DATA/"sources.json").read_text(encoding="utf8"))["camras"]
    assert set(spec["files"])==set(seal)
    assert not set(spec["files"].values()) & {x["name"] for x in training}
    report = json.loads((SEAL.parent/"summary.json").read_text(encoding="utf8"))
    archive = SEAL.parent/"profiles.npz"
    assert digest(archive)==report["profiles_sha256"]
    with np.load(archive) as maps:
        assert len(maps.files)==12
        for name, item in report["observations"].items():
            assert item["date"]==spec["date"] and item["row_shift"]==0
            for key, stat in item["maps"].items():
                station, rate, _ = key.split("_")
                rate = int(rate)
                w = maps[key]
                assert station==name and w.shape==(round(11.6*rate)+1, 65)
                assert np.isclose(w.sum(), 1.) and w.min()>=0
                assert np.searchsorted(w.sum(1).cumsum(), .9)/rate==stat["delay90_ms"]


def test_optional_alignment_is_circular():
    a = np.ones((300, 4))
    a[290] *= 5
    b, info = align(a, dict(CRVAL2=-15., CDELT2=.1, CRPIX2=1))
    assert np.argmax(b.mean(1))==46 and info["row_shift"]==-244
    assert np.array_equal(np.roll(b, -info["row_shift"], axis=0), a)
