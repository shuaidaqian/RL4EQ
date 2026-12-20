"""从单帧墙钟记录独立重算排队延迟。"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from eme_stream import benchmark as b
from eme_stream.replay import ROOT, manifest, read


def test_stream_timing():
    folder = ROOT / "docs/results/eme_stream_bench01"
    run = read(folder / "run.json")
    assert run["inputs"] == manifest()
    assert run["benchmark"] == sha256(Path(b.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    info = read(folder / "summary.json")
    assert len(info) == 7
    for name, group in info.items():
        trials = read(folder / f"{name}.json")
        assert len(trials) == 3 and len({t["decisions"] for t in trials}) == 1
        for trial, expected in zip(trials, group["trials"], strict=True):
            computed = b.summarize(trial["times"], group["rate"])
            assert computed.keys() == expected.keys()
            np.testing.assert_allclose(list(computed.values()), list(expected.values()), rtol=1e-12)
            assert trial["maximum_residual"] <= 1.05e-5
            assert 0 <= computed["over"] <= computed["missed"] <= computed["frames"]
