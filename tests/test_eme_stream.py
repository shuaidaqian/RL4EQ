"""接收端读参考的范围和配对归档约束。"""
import numpy as np
import pytest

from eme_moments.experiment import DTYPE
from eme_stream.replay import FRAME, HEADER, LAYOUT, PLAN, SPS, capture, read, summarize


def test_capture_reads_only_224_positions():
    seen = []

    class Reference:
        def __getitem__(self, request):
            indices, channel = request
            assert channel == 1
            np.testing.assert_array_equal(indices, SPS * (HEADER + len(seen)*FRAME + LAYOUT.pilots))
            seen.append(indices)
            return np.full(len(indices), 32767)

    class Front:
        frames = 3
        tx = Reference()
        weights = {"both": np.array([.3, .7])}
        scale = {"both": 2.}
        noise = {"both": .4}

        def block(self, t, size):
            assert t == HEADER + len(seen)*FRAME and size == FRAME
            return np.ones((size, 2), complex)

    y, k, hashes = capture(Front())
    assert len(seen) == 3
    assert k.shape == (3, 224) and np.all(k == 1.)
    assert y.shape == (3, FRAME) and np.allclose(y, .5)
    assert hashes["noise"] == .4


def test_summary_detects_first_frame_contamination_and_export_mismatch():
    p = read(PLAN)
    names = list(p["arms"])
    d = np.zeros((len(names), 250), DTYPE)
    for row, option in zip(d, p["arms"].values(), strict=True):
        row["beta"] = option.get("strength", .5)
        row["errors"] = 1
    assert [a["frames"] for a in summarize(p, d)["geometry"]["windows"]] == [245, 5]
    for key, pattern in (("online", "首帧"), ("matched", "判决")):
        tmp = d.copy()
        a = tmp[names.index(key), 0]
        a["arm_only"] = a["ref_only"] = 1
        with pytest.raises(ArithmeticError, match=pattern):
            summarize(p, tmp)
