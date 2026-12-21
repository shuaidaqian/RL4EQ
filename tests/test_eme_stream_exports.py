"""检查导出文件的观测配置、逐帧数值复核与共同输入。"""
from pathlib import Path
import numpy as np

from eme_geometry.law import width
from eme_moments.experiment import digest, read
from lunar_stream import Model


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/results/eme_export_stream01"


def test_stream_exports_checked():
    records = read(ARCHIVE / "summary.json")
    sources = read(ROOT / "docs/protocols/eme_stockert_split01.json")["development"]
    assert set(records) == {"maps", "track", "q2"}
    for variant, report in records.items():
        path = ARCHIVE / (variant+".npz")
        assert digest(path) == report["sha256"]
        model = Model.load(path)
        assert (model.fitted.rate, model.fitted.span_hz) == (50, width("stockert_bpsk"))
        assert set(report["sessions"]) == set(sources)
        for name, row in report["sessions"].items():
            for k in ("receive_hash", "pilot_hash", "noise"):
                assert row[k] == records["maps"]["sessions"][name][k]
            frames = read(ARCHIVE / f"{variant}_{name}.json")
            assert row["frames"] == len(frames) == 102
            assert len(set(row["decisions"])) == 1
            assert row["differences"] == [0, 0]
            assert row["max_abs"][0] == 0. and row["max_abs"][1] < 1e-4
            assert 0. <= row["max_residual"] <= 1.05e-5
            assert np.max([f["residuals"] for f in frames]) == row["max_residual"]
            np.testing.assert_array_equal(row["max_abs"], np.max([f["max_abs"] for f in frames], axis=0))
            np.testing.assert_array_equal(row["differences"], np.sum([f["differences"] for f in frames], axis=0))
