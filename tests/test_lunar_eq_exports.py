"""重读实际离线参数与开发波形的逐帧一致性记录。"""
from hashlib import sha256
from pathlib import Path

from eme_moments.experiment import read
from lunar_eq import Fitted
from scripts.verify_lunar_eq import inputs


def test_export_archive():
    root = Path(__file__).resolve().parents[1]
    out = root/"docs/results/eme_export_dev01"
    assert read(out/"run.json")["inputs"]==inputs()
    original = read(out.parent/"eme_geometry_dev01/summary.json")
    sessions = read(out/"summary.json")
    assert sum(row["bits"] for row in sessions)==362496
    for ref,rec in zip(original,sessions,strict=True):
        assert rec["session"]==ref["session"] and rec["bits"]==ref["bits"]
        assert rec["errors"]==ref["errors"][2]
        path = out/f"r{rec['rate']}.npz"
        assert sha256(path.read_bytes()).hexdigest()==rec["model"]
        params = Fitted.load(path)
        assert (params.rate,params.rank,params.span_hz)==(ref["rate"],ref["rank"],ref["width"])
        data = read(out/f"{rec['session']}.json")
        assert [q["frame"] for q in data]==list(range(rec["bits"]//768))
        for k in ("errors","py_flips","native_flips"):
            assert sum(q[k] for q in data)==rec[k]
        assert rec["max_diff"]==max(max(row["py_diff"],row["native_diff"]) for row in data)
        assert max(row["residual"] for row in data)<=1.05e-5
        assert max(row["hz_diff"] for row in data)<1e-7
