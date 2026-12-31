"""逐位复算两条历史下的六个读出，检查按档、按窗和按段聚合的一致性。"""
import numpy as np

from eme_historycheck.analysis import analyze, OUT, read, paired
from scripts.report_eme_abc07 import report


def test_windows_and_rates():
    s = analyze("long")
    assert s == read(OUT/"long.stats.json")
    assert report() == (OUT/"tables.md").read_text(encoding="utf8")
    d = s["all"]
    assert d["all"]["bits"] == 215040000 and d["later"]["bits"] == 107520000
    c = d["all"]["changes"]
    assert (c["joint_A_C"]["net"], c["anchor_A_C"]["net"]) == (58026, -54945)
    assert c["I_A_C"]["net"] == 112971 and c["I_A_F"]["net"] == 99560
    assert c["G_C"]["net"] == 3259745 and c["G_A"]["net"] == 3146774
    assert c["joint_F_C"]["net"] == 4156 and c["joint_CR_C"]["net"] == -4699
    assert [s[b]["all"]["changes"]["joint_A_C"]["net"] for b in ("0", "5", "10", "15")] == [
        34565, 29611, -5137, -1013]
    assert [d["trends"]["C"][metric]["wins"] for metric in (
        "late", "growth", "natural", "minimum")] == [7, 7, 3, 7]
    for name, t in d.items():
        if name == "trends":
            continue
        for k, diff in t["changes"].items():
            assert diff["net"] == sum(s[b][name]["changes"][k]["net"] for b in ("0", "5", "10", "15"))
    for x in s.values():
        blocks = [x[f"block{i:02d}"]["changes"] for i in range(1, 11)]
        for label, q in (("all", blocks), ("later", blocks[5:])):
            for k, diff in x[label]["changes"].items():
                assert diff["net"] == sum(t[k]["net"] for t in q)
    assert all(d[f"block{i:02d}"]["changes"]["joint_A_C"]["net"] > 0 and
               d[f"block{i:02d}"]["changes"]["anchor_A_C"]["net"] < 0 for i in range(1, 11))


def test_independent_bit_count_and_trend():
    stats = read(OUT/"long.stats.json")["all"]
    for j, k in enumerate(stats["all"]["names"]):
        full, anchor = paired("long", k)
        assert np.array_equal(full[:, :, :2], anchor[:, :, :2])
        a, c, pa, pc = (np.unpackbits(z[:, i], axis=-1).sum(-1, dtype=np.int64)
                        for z in (full, anchor) for i in (0, 2))
        assert int((a-c-pa+pc).sum()) == stats["all"]["changes"]["I_A_C"]["by_segment"][j]
        gap = (pc-c)/768.
        row = stats["trends"]["C"]
        assert np.isclose(row["growth"]["segments"][j], gap[:, 5000:].mean()-gap[:, 2:5].mean())
        assert np.isclose(row["minimum"]["segments"][j], gap.reshape(4, 10, 1000).mean((0, 2)).min())
        assert np.isclose(row["natural"]["segments"][j],
                          (c[:, :5].mean()-c[:, 5000:].mean())/768.)
