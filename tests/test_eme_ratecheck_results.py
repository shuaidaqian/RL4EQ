"""检查每个分区和每一项跨帧对照，防止合并不完整发射与重复文件时错用分母。"""
from eme_ratecheck.analysis import OUT, analyze, read
from scripts.report_eme_abc06 import report


def test_reanalysis():
    s = analyze()
    assert s == read(OUT/"stats.json")
    assert report(s) == (OUT/"tables.md").read_text(encoding="utf8")
    rows = read(OUT/"summary.json")["rows"]
    assert len(rows) == 31 and rows["21_36_54_00"]["status"] == "failed"
    assert sum(r["status"] == "captured" for r in rows.values()) == 30
    for rate, files, slots, frames in [("10", 11, 22, 470), ("20", 1, 1, 47),
                                      ("40", 4, 7, 672), ("all", 16, 30, 1189)]:
        x = s[rate+"/all"]
        assert (x["files"], x["slots"], x["bits"]) == (files, slots, frames*768)
        for key in ("C-RC", "A-RA"):
            assert x["contrasts"][key]["wins"] == files
        for name, errors in x["errors"].items():
            assert errors == s[rate+"/first"]["errors"][name] + (
                0 if rate == "20" else s[rate+"/later"]["errors"][name])
    assert s["all/complete"]["slots"] == 27 and s["all/exclude_old_dev"]["files"] == 13
    total = s["all/all"]
    for arm, errors in total["errors"].items():
        assert sum(s[r+"/all"]["errors"][arm] for r in ("10", "20", "40")) == errors
    d = total["contrasts"]["C-A"]
    assert (d["corrected"], d["introduced"], d["delta"]) == (1171, 1139, -32)
    assert d["leave_one_range"] == [-88, 13]
    assert total["contrasts"]["C-RC"]["delta"] == -9906
    assert total["contrasts"]["C-CR"]["delta"] == 31
