"""已用实发上的两路历史必须始终在同一批文件、同一位上比较。"""
from eme_historycheck.analysis import analyze, OUT, read


def test_stockert_history():
    a = analyze("real")
    assert a == read(OUT/"real.stats.json")
    r = a["all"]["all"]
    assert r["bits"] == 1512192 and r["errors"]["joint"]["C"] == 83983
    assert r["errors"]["anchor"]["C"] == 139429
    d = r["changes"]
    assert d["G_C"]["net"] == 55446
    assert d["joint_A_C"]["net"] == 998 and d["anchor_A_C"]["net"] == -296
    assert d["I_A_C"]["by_segment"] == [60, 43, 115, 14, 107, 955]
    assert d["I_A_C"]["net"] == d["I_A_F"]["net"]+d["I_F_C"]["net"] == 1294
    assert a["all"]["short"]["changes"]["I_A_C"]["net"] == 339
    assert a["all"]["later"]["changes"]["I_A_C"]["net"] == 678
