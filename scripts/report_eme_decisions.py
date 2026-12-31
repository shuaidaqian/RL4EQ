"""从第八、九轮封存统计生成分档、分日及预设方向表。按前者错误数减去后者。"""
import argparse
from eme_abc.common import ROOT, read
from scripts.report_eme_abc06 import table


def net(value):
    return f"{value:+,}" if value else "0"


def direction(rows, tests, site):
    for a, b in tests:
        k = a+"_"+b
        v = rows["all"]["changes"][k]
        t = rows["tests"][k]
        days = [x["changes"][k]["net"] for x in rows["days"].values()]
        yield [a+" → "+b, net(v["net"]), f"{v['per_million']:+.1f}",
               f"{v['wins']}/{v['ties']}/{v['losses']}", v["corrected"], v["introduced"],
               net(min(days)), net(t["extra"]) if site == "wsrt" else "—",
               f"{t['holm']:.5g}", "通过" if t["supported"] else "未过"]


def report(index):
    exp = f"eme_abc{index:02d}"
    d = read(ROOT/"docs/results"/exp/"stats.json")
    p = read(ROOT/"docs/protocols"/(exp+".json"))
    routes = (["A_C", "A_TC", "C_TC", "GC_TC", "TB_TC", "TF_TC", "TF_TCR", "TCR_TC"]
              if index == 8 else
              ["A_C", "A_TC", "F_CR", "CRI_CR", "TF_TCR", "TCRI_TCR", "CI_C", "TCI_TC",
               "TB_TC", "TCR_TC", "TC0_TC"])
    result = [f"# 第{index}轮逐项对照", "每一项按箭头前者的错误数减去后者的错误数。正数表示后者少错。"
              "频率、信道跟踪及跨帧历史始终相同，所有组使用完全相同的计分位。"
              "四个主档共同计一票，平局不胜。两站分别对预设方向进行 Holm 校正。"
              "最弱日指该方向各日期合计净少错中最小的一日。WSRT 额外要求独有七个时刻合计少错。"]
    if index == 9:
        result.append("I 后缀为同深度恒等激活。所有新网络重新成对初始化，跨轮只比较各自同一波形内的变化。")
    result.append("T 前缀表示用训练日标签拟合非负软判决组合。无 T 的单路正缩放保持原来的硬判决。"
                  "每个站点的主档合并总量只统计 0、5、10、15 dB。实发没有人为噪声档位。")
    for g, text in (("stockert", "Stockert 五日回放"), ("wsrt", "WSRT 两日回放"),
                    ("real", "Stockert 六次实发")):
        a = d[g]
        x = a["all"]
        result.extend(["## "+text, f"{len(x['ids'])} 段，每方法 {x['bits']:,} 位。"])
        header = ["方法", "错误数", "BER", "对 A 净减", "每百万位净减"]
        if index == 8:
            header.append("每位交叉熵（自然对数）")
        results = []
        for name, count in x["errors"].items():
            v = x["errors"]["A"]-count
            row = [name, f"{count:,}", f"{100*count/x['bits']:.6f}%", net(v), f"{v*1.e6/x['bits']:+.2f}"]
            if index == 8:
                row.append(f"{x['nll'][name]:.8f}")
            results.append(row)
        result.append(table(header, results))
        if g != "real":
            result.append(table(["预设方向", "净减", "每百万位", "胜/平/负", "纠正", "引入", "最弱日",
                                 "独有时刻", "校正后 p", "站内"], direction(a, p["tests"], g)))
        chosen = [("全部", x), ("前五帧", a["early"]), ("后半", a["late"])]
        if "last" in a:
            chosen.append(("末五帧", a["last"]))
        if g == "real":
            chosen.extend([("去最长段", a["short"]), ("最长段", a["longest"])])
        else:
            chosen.extend((str(n)+" dB", a[str(n)]) for n in p["snr"])
            chosen.append(("10 与 15 dB", a["high"]))
            if "boundary" in a:
                chosen.append(("过渡三档", a["boundary"]))
            chosen.extend(a["days"].items())
            if g == "wsrt":
                chosen.extend([("同发九段", a["shared"]), ("独有七段", a["extra"])])
        labels = [k.replace("_", "→") for k in routes]
        result.append(table(["范围", "计分位", *labels], [
            [title, f"{v['bits']:,}", *[net(v["changes"][k]["net"]) for k in routes]]
            for title, v in chosen]))
        result.append(table(["时段", *labels], [[key, *[net(x["changes"][k]["per_track"][i])
                                                       for k in routes]]
                                                for i, key in enumerate(x["ids"])]))
    return "\n\n".join(result)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=(8, 9))
    num = parser.parse_args().index
    dest = ROOT/f"docs/results/eme_abc{num:02d}/tables.md"
    dest.write_text(report(num), encoding="utf8", newline="\n")
