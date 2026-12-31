"""用配对计数重建第七轮各个时间窗、分档、逐段和逐位统计。"""
from eme_historycheck.common import OUT, PLAN, check, read
from scripts.report_eme_abc06 import table

KEYS = ("G_A", "G_C", "joint_A_C", "anchor_A_C", "I_A_C", "I_A_F",
        "I_F_C", "joint_B_C", "joint_F_C", "joint_CR_C")
HEAD = ["A 历史", "C 历史", "持续 A→C", "预测 A→C", "交互 A→C", "交互 A→F",
        "交互 F→C", "持续 B→C", "持续 F→C", "持续 CR→C"]


def signed(n):
    return f"{n:+,}" if n else "0"


def brief(t):
    return [signed(t["changes"][k]["net"]) for k in KEYS]


def comparisons(t):
    for key, d in t["changes"].items():
        directions = key.split("_")
        label = {"joint": "持续", "anchor": "预测", "I": "交互", "G": "历史"}[directions[0]]
        pair = "→".join(directions[1:])
        omit = " 至 ".join(signed(a) for a in d["leave_range"]) or "—"
        rel = d.get("relative")
        yield [label+" "+pair, d.get("corrected", "—"), d.get("introduced", "—"),
               signed(d["net"]), f"{d['per_million']:+.2f}", "—" if rel is None else f"{100*rel:+.4f}%",
               f"{d['wins']}/{d['ties']}/{d['losses']}", omit]


def sections(title, d, arms):
    t = d["all"]
    rows = []
    for a in arms:
        j, p = (t["errors"][s][a] for s in ("joint", "anchor"))
        rows.append([a, f"{j:,}", f"{100*j/t['bits']:.6f}%", f"{p:,}", f"{100*p/t['bits']:.6f}%",
                     signed(p-j)])
    yield "## "+title
    yield table(["方法", "持续错误", "持续 BER", "预测错误", "预测 BER", "历史收益"], rows)
    yield table(["范围", "位数", *HEAD], [[name, f"{v['bits']:,}", *brief(v)] for name, v in d.items()
                                         if name != "trends"])
    yield table(["标记", *HEAD], [[k, *[signed(t["changes"][a]["by_segment"][i]) for a in KEYS]]
                                 for i, k in enumerate(t["names"])])
    yield table(["全程对照", "纠正", "引入", "净减", "每百万位", "相对降幅", "段胜/平/负",
                 "去掉一段的净减范围"], comparisons(t))
    if "trends" in d:
        def changes():
            for a, entry in d["trends"].items():
                cols = []
                for metric in ("late", "growth", "natural", "minimum"):
                    v = entry[metric]
                    cols.extend([f"{v['mean']*1.e6:+.1f}", f"{v['wins']}/{v['ties']}"])
                yield [a, *cols]
        yield table(["方法", "后半", "胜/平", "增长", "胜/平", "自身变化", "胜/平",
                     "最小收益", "胜/平"], changes())


def report():
    p = read(PLAN)
    real, long = (read(OUT/(g+".stats.json")) for g in ("real", "long"))
    out = ["# 50 千符号每秒交叉对照明细",
           "以下收益均以少错为正。历史列为同一方法的预测错误数减去持续错误数。A→C 等列为前者减后者。"
           "交互为持续路径的校正收益减预测路径的校正收益，也是后一方法的历史收益减前一方法的历史收益。"
           "交互是两组配对增量之差，无单独的纠正或引入位。去掉一段的范围用于检查单条记录的影响。",
           "all 为全程，start 为前五帧，emerge 为第三至第五帧，later 为后半程向下取整。"
           "short 为去掉最长录波，longest 为最长录波本身。block01 至 block10 为依次十个千帧窗。"
           "实发无真实信噪比标签。各档合计后仍按七条轨迹计票。",
           "各档末表将 BER 差乘一百万。后半为后五千帧历史收益。增长为后半历史收益减第三至第五帧历史收益。"
           "自身变化为持续前五帧 BER 减持续后半 BER。最小收益为每条轨迹十个千帧历史收益的最小值再取平均。"
           "胜表示严格大于零。"]
    out.extend(sections("六次原始实发", real["all"], p["arms"]))
    for level, d in long.items():
        title = "万帧四档合并" if level == "all" else "万帧 "+level+" dB"
        check(sum(t["bits"] for k, t in d.items() if k.startswith("block")) == d["all"]["bits"],
              "千帧计分量不符")
        out.extend(sections(title, d, p["arms"]))
    return "\n\n".join(out)+"\n"


if __name__ == "__main__":
    (OUT/"tables.md").write_text(report(), encoding="utf8", newline="\n")
