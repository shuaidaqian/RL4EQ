"""将完整统计按同一方向渲染，避免手填分母、误码差和方向。"""
from eme_ratecheck.analysis import OUT, PLAN, analyze, check, read


def table(header, rows):
    lines = [header, ["---"]+["---:"]*(len(header)-1), *rows]
    return "\n".join("| "+" | ".join(map(str, line))+" |" for line in lines)


def report(stats):
    parts = ["# 第六轮逐位对照", "以下差值均为前者错误数减后者错误数。负值表示前者少错。"
             "纠正为后者错而前者对，引入为前者错而后者对。逐文件等权为各文件 BER 差均值乘一百万。"
             "留一范围为分别去掉每份文件后的净错误差极值，只有一份文件时省略。"]
    p = read(PLAN)
    for r in ["40", "20", "10", "all"]:
        x = stats[r+"/all"]
        title = r+" 千符号每秒" if r != "all" else "三种速率合计，仅核账"
        parts.extend(["## "+title, f"{x['files']} 份有效文件，{x['slots']} 段，{x['bits']:,} 位。"])
        parts.append(table(["接收方法", "错误数", "BER", "与 A 错误差"],
                           [[k, f"{e:,}", f"{e*100/x['bits']:.6f}%", f"{e-x['errors']['A']:+,}"]
                            for k, e in x["errors"].items()]))
        def paired():
            for name, q in x["contrasts"].items():
                a = q["leave_one_range"]
                yield [name, q["corrected"], q["introduced"], f"{q['delta']:+}",
                       f"{q['equal_file_delta']*1.e6:+.2f}", f"{q['wins']}/{q['ties']}/{q['losses']}",
                       " 至 ".join(f"{v:+}" for v in a) if a else "—"]
        parts.append(table(["对照", "纠正", "引入", "错误差", "文件等权差/百万位", "胜/平/负",
                            "去掉任一文件"], paired()))
        contrasts = ["C-A", "C-B", "C-F", "C-CR", "CM-A", "A-RA", "C-RC", "RC-RA"]
        def split():
            for label, name in (("all", "全部"), ("complete", "仅完整"), ("first", "首段"),
                                ("later", "后续"), ("exclude_old_dev", "剔除历史开发文件"),
                                ("early", f"前 {p['first_frames']} 帧"),
                                ("late", f"第 {p['late_from']} 帧起")):
                y = stats.get(r+"/"+label)
                if y is not None:
                    yield [name, y["files"], y["slots"], y["bits"],
                           *[f"{y['contrasts'][k]['delta']:+}" for k in contrasts]]
        parts.append(table(["范围", "文件", "段", "位数", *contrasts], split()))
        if r == "all":
            continue
        def records():
            for t, f in x["by_file"].items():
                e = f["errors"]
                yield [t.replace("_", ":"), f["slots"], f["bits"], e["A"], e["C"],
                       *[f"{e[a]-e[b]:+}" for a, b in (k.split("-") for k in contrasts)]]
        parts.append(table(["文件标记", "段", "位数", "A", "C", *contrasts], records()))
    return "\n\n".join(parts)+"\n"


if __name__ == "__main__":
    stats = analyze()
    check(stats == read(OUT/"stats.json"), "归档复算不一致")
    (OUT/"tables.md").write_text(report(stats), encoding="utf8", newline="\n")
