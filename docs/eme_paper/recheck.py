"""只读复算对齐提纲中的描述性统计。仅用 Python 标准库，不读取原始波形。"""
import json
from math import isclose
from pathlib import Path
from statistics import fmean

DOCS = Path(__file__).resolve().parents[1]
DATA_BITS = 768


def load(path):
    return json.loads((DOCS / path).read_text(encoding="utf-8-sig"))


def archive(name):
    return load(f"results/eme_{name}01/summary.json")


def protocol(name):
    return load(f"protocols/eme_{name}01.json")


def verify(ok, reason):
    if not ok:
        raise ValueError(reason)


def matched():
    plan = protocol("integrated")
    agg = archive("integrated")
    verify(plan["arms"] == ["joint", "anchor", "fresh"], "持续组和对照组顺序已变")
    verify(plan["ages"] == [64, 24, 5] and len(agg["rows"]) == 76, "接收起点或段数已变")
    print("同一末三帧，单位为百分点。最后一列为百分数")
    print("SNR  持续组减少  冻结组增加  两组差距增长  冻结项占比")
    for i, snr in enumerate(plan["snrs"]):
        j5, a5, _ = agg["matched3"]["5"][i]
        j64, a64, _ = agg["matched3"]["64"][i]
        own, anchor = j5 - j64, a64 - a5
        growth = own + anchor
        recorded = agg["tests"][f"growth_{snr}"]["difference"]
        verify(isclose(growth, recorded, abs_tol=1e-12), "末三帧差值与原档不符")
        ratio = f"{100 * anchor / growth:.2f}%" if growth else "无定义"
        print(f"{snr:>3} {100*own:>11.6f} {100*anchor:>11.6f} {100*growth:>12.6f} {ratio:>10}")
    print("本项是均值恒等分解，不是独立效应估计。预设自身检验使用末五帧。")


def real():
    real_arms = protocol("integrated")["arms"]
    prior_arms = protocol("projection")["arms"]
    paths = archive("projection_real")
    stream = archive("integrated_real")
    rows = stream["rows"]
    verify(rows.keys() == paths.keys() and len(rows) == 6, "实录对应关系变化")
    counts, bits = {}, {}
    for key, row in rows.items():
        old = paths[key]
        verify(row["frames"] == old["frames"], "帧数不一致")
        bits[key] = DATA_BITS * row["frames"]
        errors = dict(zip(real_arms, row["errors"], strict=True))
        prior = dict(zip(prior_arms, old["errors"], strict=True))
        verify(errors["joint"] == prior["PR"], "跨实验的主方法误码数不一致")
        counts[key] = errors | prior
    longest = max(bits, key=bits.get)
    all_keys = list(rows)
    short = [k for k in all_keys if k != longest]
    print(f"\n最长记录 {longest} 占 {100 * bits[longest]/sum(bits.values()):.3f}% 的数据位")
    keys = ["joint", "anchor", "fresh", "P0R", "UR", "E"]
    print("实录 BER（%）", *keys)
    for label, group, equal in [("全段按位", all_keys, False), ("六段等权", all_keys, True),
                                ("五短按位", short, False), ("仅最长段", [longest], False)]:
        n = sum(bits[k] for k in group)
        rates = [
            fmean(counts[k][a] / bits[k] for k in group) if equal
            else sum(counts[k][a] for k in group) / n for a in keys
        ]
        if group is all_keys and not equal:
            verify(n == stream["stats"]["bits"], "数据位总数与原档不符")
            for value, stored in zip(rates[:3], stream["stats"]["ber"], strict=True):
                verify(isclose(value, stored, abs_tol=1e-12), "实录 BER 与原档不符")
        print(label, *[f"{100*x:.5f}" for x in rates], f"（{n:,} 位）")
    for a in keys[1:]:
        diffs = {k: counts[k][a] - counts[k]["joint"] for k in all_keys}
        total = sum(diffs.values())
        short_sum = sum(diffs[k] for k in short)
        wins = sum(x > 0 for x in diffs.values())
        print(f"{a} 减主方法，共 {total:+,} 位，五短段 {short_sum:+,} 位，主方法少错 {wins}/6 段")


if __name__ == "__main__":
    matched()
    real()
