"""六段原始回放的相同时间对照和频率响应，重复波形只作描述。"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_switch_real01"
NAMES = ["原双系数","频率重选","旧端点","原两步","重选两步","重选完整合并"]


def pack(values):
    return " | ".join(f"{v*100:.5f}" for v in values)


def report(s):
    rows,events = s["rows"],s["events"]
    def subset(group):
        a = np.array([v["natural"] for v in group])
        b = np.array([v["active"] for v in group])
        c = np.array([v["late_natural"] for v in group])
        d = np.array([v["late_active"] for v in group])
        return (a.mean(0)/(15*768),b.mean(0)/(15*768),(d-c).mean(0)/(16*768))
    natural = np.array([r["natural"] for r in rows.values()])
    bits = np.array([r["frames"] for r in rows.values()])*768
    md = ["# 实录原样回放与往返频移干预的分组统计","",
          "BER 为百分数，差值为百分点。频率重选指在重选分量中保留散射相关并允许帧界两侧频率不同。","",
          "## 原始实录","",
          "| UTC | "+" | ".join(NAMES)+" |","|---|"+"---:|"*6]
    for name,e,n in zip(rows,natural,bits,strict=True):
        md.append(f'| {name.replace("_",":")} | {pack(e/n)} |')
    md.extend([f"| 按位 | {pack(natural.sum(0)/bits.sum())} |",
               f"| 按段 | {pack((natural/bits[:,None]).mean(0))} |","",
               "## 事件后同刻配对","",
               "首个完整受扰帧起计前 15 帧和第 33 至 48 帧。跨越阶跃的混合帧不计入。额外 BER 以同一接收机的自然录波为参照，低于零表示该窗受扰后误码更少。","",
               "| 版本 | 前段自然 | 前段受扰 | 前段额外 | 后段额外 | 频差响应 P50 / P95（帧） | 48 帧右删失 |",
               "|---|---:|---:|---:|---:|---:|---:|"])
    a,b,d = subset(events)
    for j,label in enumerate(NAMES):
        values = [v["response"][j] for v in events]
        def quantile(q):
            k = sorted(i for i in values if i>=0)
            idx = int(np.ceil(q*len(values)))-1
            return k[idx] if idx<len(k) else "未达"
        md.append(f"| {label} | {a[j]*100:.5f} | {b[j]*100:.5f} | {(b[j]-a[j])*100:+.5f} | "
                  f"{d[j]*100:+.5f} | {quantile(.5)} / {quantile(.95)} | {values.count(-1)} |")
    md.extend(["","## 不同大小、开关方向及录波的前 15 帧受扰 BER","",
               "按事件等权，开启包含从零频移到正、负两种方向。撤回仅长录波发生。每一分组维度单独统计，同一事件可在不同维度各出现一次。","",
               "| 分组 | 次数 | "+" | ".join(NAMES)+" |","|---|---:|"+"---:|"*6])
    groups = [(f"{n} Hz",[v for v in events if abs(v["shift"])==n]) for n in (3,7,11)]
    groups += [(label,[v for v in events if v["on"]==flag]) for label,flag in (("开启",True),("撤回",False))]
    groups += [(name.replace("_",":"),[v for v in events if v["record"]==name]) for name in rows]
    for label,items in groups:
        md.append(f"| {label} | {len(items)} | {pack(subset(items)[1])} |")
    (OUT/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")
    print("自然",natural.sum(0).tolist())
    print("受扰",np.round(b*100,5))
    print("合并判决差异",np.sum([r["native_diff"] for r in rows.values()]))


if __name__=="__main__":
    report(json.loads((OUT/"summary.json").read_text(encoding="utf8")))
