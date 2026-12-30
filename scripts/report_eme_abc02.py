"""从已固定的逐位记录复算误码和复抽头均值损失。每段四个条件合并，绝不按位假设独立。"""
import numpy as np

from eme_neural.data import OUT, PLAN, check, read, write
from scripts.report_eme_abc import WINDOWS, render, summarize


def report():
    p = read(PLAN)
    check([[i+1,j] for i,j in WINDOWS]==p["window"],"核对帧窗")
    s = summarize(OUT,p)
    rows = read(OUT/"summary.json")["rows"]
    a = s["arms"]
    c = a.index("C")
    t, r = s["trace"], s["real"]
    metrics, flips, per = [], [], []
    for k in rows["trace"]:
        with np.load(OUT/"trace"/(k+".npz"), allow_pickle=False) as f:
            m = f["mse"]
            check(m.shape==(4,len(a),192) and np.isfinite(m).all() and np.min(m)>=0,
                  "复信道均值损失无效")
            metrics.append(m)
            # 同一错误掩码的异或恰为两个判决的异或。逐位变化和净误码差分开统计。
            w = f["wrong"]
            flips.append(np.unpackbits(w ^ w[:,c:c+1],axis=-1).sum((2,3),dtype=np.int64))
            per.append(np.unpackbits(w,axis=-1).sum((0,3),dtype=np.int64))
    mse = np.stack(metrics)
    rel = mse.mean(axis=(0,1,3))
    t["mse"] = dict(overall=rel.tolist(), relative=(1.-rel/rel[0]).tolist(),
                    by_snr=mse.mean(axis=(0,3)).tolist(),
                    windows={f"{i+1}-{j}":mse[:,:,:,i:j].mean(axis=(0,1,3)).tolist()
                             for i,j in WINDOWS})
    errors = np.array([v["errors"] for v in rows["trace"].values()], dtype=np.int64)
    net = errors-errors[:,:,c:c+1]
    diff = np.stack(flips)
    check((diff>=abs(net)).all() and ((diff+net)%2==0).all(), "判决变化无法还原")
    t["versus_C"] = {}
    delta = np.stack(per)
    for j,name in enumerate(a):
        gaps = net[:,:,j].sum(1)
        improve = mse[:,:,j,:].mean((1,2)) > mse[:,:,c,:].mean((1,2))
        t["versus_C"][name] = dict(
            fixed=int(((diff[:,:,j]+net[:,:,j])//2).sum()),
            introduced=int(((diff[:,:,j]-net[:,:,j])//2).sum()),
            mse_wins=int(improve.sum()), both=int((improve & (gaps>0)).sum()),
            ber_median=float(np.median(gaps)), ber_range=[int(gaps.min()),int(gaps.max())],
            leave_one_out_min=int(gaps.sum()-gaps.max()))
    # 另存按连续时间的错误数。未观测的区间不填充帧或虚构信息位。
    check(delta.sum((0,2)).tolist()==t["errors"], "帧汇总错误")
    t["frame_errors"]=delta.sum(0).tolist()
    pre=np.sum(list(r["prefixes"].values()),axis=0,dtype=np.int64)
    r["first_192"]=pre.tolist()
    r["after_192"]=(np.array(r["errors"],dtype=np.int64)-pre).tolist()
    return s


def tables(s):
    t, r, a = s["trace"], s["real"], s["arms"]
    m = t["mse"]
    out = [render(s).replace("# 同一在线均衡器的离线学习对照",
                            "# 逐帧复信道均值读出的离线学习对照").rstrip()]
    def line(name,values):
        out.append("| "+name+" | "+" | ".join(map(str,values))+" |")
    def header():
        line("统计量",a)
        out.append("|---"+"|---:"*len(a)+"|")
    out.extend(["","## 复轨迹的信道估计误差","",
                "对每帧 581 个抽头的复时间均值计算误差模方之和，再按帧平均。越小越好。真实 BPSK 没有复信道标签。",""])
    header()
    line("全程",[f"{v:.7f}" for v in m["overall"]])
    line("相对 A 降低",[f"{100*v:.3f}%" for v in m["relative"]])
    for db,x in zip((0,5,10,15),m["by_snr"],strict=True):
        line(f"{db} dB",[f"{v:.7f}" for v in x])
    for k,x in m["windows"].items():
        line(k+" 帧",[f"{v:.7f}" for v in x])
    out.extend(["","## 逐位诊断","",
                "同一载荷、同一噪声下改为 C 所纠正及新增的错误。最后三行为时段计数或时段错误数，均为补充描述。",""])
    header()
    for label,k in (("纠正","fixed"),("新增","introduced"),("信道误差降低的段数","mse_wins"),
                    ("信道误差和误码同时降低的段数","both"),("每段净少错位数的中位数","ber_median")):
        line(label,[t["versus_C"][v][k] for v in a])
    out.extend(["","## 原始实发按连续时长拆分","",
                "按各段开始计时。只有一段超过 192 帧。下表为误码个数。",""])
    header()
    line("前 192 帧以内",r["first_192"])
    line("后续",r["after_192"])
    return "\n".join(out)+"\n"


if __name__=="__main__":
    s=report()
    write(OUT/"stats.json",s)
    (OUT/"tables.md").write_text(tables(s),encoding="utf-8",newline="\n")
    print(s["arms"],s["trace"]["errors"],s["real"]["errors"])
    print("各项达标", [row["support"] for row in s["trace"]["tests"]])
