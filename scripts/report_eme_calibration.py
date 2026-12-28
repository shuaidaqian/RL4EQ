"""从训练、实录和五日回放的已归档结果导出可核对的表。"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs"
PATH = ROOT/"results"
NAMES = {"fixed":"训练常数","alpha":"只分档 α","beta":"只分档 β","both":"联合分档",
         "shared":"共用分档","half":"固定半权","unit":"固定全权","published":"原接收器"}
PRIORS = {"measured":"实测","ring":"均匀环"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def start(title,labels):
    return ["","## "+title,"","| 接收方式 | "+" | ".join(labels)+" |",
            "|---|"+"---:|"*len(labels)]


def line(name,values):
    return f"| {name} | "+" | ".join(str(v) for v in values)+" |"


def pct(r):
    return f"{100*r:.5f}"


def save(name,md):
    (PATH/name/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


def training():
    name = "eme_calfit01"
    p = read(ROOT/f"protocols/{name}.json")
    d = read(PATH/name/"summary.json")["policy"]
    labels = [f"{c:.5f}" for c in d["centers"]]
    md = ["# 离线学习的参数及代价","","每个参数位置给出 α / β。四列按捕获估噪中心由小到大排列，"
          "两列 BER 单位为百分数。后 3 段来自同一训练日，仅作诊断。","",
          "[方法](../../eme_calibration_method.md) · [完整计数](summary.json)"]
    md.extend(start("按估噪分档",[*labels,"前 8 段 BER","后 3 段 BER"]))
    for q,rules in d["rules"].items():
        for k,v in rules.items():
            e = np.array(v["losses"])/(768*p["frames"])
            entries = [f"{a:g} / {b:g}" for a,b in zip(v["alpha"],v["beta"],strict=True)]
            md.append(line(PRIORS[q]+" · "+NAMES[k],[*entries,pct(e[:8].mean()),pct(e[8:].mean())]))
    for j,q in enumerate(p["priors"]):
        md.extend(start(PRIORS[q]+"先验的训练误码数",[*labels,"合计"]))
        costs = np.array(d["cells"])[:,j,:]
        for i,a in enumerate(p["alphas"]):
            for h,b in enumerate(p["betas"]):
                v = costs[:,i*len(p["betas"])+h]
                md.append(line(f"{a:g} / {b:g}",[*v,v.sum()]))
    save(name,md)


def observed(p,names):
    name = "eme_calreal01"
    rows = read(PATH/name/"summary.json")
    e = np.array([r["errors"] for r in rows.values()])
    n = np.array([r["frames"] for r in rows.values()])*768
    fit = read(PATH/"eme_calfit01/summary.json")["policy"]
    md = ["# 六段原始录波的离线规则回溯","","每段各自连续接收。BER 单位为百分数。"
          "相同的估噪档只调用一个表项。","",
          "[训练规则](../eme_calfit01/tables.md) · [逐段计数](summary.json)"]
    md.extend(start("原始输入",["帧数","捕获估噪","采用的中心"]))
    for k,r in rows.items():
        c = min(fit["centers"],key=lambda v:abs(np.log(r["noise"]/v)))
        md.append(line(k,[r["frames"],f'{r["noise"]:.5f}',f"{c:.5f}"]))
    md.extend(start("各段连续 BER",[*rows,"按位合并","各段等权"]))
    for k,col in zip(names,e.T,strict=True):
        md.append(line(k,[pct(v) for v in [*(col/n),col.sum()/n.sum(),(col/n).mean()]]))
    md.extend(start("预设差值对应的净误码数",[*rows,"合计"]))
    for key,(i,j) in p["comparisons"].items():
        v = e[:,i]-e[:,j]
        md.append(line(names[i]+" − "+names[j],[*v,v.sum()]))
    md.extend(["","正值表示减号右侧误码更少。各段长度不同。"])
    save(name,md)


def replay(p,names):
    name = "eme_caleval01"
    s = read(PATH/name/"summary.json")
    md = ["# 估噪分档的五日配对回放","","BER 单位为百分数，差为百分点。"
          "每条轨迹使用 4 档信噪比，段内等权。预定方向的差为左减右。","",
          "[训练规则](../eme_calfit01/tables.md) · [逐轨迹计数与差值](summary.json)"]
    md.extend(start("按信噪比和日期汇总",["全部","0 dB","5 dB","10 dB","15 dB",*s["by_day"]]))
    for i,k in enumerate(names):
        v = [s["ber"][i],*np.array(s["by_snr"])[:,i],
             *[np.mean(np.array(d)[:,i]) for d in s["by_day"].values()]]
        md.append(line(k,map(pct,v)))
    md.extend(start("预定的全程比较",["净误码数","总体差",*s["by_day"],"正 / 平 / 负","Holm","支持"]))
    for key,(i,j) in p["comparisons"].items():
        r = s["tests"][key]
        wins,ties = r["wins"],r["ties"]
        v = [round(r["difference"]*s["bits_per_arm"]),pct(r["difference"]),
             *[pct(r["by_date"][d]) for d in s["by_day"]],
             f"{wins} / {ties} / {len(s['rows'])-wins-ties}",f'{r["holm"]:.5g}',
             "是" if r["supported"] else "否"]
        md.append(line(names[i]+" − "+names[j],v))
    save(name,md)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","real","eval"))
    stage = parser.parse_args().stage
    p = read(ROOT/"protocols/eme_caleval01.json")
    names = [PRIORS[q]+" · "+NAMES[k] for q,k in p["arms"]]
    if stage=="fit":
        training()
    elif stage=="real":
        observed(p,names)
    else:
        replay(p,names)
