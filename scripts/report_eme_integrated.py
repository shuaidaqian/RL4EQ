"""生成校准百径接收器的连续万帧、三日干预、原始录波注入和帧龄分组表。"""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]/"docs"
CASES = dict(natural="自然",slope="频率阶跃",jump="相位跳变",gain="短时衰减",path="路径切换")
ORDER = ["J","S","SP"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def head(title,labels):
    return ["","## "+title,"","| 条件 | "+" | ".join(labels)+" |","|---|"+"---:|"*len(labels)]


def line(name,vals):
    return f"| {name} | "+" | ".join(map(str,vals))+" |"


def percent(name,values):
    return line(name,[f"{x*100:.5f}" for x in values])


def save(path,lines):
    path.write_text("\n".join(lines)+"\n",encoding="utf8")


def tests(md,d,n,labels):
    md.extend(head("事前指定的方向",["差值，百分点","正 / 平 / 负","调整上界","支持"]))
    for key,title in labels.items():
        t = d["tests"][key]
        w,r = t["wins"],t["ties"]
        md.append(line(title,[f'{100*t["difference"]:+.5f}',f"{w} / {r} / {n-w-r}",
                              f'{t["holm"]:.5g}',"是" if t["supported"] else "否"]))


def long_run():
    folder = ROOT/"results/eme_integrated_long01"
    d = read(folder/"summary.json")
    md = ["# 逐千帧与长时间接收的方向","","每个区间均按段等权。BER 为百分数，G 为冻结减持续，单位为百分点。",
          "每行平均覆盖七段同日实测复轨迹上的独立合成刺激。"]
    arr = np.array(d["by_thousand"])
    for i,key in enumerate(["0 dB","5 dB","10 dB","15 dB","四档合并"]):
        x = arr[i] if i<4 else arr.mean(0)
        md.extend(head(key,["持续 BER","冻结 BER","G"]))
        for j,v in enumerate(x.T):
            md.append(percent(f"{1000*j+1}–{1000*j+1000}",[*v,v[1]-v[0]]))
        for label,v in [("后 5000 帧",x[:,5:].mean(1)),("全程",x.mean(1))]:
            md.append(percent(label,[*v,v[1]-v[0]]))
    labels = dict(late="后 5000 帧 G",growth="相对第 3–5 帧的 G 增长",
                  own="持续首五帧减后 5000 帧",sustained="最小千帧 G")
    tests(md,d,7,labels)
    md.extend(head("分段结果，百分点",labels.values()))
    for j,key in enumerate(d["rows"]):
        md.append(percent(key,[d["tests"][t]["per_track"][j] for t in labels]))
    save(folder/"tables.md",md)


def real():
    folder = ROOT/"results/eme_integrated_change_real01"
    d = read(folder/"summary.json")
    rows = list(d["rows"].values())
    bits = sum(v["frames"] for v in rows)*768
    count = sum(len(r["events"]) for r in rows)
    n = count*16*768
    e = np.sum([r["early"] for r in rows],axis=0)
    g = np.sum([r["renewals"] for r in rows],axis=0)
    total = np.sum([r["errors"] for r in rows],axis=0)
    md = ["# 原始波形与叠加人工相位旋转的配对比较","",
          "[接收器与判据](../../protocols/eme_integrated_change01.json) · [六段计数](summary.json)","",
          f"每个方向有 {count} 个时段，主窗各取 16 帧，每方向共 {n:,} 位，正负合并后分母加倍。"
          "各表 BER 为百分数。J 为主接收器，S 区分帧界两侧频率，SP 增加导频历史判别。"]
    labels = ["原始","+7 Hz","−7 Hz","+π/2","−π/2"]
    md.extend(head("全程 BER",ORDER))
    for k,x in zip(labels,total,strict=True):
        md.append(percent(k,x/bits))
    md.extend(head("主窗 BER",[*ORDER,"J 减 SP 位数","S 减 SP 位数","SP 触发帧"]))
    for key,i in [*zip(labels,range(5)),("频率合并",[1,2]),("相位合并",[3,4])]:
        ix = np.atleast_1d(i)
        v = e[ix].sum(0)
        md.append(line(key,[*[f"{x*100/(len(ix)*n):.5f}" for x in v],v[0]-v[2],v[1]-v[2],g[ix,2].sum()]))
    md.extend(head("各段主窗误码数",ORDER))
    for key,r in d["rows"].items():
        for title,v in zip(labels,r["early"],strict=True):
            md.append(line(key+" · "+title,v))
    save(folder/"tables.md",md)


def simulation():
    folder = ROOT/"results/eme_integrated_change01"
    d = read(folder/"summary.json")
    p = read(ROOT/"protocols/eme_integrated_change01.json")
    md = ["# 百径校准先验与变化判别的三日回放","",
          "[预设干预](../../protocols/eme_integrated_change01.json) · [完整精度](summary.json)","",
          "J 为主接收器，S 区分帧界两侧频率，SP 增加导频历史判别。BER 为百分数。"]
    w = d["windows"]
    for key,title in [("early","变化所在帧和随后 15 帧"),("late","变化后第 16–31 帧"),("all","全 64 帧")]:
        md.extend(head(title,[*ORDER,"J 减 SP 位数","S 减 SP 位数","SP 触发帧"]))
        for name,label in CASES.items():
            x = w[name][key]
            a,b,c = x["counts"]
            md.append(line(label,[*[f"{v*100:.5f}" for v in x["ber"]],a-c,b-c,x["renewals"][2]]))
    labels = {k+"_"+m:label+" · "+ORDER[i]+" − "+ORDER[j] for k,label in CASES.items()
              if k!="natural" for m,(i,j) in p["comparisons"].items()}
    tests(md,d,55,labels)
    md.extend(head("分档主窗 BER",ORDER))
    for k,name in CASES.items():
        for db,v in zip(p["snrs"],w[k]["early"]["by_snr"],strict=True):
            md.append(percent(f"{name} · {db} dB",v))
    md.extend(head("变化所在帧与分时 BER",ORDER))
    for k,name in CASES.items():
        for key,z in (("event","所在帧"),("after1_3","1–3"),("after4_7","4–7"),
                      ("after8_15","8–15"),("late","16–31")):
            md.append(percent(name+" · "+z,w[k][key]["ber"]))
    save(folder/"tables.md",md)


def ages():
    from report_eme_age import table,NAMES
    folder = ROOT/"results/eme_integrated01"
    d = read(folder/"summary.json")
    table(folder,d)
    md = ["# 首批 21 段与另外 55 段","","两批单列作描述，检验按 76 条轨迹和实际观测日期进行。"
          "差值为百分点。"]
    for group,size in (("A",21),("B",55)):
        md.extend(head(f"{group} 组 {size} 段",["差值","正 / 平 / 负"]))
        for name,label in NAMES.items():
            for db in (0,5,10,15):
                v = d["groups"][group][name+"_"+str(db)]
                a,b = v["wins"],v["ties"]
                md.append(line(f"{label} · {db} dB",[f'{v["mean"]*100:+.5f}',f"{a} / {b} / {size-a-b}"]))
    save(folder/"subgroups.md",md)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = dict(age=ages,long=long_run,real=real,change=simulation)
    cli.add_argument("stage",choices=list(actions))
    actions[cli.parse_args().stage]()
