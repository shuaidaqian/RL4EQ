"""在已经观察到的 15 dB 失效窗口同时查阅离线轨迹和两次评分，不向接收器传数据。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results"
STAMP = "20261011T094957"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def checked(path,digest):
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"{path.name} 摘要有变")
    return np.load(path,allow_pickle=False)


def event_report():
    data = []
    for item in ("eme_age01","eme_linear_eval01"):
        folder = OUT/item
        p = read(ROOT/f"docs/protocols/{item}.json")
        assert p["acquisition"]==5 and p["first"]==50000 and p["snrs"][3]==15
        b = read(folder/"bank.json")["rows"][STAMP]
        record = read(folder/"summary.json")["rows"][STAMP]
        with checked(folder/(STAMP+".npz"),record["sha256"]) as f:
            data.append((b,{k:f[k] for k in f.files}))
    (age,a),(alt,l) = data
    assert age["source"]==alt["source"] and age["seed"]!=alt["seed"]
    h = checked(ROOT/"artifacts/eme_october01"/(STAMP+".npy"),age["source"])
    power = np.sum(abs(h)**2,axis=1)
    cross = np.sum(h[1:]*h[:-1].conj(),axis=1)
    rho = abs(cross)/np.sqrt(power[1:]*power[:-1])
    assert h.shape==(2400,581)
    e = np.unpackbits(a["wrong"][3],axis=-1).sum(-1,dtype=np.int64)
    joint,anchor,fresh = e[:,:,:64].transpose(1,0,2).reshape(3,960)
    gap = (anchor-joint).reshape(15,64)[:,-5:].sum(-1)
    own = (e[:,0,88:93]-e[:,0,59:64]).sum(-1)
    cont = l["data"][3]
    assert read(ROOT/"docs/protocols/eme_linear_eval01.json")["arms"][6]==["switching","shared"]
    md = ["# 15 dB 反例的时刻定位","",
          "这是看到五日结果后选取的诊断，不进入任何预定检验。原始轨迹为 CAMRAS、Dwingeloo 与 "
          "Astropeiler Stockert 的 [2026 年 10 月 11 日探测](../eme_october01/README.md)，"
          "标识 20261011T094957。数据位和噪声均为合成。","",
          "## 每个完整块的末五帧","","单位为净误码数。正值有利于长历史持续接收。","",
          "| 窗口 | 冻结减持续 | 短历史持续减长历史持续 |","|---|---:|---:|"]
    for i in range(15):
        md.append(f"| {i+1} | {gap[i]} | {own[i]} |")
    for label,sel in (("前十四块",slice(14)),("原定全部",slice(None))):
        md.append(f"| {label} | {gap[sel].sum()} | {own[sel].sum()} |")
    md.extend(["","## 两组刺激在同一时刻的表现","",
               f"甲取[帧龄干预](summary.json)的长历史组，随机种子 {age['seed']}，"
               f"在块首重启。乙取[同谱对照](../eme_linear_eval01/README.md)，"
               f"随机种子 {alt['seed']}，连续运行。两组同时改变了载荷、噪声与历史长度。"
               "表中频率为接收机估值，单位 Hz。q 为乙组常规持续接收机的重选后验。","",
               "功率取帧内 10 毫秒间隔复轨迹节点的最小平方范数，除以整段节点平方范数的中位数。"
               "相关取同一批节点相对各自前一节点的归一化复内积模的最小值。"
               f"全段 2399 个相邻节点的相关中位数为 {np.median(rho):.4f}。"
               "离线诊断使用复轨迹，在线接收器只看到当前及过去的接收样本与合法导频。","",
               "| 评分帧 | 节点编号 | 相对功率 | 相关 | 甲持续 | 甲冻结 | 甲逐帧 | 甲持续频率 | 乙持续 | 乙变频 | 乙持续频率 | 乙 q |",
               "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for i in range(948,960):
        start = 50000+1024*(i+5)
        idx = np.arange((start+499)//500,(start+1024+499)//500)
        d = cont[0,i]
        md.append(f"| {i+1} | {idx[0]}–{idx[-1]} | {power[idx].min()/np.median(power):.4f} | "
                  f"{rho[idx-1].min():.4f} | {joint[i]} | {anchor[i]} | {fresh[i]} | "
                  f"{a['hz'][3,-1,0,i%64]:.2f} | {d['errors']} | {cont[6,i]['errors']} | "
                  f"{d['hz']:.2f} | {d['reset']:.5f} |")
    md.extend(["","帧号从捕获结束后第一帧起算，轨迹节点编号从零起算。"
               "第 953 和 959 帧同时出现较低的路径总功率、较小的相邻节点相关和集中误码。"
               "频率后验明显移动，不能据此区分真实公共频偏、局部散射、接收前端或轨迹提取的影响。"
               "样本选择发生在评分后，不可用这一窗口确定上线阈值或证明新方法有效。","",
               "复核可在保留原始复轨迹的工作区运行 `python scripts/diagnose_eme_age_event.py`。"])
    (OUT/"eme_age01/event.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    event_report()
