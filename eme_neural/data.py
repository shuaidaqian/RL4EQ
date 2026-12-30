"""开发用刺激由本模块单向生成，接收进程不能得到信道真值和未知位。"""
import numpy as np
from functools import lru_cache
from eme_abc.common import (ROOT, ARCHIVE, REGISTRY, PR, check, read, digest, inputs,
                            head, write, save, code_hash)
from eme_chirp.replay import HOP, OFFSETS, WEIGHTS, propagate
from eme_chirp.extract import key
from eme_modelcase.channel import synthesize
from eme_transition.train import LAYOUT, acquisition_noise
from eme_stress.run import finish
from evaluation.seed_registry import reserve_seeds

PLAN = ROOT/"docs/protocols/eme_abc02.json"
OUT = ROOT/"docs/results/eme_abc02"
CACHE = ROOT/"artifacts/eme_abc02"
OBS = ROOT/"docs/results/eme_tracks_train01/summary.json"
BANK = ROOT/"docs/results/eme_integrated01/bank.json"


def training_plan(p):
    tracks = read(OBS)["records"]
    check(len(tracks)==11 and all(t[:10]==p["train_date"] for t in tracks), "训练来源有误")
    for i in range(p["n_sim"]):
        yield dict(id=f"sim{i:02}", src="sim", sha="", span=p["spans"][i%4],
                   seed=p["sim_seed"]+i, first=p["first"][0], frames=p["train_frames"])
    for i,(stamp,d) in enumerate(sorted(tracks.items())):
        for j,first in enumerate(p["first"]):
            yield dict(id=key(stamp)+f"_{j}", src="eme_tracks_train01", sha=d["trajectory_sha256"],
                       span=d["geo"]["span_hz"], seed=p["cal_seed"]+3*i+j,
                       first=first, frames=p["train_frames"])


def eval_plan(p):
    for i,(k,r) in enumerate(read(BANK)["rows"].items()):
        dirs = ("eme_tracks_eval01", "eme_october01", "eme_holdout_tracks01")
        src = next((s for s in dirs if (ARCHIVE/s/(k+".npy")).exists()
                    and digest(ARCHIVE/s/(k+".npy"))==r["source"]), None)
        check(src is not None, "探测来源摘要有误")
        yield dict(id=k,src=src,sha=r["source"],span=r["span"],seed=p["evaluation_seed"]+i,
                   first=p["first"][0],frames=p["frames"])


def reserve(kind, seeds, manifest):
    name = read(PLAN)["experiment"]+"_"+kind
    active = [r for r in read(REGISTRY)["experiments"] if r["experiment"]==name]
    if active:
        r = active[0]
        check(r["status"]=="running" and r["seeds"]==seeds
              and r["details"]["manifest"] == manifest, "不能重新登记或改变已登记的样本")
    else:
        reserve_seeds(ROOT, experiment=name, seeds=seeds,
                      purpose="training" if kind=="training" else "development",
                      details=dict(commit=head(),manifest=manifest))
    return name


def waveform(row, p):
    n = (row["frames"]+p["acquisition"])*1024
    a,b,c = [np.random.default_rng(k) for k in np.random.SeedSequence(row["seed"]).spawn(3)]
    first = row["first"]
    if row["src"] == "sim":
        nodes = (n+first)//HOP+12
        h = synthesize(row["span"], nodes, p["rays"], a)
    else:
        path = ARCHIVE/row["src"]/(row["id"].split("_")[0]+".npy")
        check(digest(path)==row["sha"], "原始复轨迹错误")
        h = np.load(path,allow_pickle=False)
    h = h / np.sqrt(np.mean((abs(h)**2).sum(1)))
    tx = b.choice([-1.,1.], size=n+580)
    s = propagate(h, first, tx)
    unit = (c.standard_normal(n)+1j*c.standard_normal(n))/np.sqrt(2.)
    x = tx[580:].copy()
    y = np.stack([s+unit*10**(-db/20.) for db in p["snr_db"]])
    noise = np.array([acquisition_noise(x[:2560], w[:2560],581) for w in y])
    j = p["acquisition"]
    return h, x.reshape(-1,1024)[j:], y.reshape(4,-1,1024)[:,j:].copy(), noise


@lru_cache(maxsize=125)
def matrices(offset):
    # 与逐符号卷积相同的十节点插值。缓存时刻和权重，按帧合成一行积分算子。
    sample = offset + np.arange(1024)
    ids = sample//HOP
    mat = np.zeros((ids.max()+len(OFFSETS),1024))
    mat[ids[None,:]+np.arange(len(OFFSETS))[:,None],np.arange(1024)] = WEIGHTS[:,sample%HOP]
    return mat


def truth(h, first, hz):
    start, offset = divmod(first,HOP)
    op = matrices(offset)
    phase = np.exp((-2j*np.pi/50000)*hz*np.arange(1024))
    w = op @ phase / 1024.
    k = start + OFFSETS[0]
    check(k>=0 and k+len(w)<=len(h), "复信道插值越界")
    return w @ h[k:k+len(w)]
