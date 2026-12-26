"""对未用时间段进行连续一万帧配对回放，按整条接收流断点续算。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from tempfile import TemporaryDirectory

import numpy as np

from eme_chirp.replay import propagate
from eme_transition import benchmark as dev
from eme_transition.train import (LAYOUT, RULE, acquisition_noise, digest, finish, git_head, read,
                                  reserve_seeds, verify_git, write_json)
from lunar_cpu import measure as cpu
from . import source, tune
from .source import PLAN, ROOT, ARCHIVE, TRACKS, records, key
from .receiver import decode, tally
from .analysis import checks, settings, summarize

LOCK = PLAN.with_suffix(".score.lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem
TRAINED = tune.OUT/"summary.json"


def manifest():
    if (source.manifest()!=read(source.LOCK) or cpu.manifest()!=read(cpu.SCORES/"run.json")["inputs"]
            or read(source.LOCK)!=read(ARCHIVE/"run.json")["inputs"]):
        raise ValueError("提取或接收代码变化")
    if tune.analysis(read(tune.PLAN),read(tune.OUT/"bank.json"))!=read(TRAINED):
        raise ValueError("独立训练权重未复现")
    return tune.hashes([PLAN,source.LOCK,tune.LOCK,TRAINED,dev.POLICY,RULE,ARCHIVE/"run.json",
                        ARCHIVE/"files.json",cpu.SCORES/"run.json",cpu.PLAN,
                        *[ROOT/"eme_long"/(name+".py") for name in ("run","receiver","analysis")],
                        *[ARCHIVE/(key(row["stamp"])+".json") for row in records()]])


def sources():
    out = {}
    rx = read(ARCHIVE/"files.json")["rx"]
    for r in records():
        name = key(r["stamp"])
        data = read(ARCHIVE/(name+".json"))
        if (data["stamp"]!=r["stamp"] or data["geo"]!=r["geo"] or data["receivers"]!=r["rx"]
                or data["timing"]["left_sample"]<32*source.FS or data["checks"]["closure"]>1e-6
                or any(rx[m]["prefix_seconds"]!=32 for m in data["receivers"])):
            raise ValueError("来源或长段边界不符")
        out[name] = dict(span=r["geo"]["span_hz"],skill=data["checks"]["skill"],source=data["sha256"])
    return out


def make_one(plan,name,seed,item):
    path = TRACKS/(name+".npy")
    if digest(path)!=item["source"]:
        raise ValueError("轨迹摘要错误")
    h = np.load(path,mmap_mode="r",allow_pickle=False)
    if h.shape!=((plan["stop"]-plan["start"])*100,581) or not np.isfinite(h).all():
        raise ValueError("复轨迹尺寸或数值异常")
    scale = np.sqrt(np.mean(np.sum(abs(h)**2,axis=1)))
    if not 0<scale<np.inf:
        raise ValueError("轨迹能量异常")
    size = (plan["acquisition"]+plan["frames"])*1024
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.,1.],size+580)
    noise = (rng.standard_normal(size)+1j*rng.standard_normal(size))/np.sqrt(2.)
    signal = propagate(h/scale,plan["first"],x)
    dest = STORE/(name+".npz")
    with dest.open("xb") as f:
        np.savez(f,tx=x[580:],noise=noise,signal=signal)
    return dict(item,seed=seed,sha256=digest(dest))


def bank(plan,inputs,items):
    if STORE.exists() or OUT.exists() or len(items)!=len(plan["seeds"]):
        raise ValueError("长流已生成或来源不符")
    trial = plan["experiment"]
    registry = reserve_seeds(ROOT, experiment=trial, seeds=plan["seeds"], purpose=plan["purpose"],
                             details=dict(commit=git_head(),inputs=inputs))
    try:
        STORE.mkdir()
        OUT.mkdir()
        rows = {}
        for (name,item),seed in zip(items.items(),plan["seeds"],strict=True):
            rows[name] = make_one(plan,name,seed,item)
            print(name,"已记录",flush=True)
        write_json(OUT/"bank.json",dict(commit=git_head(),inputs=inputs,rows=rows))
    except BaseException as exc:
        finish(registry,trial,"failed",repr(exc))
        raise
    finish(registry,trial,"completed","长段载荷、复噪声和干净波形已归档，接收和评分另行运行。")


def task(dest, signature, *args):
    b,d = decode(*args)
    temp = dest.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez(f,bits=b,stats=d,signature=signature)
    temp.rename(dest)


def readout(path,signature):
    with np.load(path,allow_pickle=False) as f:
        if str(f["signature"])!=signature:
            raise ValueError("断点版本不符")
        return f["bits"],f["stats"]


def simulate(name,item,plan,inputs,baseline,retrained):
    raw = STORE/(name+".npz")
    if digest(raw)!=item["sha256"]:
        raise ValueError("长流刺激摘要错误")
    with np.load(raw,allow_pickle=False) as f:
        tx,signal,unit = f["tx"],f["signal"],f["noise"]
    start = plan["acquisition"]*1024
    x = tx[start:].reshape(-1,1024)
    store = STORE/"outputs"/name
    store.mkdir(exist_ok=True,parents=True)
    estimates,cache = [],{}
    budget = read(cpu.PLAN)["cases"]["two"]
    args = json.dumps([inputs,item],sort_keys=True)
    with TemporaryDirectory(dir=STORE) as root:
        from pathlib import Path
        pilots = Path(root)/"pilots.npy"
        np.save(pilots,x[:,LAYOUT.pilots],allow_pickle=False)
        with ProcessPoolExecutor(4) as pool:
            jobs = {}
            for i,snr in enumerate(plan["snrs"]):
                y = signal+unit*10**(-snr/20.)
                n = acquisition_noise(tx[:2560],y[:2560],581)
                estimates.append(n)
                beta = settings(plan,n,baseline,retrained)
                path = Path(root)/f"input{i}.npy"
                np.save(path,y[start:].reshape(-1,1024),allow_pickle=False)
                del y
                for j,arm in enumerate(plan["arms"]):
                    dest = store/f"{i}_{j}.npz"
                    sig = sha256(f"{args}/{i}/{j}".encode()).hexdigest()
                    cache[i,j] = (dest,sig)
                    if dest.exists():
                        readout(dest,sig)
                        continue
                    job = pool.submit(task,dest,sig,arm,item["span"],read(RULE),n,beta[j],budget,path,pilots)
                    jobs[job] = (snr,arm)
            del signal,unit
            for job in as_completed(jobs):
                job.result()
                print(name,*jobs[job],"完成",flush=True)
    # 所有接收任务结束，随后才提取数据标签。
    truth = x[:,LAYOUT.data]>0
    if truth.shape!=(plan["frames"],768):
        raise ValueError("数据位维度不正确")
    log,codes = [],[]
    for i in range(len(plan["snrs"])):
        outputs = [readout(*cache[i,j]) for j in range(len(plan["arms"]))]
        d,h = tally(outputs,truth,plan["arms"])
        log.append(d)
        codes.append(h)
    a,noise,hashes = np.stack(log),np.array(estimates),np.array(codes)
    checks(a,noise,hashes,plan,baseline,retrained)
    temp = OUT/(name+".pending")
    with temp.open("wb") as f:
        np.savez_compressed(f,data=a,noise=noise,decisions=hashes)
    temp.rename(OUT/(name+".npz"))


def run(mode):
    plan,inputs = read(PLAN),manifest()
    items = sources()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("程序与锁定版本不同")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    if mode=="bank":
        bank(plan,inputs,items)
        return
    saved = read(OUT/"bank.json")
    rows = saved["rows"]
    if saved["inputs"]!=inputs or list(rows)!=list(items):
        raise ValueError("轨迹顺序或摘要不符")
    for (name,item),seed in zip(items.items(),plan["seeds"],strict=True):
        if any(rows[name][k]!=v for k,v in dict(item,seed=seed).items()):
            raise ValueError("输入记录变化")
    base = read(dev.POLICY)["policy"]
    fitted = read(TRAINED)["policy"]
    if mode=="score":
        for name,item in rows.items():
            if not (OUT/(name+".npz")).exists():
                try:
                    simulate(name,item,plan,inputs,base,fitted)
                except Exception as exc:
                    n = len(list(OUT.glob("failure*.json")))
                    write_json(OUT/f"failure{n}.json",dict(name=name,error=repr(exc)))
                    raise
    result = summarize(OUT,rows,plan,base,fitted)
    if manifest()!=inputs:
        raise ValueError("运行中程序变化")
    if mode=="score":
        write_json(OUT/"summary.json",result)
    elif result!=read(OUT/"summary.json"):
        raise ValueError("复核不一致")
    print(result["late_ber"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["seal","bank","score","audit"])
    run(p.parse_args().mode)
