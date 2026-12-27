"""六段原始 BPSK 的全流回放和人工频移干预。不在突变处清空接收状态。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from eme_change import run as choice
from eme_long.receiver import tally, DTYPE
from eme_long.tune import hashes
from eme_moments.experiment import validate
from eme_transition.real import (ROOT, FRAME, HEADER, LAYOUT, source, read, write_json,
                                 verify_git, git_head, digest, OUT as REAL)
from eme_validation.receiver import online
from lunar_cpu import measure
from lunar_cpu.receiver import CPU
from lunar_transition import Offline
from .stream import receiver

PLAN = ROOT/"docs/protocols/eme_switch_real01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem


def manifest():
    if (choice.manifest()!=read(choice.LOCK) or read(choice.OUT/"summary.json")["selected"]!="independent"
            or measure.manifest()!=read(measure.SCORES/"run.json")["inputs"]):
        raise ValueError("原方法、轻量预算或频率重选候选变化")
    paths = [PLAN,choice.LOCK,choice.OUT/"summary.json",REAL/"run.json",REAL/"summary.json",
             ROOT/"eme_long/receiver.py",measure.SCORES/"run.json",measure.PLAN,
             *[ROOT/"lunar_switching"/(n+".py") for n in ("__init__","stream","real")],
             *[measure.SCORES/(k+".json") for k in read(REAL/"summary.json")]]
    return hashes(paths)


def events(frames,plan):
    schedule = []
    for i,frame in enumerate(range(plan["first_event"],frames,plan["stride"])):
        offsets = plan["offsets"]
        skip = offsets[i%len(offsets)]
        start = frame+int(skip>0)
        if start+48>frames:
            raise ValueError("频移响应窗不完整")
        schedule.append(dict(sample=frame*FRAME+skip,start=start,on=(i%2==0)))
    if not schedule:
        raise ValueError("无事件")
    return schedule


def rotate(wave,schedule,shift,rate):
    if not shift:
        return wave
    # 第 k 个样本相位使用区间 [0,k) 的积分，阶跃起点本身没有离散相位跳跃。
    active = np.zeros(wave.size,dtype=np.int8)
    for ev in schedule:
        active[ev["sample"]] = 1 if ev["on"] else -1
    on = np.cumsum(active,dtype=np.int64)
    if on.max()>1 or on.min()<0:
        raise ValueError("未交替开关")
    phase = np.cumsum(on)-on
    return wave*np.exp((2j*np.pi*shift/rate)*phase.reshape(wave.shape))


@lru_cache(maxsize=2)
def model(span):
    return Offline.load(measure.BUNDLE).project(span)


def device(arm,span,noise):
    projected = model(span)
    if arm=="joint":
        return projected.receiver(noise)
    if arm=="old":
        rule,_ = projected.parameters(noise)
        return online(projected.model,rule,noise)
    if arm=="two":
        return CPU(projected,noise,**read(measure.PLAN)["cases"]["two"])
    if arm=="native_independent":
        return receiver(projected,noise,version="native")
    if arm in ("independent","two_independent"):
        return receiver(projected,noise,version="reference" if arm=="independent" else "two")
    raise ValueError("未预定的组别")


def receive(arm,span,noise,wave,pilots):
    if wave.shape!=(len(wave),FRAME) or pilots.shape!=(len(wave),224):
        raise ValueError("接收样本数或导频数不对")
    rx = device(arm,span,noise)
    b = np.empty((len(wave),96),np.uint8)
    d = np.zeros(len(wave),DTYPE)
    limit = .0105 if arm.startswith("two") else .0000105
    for i,(y,p) in enumerate(zip(wave,pilots,strict=True)):
        z,t = rx.step(y,p)
        if (z.shape!=(768,) or not np.isfinite(z).all() or not 0<=t["residual"]<=limit
                or t["history"]!=(i!=0)):
            raise ValueError("接收状态或迭代异常")
        b[i] = np.packbits(z>0)
        for field in ("q2","hz","residual"):
            d[field][i] = t[field]
        d["beta"][i],d["reset"][i] = t["strength"],t["reset_probability"]
    return b,d


def trial(pool,name,plan,span):
    front,rx,pilots,meta,_ = measure.recording(name)
    sched = events(len(rx),plan)
    groups = []
    for shift in plan["shifts"]:
        wave = rotate(rx,sched,shift,plan["rate"])
        jobs = [pool.submit(receive,k,span,meta["noise"],wave,pilots) for k in plan["arms"]]
        group = [job.result() for job in jobs]
        if groups:
            for (bits,_),(prev,_) in zip(group,groups[0],strict=True):
                if not np.array_equal(bits[:plan["first_event"]],prev[:plan["first_event"]]):
                    raise ValueError("受扰前判决已分叉")
        groups.append(group)
        print(name,shift,"完成",flush=True)
    truth = np.stack([source(front.tx,i,i+FRAME)[LAYOUT.data]>0
                      for i in range(HEADER,HEADER+len(rx)*FRAME,FRAME)])
    data,codes = zip(*(tally(g,truth,plan["arms"]) for g in groups),strict=True)
    a,h = np.stack(data),np.array(codes)
    native_diff = np.stack([np.unpackbits(g[1][0]^g[5][0],axis=1).sum(1) for g in groups])
    checks(name,a,h,plan)
    temp = OUT/(name+".pending")
    with temp.open("wb") as f:
        np.savez_compressed(f,data=a,decisions=h,native_diff=native_diff)
    temp.rename(OUT/(name+".npz"))


def checks(name,a,h,plan):
    orig = read(REAL/"summary.json")[name]
    old = REAL/(name+".npz")
    if (digest(old)!=orig["sha256"] or a.shape!=(7,6,orig["frames"]) or h.shape!=(7,6)
            or not np.all(a[...,:plan["first_event"]]==a[:1,:,:plan["first_event"]])):
        raise ValueError("实录输入或前缀改变")
    validate(a[:,:3])
    if (not all(np.isfinite(a[k]).all() for k in a.dtype.names) or np.any(a["residual"]>.01051)
            or np.any(a["errors"]<0) or np.any(a["errors"]>768)
            or not np.array_equal(a["errors"]-a["errors"][:,:1],a["arm_only"]-a["ref_only"])):
        raise ValueError("轻量组计分异常")
    with np.load(old,allow_pickle=False) as f:
        d = f["data"]
        for new,previous in ((0,0),(2,1)):
            for k in ("errors","hz","first"):
                if not np.array_equal(a[k][0,new],d[k][previous]):
                    raise ValueError("自然录波与原方法不同")
    cpu = read(measure.SCORES/(name+".json"))["results"]
    for j,k in [(0,"reference"),(3,"two")]:
        if h[0,j]!=cpu[k]["decisions"] or a["errors"][0,j].tolist()!=cpu[k]["errors"]:
            raise ValueError("原合并实录的判决或误码不符")


def analyze(plan,folder):
    rows,samples = {},[]
    for name in read(REAL/"summary.json"):
        file = folder/(name+".npz")
        with np.load(file,allow_pickle=False) as f:
            a,h,delta = f["data"],f["decisions"],f["native_diff"]
        if (delta.shape!=(7,a.shape[-1]) or np.any(delta>768)
                or np.any(delta<abs(a["errors"][:,1]-a["errors"][:,5]))
                or not np.array_equal(h[:,1]==h[:,5],delta.sum(1)==0)):
            raise ValueError("完整实现判决差异不一致")
        checks(name,a,h,plan)
        e,hz = a["errors"].astype(np.int64),a["hz"]
        schedule = events(e.shape[-1],plan)
        rows[name] = dict(frames=e.shape[-1],sha256=digest(file),native_diff=delta.sum(1).tolist(),
                          natural=e[0].sum(-1).tolist(),
                          natural_disagreement=(a["arm_only"][0]+a["ref_only"][0]).sum(-1).tolist(),
                          schedule=schedule)
        for j,shift in enumerate(plan["shifts"][1:],1):
            for item in schedule:
                t = item["start"]
                err = abs(hz[j,:,t:t+48]-hz[0,:,t:t+48]-(shift if item["on"] else 0.))
                runs = np.lib.stride_tricks.sliding_window_view(err<=1.5,3,axis=-1).all(-1)
                when = np.where(runs.any(-1),runs.argmax(-1)+3,-1)
                samples.append(dict(record=name,shift=shift,first_frame=t+1,on=item["on"],
                    natural=e[0,:,t:t+15].sum(-1).tolist(),active=e[j,:,t:t+15].sum(-1).tolist(),
                    late_natural=e[0,:,t+32:t+48].sum(-1).tolist(),
                    late_active=e[j,:,t+32:t+48].sum(-1).tolist(),response=when.tolist()))
    if len(samples)!=120:
        raise ValueError("未取得预定全部事件")
    return dict(rows=rows,events=samples)


def run(mode):
    inputs = manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("版本不符")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    plan = read(PLAN)
    if mode=="score":
        OUT.mkdir(exist_ok=True)
        if not (OUT/"run.json").exists():
            write_json(OUT/"run.json",dict(inputs=inputs,commit=git_head()))
        span = read(REAL/"run.json")["span"]
        # 限制为一个进程，不对并行期间的运行时间作任何推断。
        with ProcessPoolExecutor(1) as pool:
            for name in read(REAL/"summary.json"):
                if not (OUT/(name+".npz")).exists():
                    trial(pool,name,plan,span)
    if read(OUT/"run.json")["inputs"]!=inputs:
        raise ValueError("归档来源变化")
    s = analyze(plan,OUT)
    if manifest()!=inputs:
        raise ValueError("运行中版本改变")
    if mode=="score":
        write_json(OUT/"summary.json",s)
    elif read(OUT/"summary.json")!=s:
        raise ValueError("重算结果不符")
    print(np.sum([v["natural"] for v in s["rows"].values()],axis=0))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["seal","score","audit"])
    run(p.parse_args().mode)
