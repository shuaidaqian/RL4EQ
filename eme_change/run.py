"""跨帧公共频率变化的开发诊断。每个条件独立运行，工作进程不接触标签。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from eme_direct.run import pair
from eme_long import tune
from eme_transition import benchmark as dev
from eme_transition.train import (ROOT, LAYOUT, RULE, acquisition_noise, bank, digest, index,
                                  read, score, validate, verify_git, write_json)
from eme_transition.receiver import DTYPE
from .receiver import create

PLAN = ROOT/"docs/protocols/eme_change01.json"
LOCK = PLAN.with_suffix(".lock.json")
STORE = ROOT/"artifacts"/PLAN.stem
OUT = ROOT/"docs/results"/PLAN.stem


def manifest():
    if tune.manifest()!=read(tune.LOCK):
        raise ValueError("原训练程序已变")
    return tune.hashes([PLAN,tune.LOCK,dev.POLICY,RULE,ROOT/"eme_moments/receiver.py",
                        *sorted((ROOT/"eme_change").glob("*.py"))])


def process(mode,span,rule,noise,beta,waves,pilots):
    if waves.shape!=(len(waves),1024) or pilots.shape!=(len(waves),224):
        raise ValueError("接收输入不符合帧格式")
    d = create(mode,span,rule,noise,beta)
    out,stats = np.empty((len(waves),96),np.uint8),np.zeros(len(waves),DTYPE)
    for i,(y,p) in enumerate(zip(waves,pilots,strict=True)):
        z,info = d.step(y,p)
        if z.shape!=(768,) or not np.isfinite(z).all() or info["history"]!=(i!=0):
            raise ValueError("接收状态异常")
        out[i] = np.packbits(z>0)
        for k in ("hz","q2","residual"):
            stats[k][i] = info[k]
        stats["beta"][i],stats["reset"][i] = info["strength"],info["reset_probability"]
    return out,stats


def evaluate(pool,plan,row,name,policy):
    path = STORE/(name+".npz")
    if digest(path)!=row["sha256"]:
        raise ValueError("输入刺激变化")
    with np.load(path,allow_pickle=False) as f:
        tx,signal,unit = f["tx"],f["signal"],f["noise"]
    skip = plan["acquisition"]*1024
    x = tx[skip:].reshape(2,96,1024)
    k = plan["event_frame"]
    logs,estimates = [],[]
    for db in plan["snrs"]:
        y = signal+unit*10**(-db/20.)
        n = acquisition_noise(tx[:2560],y[:2560],581)
        beta = policy["discount"]["shared"][index(n,policy["centers"])]
        estimates.append(n)
        windows = []
        for i,offset in enumerate(plan["offsets"]):
            spec = dict(plan,acquisition=0,frames=96,event_index=offset)
            current = y[skip:].reshape(2,96,1024)[i]
            waves = [current]+[pair(spec,current.ravel(),j)[1] for j in plan["deltas"][1:]]
            pilots = x[i][:,LAYOUT.pilots].copy()
            jobs = [[pool.submit(process,arm,row["span"],read(RULE),n,beta,w,pilots)
                     for arm in plan["arms"]] for w in waves]
            groups = [[task.result() for task in g] for g in jobs]
            truth = x[i][:,LAYOUT.data]>0
            items = []
            for group in groups:
                for (b,d),(ref,_) in zip(group,groups[0],strict=True):
                    if not np.array_equal(b[:k],ref[:k]) or not np.array_equal(b[0],group[0][0][0]):
                        raise ValueError("阶跃前或共同初始化判决不同")
                items.append(score([(np.unpackbits(b,axis=-1).astype(bool),d) for b,d in group],truth))
            windows.append(np.stack(items))
        logs.append(np.stack(windows))
        print(name,db,"完成",flush=True)
    result = np.stack(logs)
    validate(result)
    temp = OUT/(name+".pending")
    with temp.open("wb") as f:
        np.savez_compressed(f,data=result,noise=estimates)
    temp.rename(OUT/(name+".npz"))


def metrics(a):
    # 层次为轨迹、档位、两个时刻、三个条件、五种方法、帧。
    e = a["errors"].astype(np.int64)
    natural = e[:,:,:,0].sum(-1)
    event = np.stack([e[:,:,i,:,:,k:k+15].sum(-1) for i,k in enumerate((48,49))],axis=2)
    values = np.stack([natural.sum((0,1)),event[:,:,:,0].sum((0,1)),
                       event[:,:,:,1:].sum((0,1,3))])
    # 误码分母为 96 和 2×15，交叉相乘避免舍入后择优。
    objective = natural.sum((0,1,2))*30+event[:,:,:,1:].sum((0,1,2,3))*96
    return dict(n=len(a),natural=(natural.mean(0)/(96*768)).tolist(),
                event=(event.mean(0)/(15*768)).tolist(),counts=values.tolist(),
                objective=objective.tolist(),choice=int(np.argmin(objective[:4])))


def summarize(folder,rows,plan,policy):
    stacks,archive = [],{}
    for name in rows:
        dest = folder/(name+".npz")
        with np.load(dest,allow_pickle=False) as f:
            a,noise = f["data"],f["noise"]
        validate(a)
        expected = np.asarray(policy["discount"]["shared"])[index(noise,policy["centers"])]
        if (a.shape!=(4,2,3,5,96) or not np.all(a["beta"][:,:,:,:4]==expected[:,None,None,None,None])
                or not np.all(a["beta"][:,:,:,4]==.5)
                or not np.all(a[:,:,:,:,:48]==a[:,:,:1,:,:48])):
            raise ValueError("档位或扰动前状态不一致")
        stacks.append(a)
        archive[name] = dict(sha256=digest(dest),noise=noise.tolist())
    data = np.stack(stacks)
    fit = plan["fit"]
    train = metrics(data[:fit])
    return dict(rows=archive,fit=train,check=metrics(data[fit:]),all=metrics(data),
                selected=plan["arms"][train["choice"]])


def run(mode):
    plan,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("与封存协议不同")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    seq = tune.sources(plan)
    if mode=="bank":
        bank(plan,inputs,OUT,STORE,seq)
        return
    saved = read(OUT/"bank.json")
    rows = saved["rows"]
    if list(rows)!=[s[0] for s in seq] or saved["inputs"]!=inputs:
        raise ValueError("版本或分组变化")
    for (name,_,source,span),seed in zip(seq,plan["seeds"],strict=True):
        r = rows[name]
        if (r["source"],r["span"],r["seed"])!=(source,span,seed):
            raise ValueError("轨迹顺序错误")
    policy = read(dev.POLICY)["policy"]
    if mode=="score":
        with ProcessPoolExecutor(4) as pool:
            for name,row in rows.items():
                if not (OUT/(name+".npz")).exists():
                    evaluate(pool,plan,row,name,policy)
    result = summarize(OUT,rows,plan,policy)
    if manifest()!=inputs:
        raise ValueError("运行时版本变化")
    if mode=="score":
        write_json(OUT/"summary.json",result)
    elif result!=read(OUT/"summary.json"):
        raise ValueError("逐项重算不一致")
    print(result["selected"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["seal","bank","score","audit"])
    run(parser.parse_args().mode)
