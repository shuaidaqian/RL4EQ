"""跨日回放固定训练候选。仅评分端持有窗口、真值和扰动设置。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from eme_change import run as dev
from eme_change.run import (ROOT, LAYOUT, RULE, acquisition_noise, bank, digest, index, pair, process,
                            read,score,tune,validate,verify_git,write_json)
from eme_recovery import run as recovery
from eme_recovery.analysis import sign_tests
from eme_transition import benchmark

PLAN = ROOT/"docs/protocols/eme_switching01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem
SELECTED = dev.OUT/"summary.json"


def manifest():
    if dev.manifest()!=read(dev.LOCK) or recovery.manifest()!=read(recovery.LOCK):
        raise ValueError("接收机或检验版本变化")
    if read(SELECTED)["selected"]!="independent":
        raise ValueError("开发候选不一致")
    return tune.hashes([PLAN,dev.LOCK,recovery.LOCK,SELECTED,benchmark.POLICY,RULE,
                        ROOT/"eme_switching/run.py"])


def group(i):
    return (i+np.arange(6))%3


def replay(pool,name,item,i,plan,policy):
    src = STORE/(name+".npz")
    if digest(src)!=item["sha256"]:
        raise ValueError("输入与预定刺激不一致")
    with np.load(src,allow_pickle=False) as z:
        tx,signal,unit = z["tx"],z["signal"],z["noise"]
    first = plan["acquisition"]*1024
    x = tx[first:].reshape(6,160,1024)
    ns,logs = [],[]
    cut = plan["event_frame"]
    for db in plan["snrs"]:
        wave = signal+unit*10**(-db/20.)
        noise = acquisition_noise(tx[:2560],wave[:2560],581)
        ns.append(noise)
        beta = policy["discount"]["shared"][index(noise,policy["centers"])]
        frames = wave[first:].reshape(x.shape)
        # 所有工作进程均从窗口首样本独立初始化。
        tasks = []
        for j,offset in enumerate(plan["offsets"]):
            spec = dict(plan,acquisition=0,frames=160,event_index=offset)
            amplitude = plan["amplitudes"][group(i)[j]]
            cases = [frames[j]]+[pair(spec,frames[j].ravel(),f)[1] for f in (amplitude,-amplitude)]
            pilots = x[j][:,LAYOUT.pilots].copy()
            tasks.append([[pool.submit(process,a,item["span"],read(RULE),noise,beta,w,pilots)
                           for a in plan["arms"]] for w in cases])
        complete = [[[job.result() for job in jobs] for jobs in cases] for cases in tasks]
        windows = []
        for j,cases in enumerate(complete):
            triplet = []
            for arms in cases:
                for (b,_),(u,_) in zip(arms,cases[0],strict=True):
                    if not np.array_equal(b[:cut],u[:cut]) or not np.array_equal(b[0],arms[0][0][0]):
                        raise ValueError("首帧或未扰动前判决不一致")
                triplet.append(score([(np.unpackbits(b,axis=-1).astype(bool),s) for b,s in arms],
                                     x[j][:,LAYOUT.data]>0))
            windows.append(np.stack(triplet))
        logs.append(np.stack(windows))
        print(name,db,"完成",flush=True)
    result = np.stack(logs)
    validate(result)
    tmp = OUT/(name+".pending")
    with tmp.open("wb") as f:
        np.savez_compressed(f,data=result,noise=ns)
    tmp.rename(OUT/(name+".npz"))


def compute(e,plan,dates):
    # 轨迹、档位、窗口、扰动条件、算法、时间。
    natural = e[:,:,:,0]
    def totals(l,r):
        parts = []
        for j,offset in enumerate(plan["offsets"]):
            t = plan["event_frame"]+int(offset>0)
            parts.append(e[:,:,j,:,:,t+l:t+r].sum(-1))
        return np.stack(parts,axis=2)
    first = totals(0,15)
    act = first[:,:,:,1:].sum(3)
    loss = act-2*first[:,:,:,0]
    per = act[...,0]-act[...,1]
    samples = np.stack([group(i) for i in range(len(e))])
    effects,stats = {},{}
    base = 2*15*768
    for k,amp in enumerate(plan["amplitudes"]):
        mask = samples==k
        if not np.all(mask.sum(1)==2):
            raise ValueError("各轨迹内的幅度不均衡")
        effects[f"step_{amp}"] = (per*mask[:,None,:]).sum((1,2))/(4*2*base)
        x = first.transpose(0,2,1,3,4)[mask]
        stats[str(amp)] = (x.mean(0)/(15*768)).tolist()
    effects["old"] = (act[...,2]-act[...,1]).sum((1,2))/(4*6*base)
    effects["extra"] = (loss[...,0]-loss[...,1]).sum((1,2))/(4*6*base)
    windows = {}
    for l,r in [(0,1),(1,4),(4,8),(8,15),(15,32),(32,64)]:
        windows[f"{l+1}-{r}"] = (totals(l,r).mean((0,2))/(768*(r-l))).tolist()
    by_day = {}
    for day in sorted(set(dates.tolist())):
        by_day[day] = dict(natural=(natural[dates==day].mean((0,2,4))/768).tolist(),
                           first15=(first[dates==day].mean((0,2))/(15*768)).tolist())
    return dict(tests=sign_tests(effects,dates),by_day=by_day,by_amplitude=stats,
                natural=(natural.mean((0,2,4))/768).tolist(),
                first15=(first.mean((0,2))/(15*768)).tolist(),windows=windows)


def summarize(rows,plan,policy):
    data,archive = [],{}
    for i,name in enumerate(rows):
        path = OUT/(name+".npz")
        with np.load(path,allow_pickle=False) as pack:
            a,n = pack["data"],pack["noise"]
        validate(a)
        expected = np.asarray(policy["discount"]["shared"])[index(n,policy["centers"])]
        if (a.shape!=(4,6,3,3,160) or not np.all(a["beta"][:,:,:,:2]==expected[:,None,None,None,None])
                or not np.all(a["beta"][:,:,:,2]==.5) or not np.all(a[...,:80]==a[:,:,:1,:,:80])):
            raise ValueError("完整性、折扣或前缀一致性失败")
        data.append(a["errors"].copy())
        archive[name] = dict(sha256=digest(path),noise=n.tolist(),
                             amplitudes=np.array(plan["amplitudes"])[group(i)].tolist())
    dates = np.array([s[:8] for s in rows])
    if len(dates)!=21 or len(set(dates.tolist()))!=5:
        raise ValueError("日期不完整")
    return dict(rows=archive,**compute(np.stack(data),plan,dates))


def run(mode):
    plan,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("封存方案变化")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    seq = benchmark.sources(plan)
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
    policy = read(benchmark.POLICY)["policy"]
    if mode=="score":
        with ProcessPoolExecutor(4) as pool:
            for i,(name,item) in enumerate(rows.items()):
                if not (OUT/(name+".npz")).exists():
                    replay(pool,name,item,i,plan,policy)
    result = summarize(rows,plan,policy)
    if manifest()!=inputs:
        raise ValueError("运行中版本变化")
    if mode=="score":
        write_json(OUT/"summary.json",result)
    elif result!=read(OUT/"summary.json"):
        raise ValueError("逐帧核对失败")
    print([k for k,v in result["tests"].items() if v["supported"]])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["seal","bank","score","audit"])
    run(p.parse_args().mode)
