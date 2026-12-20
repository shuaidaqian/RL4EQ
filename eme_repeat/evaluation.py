"""预先登记的同源复测。仅传已知导频，全部接收机提交决策后评分。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_frequency.grid import GridReceiver
from eme_geometry.development import codes, variant
from eme_geometry.law import learn, rank_for, width
from eme_moments.experiment import ROOT, decode, read, validate
from eme_native.build import LIBRARY
from eme_native.kernel import libraries
from eme_zenodo.archive import SPLIT, CATALOG, items
from eme_zenodo.front import transmitter, labels, observe, downsample
from measured_eme.blocks import Layout
from measured_eme.observations import digest
from measured_eme.recording import N, matched
from .capture import PLAN as CAPTURE, candidates, probe, segment


PLAN = ROOT/"docs/protocols/eme_repeat_eval01.json"
LOCK = PLAN.with_suffix(".lock.json")


def manifest(plan):
    hashes = codes(PLAN)
    paths = [CAPTURE,SPLIT,CATALOG,ROOT/plan["preflight"]]
    for name in ("eme_repeat","eme_zenodo"):
        paths.extend((ROOT/name).glob("*.py"))
    for path in paths:
        hashes[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return dict(sorted(hashes.items()))


def records(plan):
    info = read(ROOT/plan["preflight"])
    if info["plan"] != read(CAPTURE):
        raise ValueError("头部方案不一致")
    slots = candidates(info["plan"])
    expected = [(s,t) for s,times in slots.items() for t in times]
    rows = info["rows"]
    if expected != [(r["session"],r["offset"]) for r in rows]:
        raise ValueError("时段集合已变")
    for rate in plan["rates"]:
        group = [r for r in rows if r["rate"]==rate]
        observed = dict(slots=len(group),files=len({r["session"] for r in group}),
                        frames=sum(r["frames"] for r in group),complete=sum(r["complete"] for r in group))
        if observed != plan["expected"][str(rate)]:
            raise ValueError("捕获数量不匹配")
        if rank_for(learn(rate,width(plan["width_key"])))!=plan["ranks"][str(rate)]:
            raise ValueError("时间基选择与协议不符")
    if any(r["status"]!="captured" or r["last_search"]>r["header_stop"] for r in rows):
        raise ValueError("头部越界或捕获未通过")
    return rows


def decide(rate, noise, bandwidth, rank, options, y, pilots):
    if options.get("original"):
        m = GridReceiver(rate,noise,factor=rate//10,strength=.5)
    else:
        m = variant(rate,noise,bandwidth,rank,options)
    z,d = decode(m,y,pilots)
    d["beta"] = m.refiner.strength
    return z,d


def submit_and_score(plan, row, y, tx, size, pool):
    rate = row["rate"]
    ix = np.arange(N,(row["frames"]+1)*N).reshape(-1,N)
    layout = Layout.clusters(4)
    pilots = labels(tx,size,ix[:,layout.pilots])
    target = width(plan["width_key"])
    rank = plan["ranks"][str(rate)]
    tasks = [pool.submit(decide,rate,row["noise"],target,rank,opt,y,pilots)
             for opt in plan["arms"].values()]
    outputs = [t.result() for t in tasks]
    truth = labels(tx,size,ix[:,layout.data])>0
    baseline = outputs[0][0]!=truth
    for z,d in outputs:
        wrong = z!=truth
        d["errors"] = wrong.sum(1)
        d["first"] = wrong[:,:192].sum(1)
        d["ref_only"] = (baseline & ~wrong).sum(1)
        d["arm_only"] = (wrong & ~baseline).sum(1)
    return np.stack([d for _,d in outputs])


def receive(plan, row, tx, size, raw, pool):
    sub = segment(raw,row["offset"])
    header = labels(tx,size,np.arange(N))
    new = probe(read(CAPTURE),sub,row["rate"],header,len(tx)//size)
    for k,v in new.items():
        same = np.isclose(v,row[k],rtol=1e-10,atol=1e-12) if isinstance(v,float) else v==row[k]
        if not same:
            raise ValueError(f"已知头部复核未通过 {k}")
    if set(new) != set(row)-{"session","offset","rate"}:
        raise ValueError("预检字段缺失")
    start = row["origin"]
    n = (1+row["frames"])*N
    band = downsample(sub,start,start+row["k"]*n)
    y = matched(band,row["k"],0,row["common_hz"],n)[N:].reshape(-1,N)/row["rms"]
    return submit_and_score(plan,row,y,tx,size,pool),sha256(y.tobytes()).hexdigest()


def stats(data):
    err = int(data["errors"].sum())
    gained = int(data["arm_only"].sum())
    lost = int(data["ref_only"].sum())
    return dict(bits=768*data.size,errors=err,ber=err/(768*data.size),
                geometry_only=lost,other_only=gained,saved=gained-lost)


def summarize(plan, groups):
    result = {}
    for rate in plan["rates"]:
        subset = [(r,d) for r,d in groups if r["rate"]==rate]
        names = sorted({r["session"] for r,d in subset})
        total = {}
        for k,name in enumerate(plan["arms"]):
            def select(rows):
                return stats(np.concatenate([d[k] for r,d in rows]))
            all_rows = select(subset)
            complete = select([(r,d) for r,d in subset if r["complete"]])
            per_file = {s:select([(r,d) for r,d in subset if r["session"]==s]) for s in names}
            first = stats(np.stack([d[k,:1] for r,d in subset]))
            last5 = stats(np.stack([d[k,-5:] for r,d in subset]))
            total[name] = dict(all=all_rows,complete=complete,files=per_file,first=first,last5=last5)
        result[str(rate)] = total
    return result

def check(folder):
    run = read(folder/"run.json")
    plan = read(PLAN)
    if run["inputs"]!=read(LOCK) or run["plan"]!=plan or manifest(plan)!=run["inputs"]:
        raise ValueError("归档与协议或冻结输入不符")
    audit = read(folder/"audit.json")
    groups = []
    hashes = set()
    for row, log in zip(records(plan),audit,strict=True):
        key = f"{row['session']}_{row['offset']}"
        path = folder/f"{key}.npz"
        if key!=log["key"] or digest(path)!=log["sha256"] or log["received"] in hashes:
            raise ValueError("记录顺序、摘要异常或波形重复")
        hashes.add(log["received"])
        with np.load(path,allow_pickle=False) as fp:
            data = fp["data"]
        if data.shape != (len(plan["arms"]),row["frames"]):
            raise ValueError("评分帧数有误")
        validate(data)
        for k,(name,kw) in enumerate(plan["arms"].items()):
            if not np.all(data["beta"][k]==kw.get("strength",.5)):
                raise ValueError("固定权重错误")
            if name in ("local","online","light","strong"):
                if data[k,0]["arm_only"] or data[k,0]["ref_only"]:
                    raise ValueError("首帧与历史无关，判决应相同")
            if name in ("online","light","strong"):
                np.testing.assert_allclose(data[k]["hz"],data[0]["hz"],atol=1e-9)
        groups.append((row,data))
    return summarize(plan,groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    plan = read(PLAN)
    rows = records(plan)
    codeset = manifest(plan)
    if args.seal:
        write_json(LOCK,codeset)
        return
    if read(LOCK)!=codeset or args.workers<1:
        raise ValueError("协议摘要或进程数异常")
    paths = [*codeset, LOCK.relative_to(ROOT).as_posix()]
    subprocess.run(["git","ls-files","--error-unmatch","--",*paths],cwd=ROOT,check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["git","diff","--exit-code","HEAD","--",*paths],cwd=ROOT,check=True)
    fft = Path(libraries()[0]._name)
    out = ROOT/"docs/results"/plan["experiment"]
    out.mkdir(parents=True)
    write_json(out/"run.json",dict(plan=plan,commit=git_head(),inputs=codeset,
                                  binaries={p.name:digest(p) for p in (LIBRARY,fft)}))
    audit = []
    with ProcessPoolExecutor(args.workers) as pool:
        for item in items():
            visits = [r for r in rows if r["session"]==item["session"]]
            if not visits:
                continue
            tx,size = transmitter(item)
            raw = observe(item)
            for row in visits:
                key = f"{row['session']}_{row['offset']}"
                data,waveform = receive(plan,row,tx,size,raw,pool)
                validate(data)
                path = out/f"{key}.npz"
                np.savez_compressed(path,data=data)
                audit.append(dict(key=key,received=waveform,sha256=digest(path)))
                print(key,len(audit),flush=True)
    write_json(out/"audit.json",audit)
    write_json(out/"summary.json",check(out))


if __name__=="__main__":
    main()
