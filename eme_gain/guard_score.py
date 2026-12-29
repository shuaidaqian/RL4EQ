"""所有开关和在线输出落盘后，独立用源记录复算逐位误码及并行接收一致性。"""
import argparse
from hashlib import sha256

import numpy as np

from eme_transition import real
from eme_transition.train import LAYOUT,digest,read,verify_git,write_json
from . import guard_input as prep,transfer as old

OUTPUT = prep.OUT/"summary.json"


def reference(k,is_raw):
    """仅评分程序能读取数据位置上的发送符号。"""
    if is_raw:
        item = next(row for row in real.load() if row["id"]==k)
        f = real.Front(item)
        data = np.stack([real.source(f.tx,i,i+1024)[LAYOUT.data]
                         for i in range(real.HEADER,real.HEADER+1024*f.frames,1024)])
        tx = data[None,None,None]
    else:
        with np.load(old.STORE/(k+".npz"),allow_pickle=False) as f:
            x = f["tx"][read(old.PLAN)["acquisition"]*1024:].reshape(2,64,1024)
        tx = x[None,:,None,:,LAYOUT.data]
    return np.packbits(tx>0,axis=-1)


def check_live(k,w,flag,live,is_raw):
    path = prep.CACHE/("live_"+k+".npz")
    if digest(path)!=live["sha256"]:
        raise ValueError("现场复播的判决文件变化")
    with np.load(path,allow_pickle=False) as f:
        bits = f["decisions"]
    stop = 1 if is_raw else w.shape[2]
    chosen = w[:,:,:stop]
    expected = chosen^reference(k,is_raw)
    if (not np.array_equal(bits,expected) or live["frames"]!=chosen.size//96
            or live["active"]!=int(flag[:,:,:stop].sum())
            or [prep.hash_array(b) for b in bits.reshape(-1,*bits.shape[-2:])]!=live["streams"]):
        raise ValueError("独立双路接收未逐位复现选择结果")
    return int(bits.size*8)


def series(k,meta,live,raw,earlier,raw_src):
    target = (old.OBS if raw else old.OUT)/(k+".npz")
    if digest(target)!=earlier["sha256"]:
        raise ValueError("原输入的判决归档变化")
    with np.load(prep.SAVE/target.name,allow_pickle=False) as f:
        active = f["active"]
    with np.load(target,allow_pickle=False) as f:
        wrong = f["wrong"]
        if not raw and not np.array_equal(f["noise"],meta["noise"]):
            raise ValueError("原估噪与新回放不同")
    if raw:
        wrong = wrong[None,None]
    a,b = wrong[:,:,:,0],wrong[:,:,:,2]
    if active.shape!=a.shape[:-1] or active.dtype!=bool or list(active.shape)!=meta["shape"]:
        raise ValueError("会话或条件数量不对应")
    picked = np.where(active[...,None],b,a)
    out = dict(source=meta["source"],reference=earlier["sha256"],picked=prep.hash_array(picked))
    if k in live:
        out["live_bits"] = check_live(k,picked,active,live[k],raw)
    e = np.stack([np.unpackbits(u,axis=-1).sum(-1,dtype=np.int32) for u in (a,b,picked)],axis=3)
    if raw:
        times = [x["sample"]//1024 for x in raw_src[k]["events"]]
        ix = np.concatenate([t+np.arange(16) for t in times])
        late = ix+16
    else:
        ix,late = np.arange(32,48),np.arange(48,64)
    for name,window in (("all",np.arange(e.shape[-1])),("early",ix),("late",late)):
        z = e[...,window]
        count = z.sum((0,1,4),dtype=np.int64)
        on = active[...,window].sum((0,1,3))
        if raw and name!="late":
            prev = earlier["errors" if name=="all" else "early"]
            if not np.array_equal(count[:,:2],np.array(prev)[:,[0,2]]):
                raise ValueError("实录主窗或对照条件与此前不符")
        if not raw and name=="early" and not np.array_equal(count[:,:2],np.array(earlier["counts"])[:,[0,2]]):
            raise ValueError("合成主窗不符")
        out[name] = dict(errors=count.tolist(),active=on.tolist(),frames=z.shape[0]*z.shape[1]*z.shape[-1])
        if not raw:
            out[name]["by_snr"] = z.sum((1,4),dtype=np.int64).tolist()
    return out


def summary(inputs):
    tasks = prep.check_choices(inputs)
    live = read(prep.LIVE)
    if live["inputs"]!=inputs or live["choices"]!=digest(prep.CHOICES):
        raise ValueError("独立接收与开关记录不对应")
    previous = {k:read(p/"summary.json")["rows"] for k,p in (("sim",old.OUT),("raw",old.OBS))}
    raw_src = read(old.change.OBS/"summary.json")["rows"]
    if set(live["rows"])!={next(iter(previous["sim"])),*previous["raw"]}:
        raise ValueError("现场逐位复核覆盖不足")
    rows = {k:series(k,r,live["rows"],r["source"]=="raw",previous[r["source"]][k],raw_src)
            for k,r in tasks.items()}
    out = dict(rows=rows,live_bits=sum(r.get("live_bits",0) for r in rows.values()),
               live=digest(prep.LIVE),modes=["sp","pilot","guard"])
    for kind in ("sim","raw"):
        group = [r for r in rows.values() if r["source"]==kind]
        out[kind] = {}
        for window in ("all","early","late"):
            d = np.array([r[window]["errors"] for r in group])
            a = np.array([r[window]["active"] for r in group])
            size = sum(r[window]["frames"] for r in group)
            out[kind][window] = dict(frames=size,bits=768*size,errors=d.sum(0).tolist(),
                                      selected=a.sum(0).tolist(),
                                      wins=(d[:,:,0]>d[:,:,2]).sum(0).tolist(),
                                      ties=(d[:,:,0]==d[:,:,2]).sum(0).tolist())
            if kind=="sim":
                out[kind][window]["by_snr"] = np.array([r[window]["by_snr"] for r in group]).sum(0).tolist()
    return out


def run(mode):
    files = prep.manifest()
    if read(prep.LOCK)!=files:
        raise ValueError("封存版本变化")
    verify_git([*files,*(p.relative_to(prep.ROOT).as_posix() for p in
                          (prep.LOCK,prep.FIT,prep.CHOICES,prep.LIVE))])
    report = summary(files)
    if files!=prep.manifest():
        raise ValueError("源文件变化")
    if mode=="score":
        write_json(OUTPUT,report)
    elif read(OUTPUT)!=report:
        raise ValueError("复算不同")
    print(report["live_bits"],"位独立双路接收与选择结果完全一致")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("score","audit"))
    run(cli.parse_args().mode)
