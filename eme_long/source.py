"""核对完整双站长探测，隔离旧片头、发射参考和新接收样本。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256, sha512
from time import sleep
from urllib.request import Request, urlopen

import numpy as np

from eme_chirp.extract import key
from eme_october import run as previous
from eme_october.catalog import BASE, fetch, ROOT
from eme_october.extract import FS, RATE, CARRIER, SKY, ideal
from eme_transition.train import digest, git_head, read, verify_git, write_json
from . import tune

PLAN = ROOT/"docs/protocols/eme_long01.json"
LOCK = PLAN.with_suffix(".source.lock.json")
ARCHIVE = ROOT/"docs/results/eme_long_tracks01"
RAW = ROOT/"artifacts/eme_long_raw01"
TRACKS = ROOT/"artifacts"/ARCHIVE.name
LENGTH, Q = 3000000,2707


def records():
    plan = read(PLAN)
    items = [x for x in read(SKY)["chosen"] if "fzc50000-l3000000-q2707-60sec-4x" in x["tx"]]
    if [r["stamp"] for r in items]!=plan["stamps"] or len({r["tx"] for r in items})!=1:
        raise ValueError("长录波取段与清单不符")
    return items


def old(row):
    return previous.OUT/(key(row["stamp"])+".json")


def manifest():
    if (previous.manifest()!=read(previous.OUT/"run.json")["inputs"]
            or tune.manifest()!=read(tune.LOCK)):
        raise ValueError("片头或既有接收机版本变化")
    return tune.hashes([PLAN,tune.LOCK,previous.OUT/"run.json",SKY,ROOT/"eme_long/source.py",
                        ROOT/"eme_long/extract.py",*[old(r) for r in records()]])


def name(meta):
    if not meta.endswith(".sigmf-meta") or ".." in meta or meta.startswith(("/","\\")):
        raise ValueError("文件名不合法")
    return meta[:-4]+"data"


def download(meta, prefix):
    rel = name(meta)
    path = RAW/rel
    if rel!=prefix["name"] or digest(fetch(meta))!=prefix["meta"]:
        raise ValueError("与旧元数据不一致")
    header = read(fetch(meta))
    g, capture = header["global"],header["captures"]
    if (g["core:sample_rate"]!=FS or g["core:datatype"]!="ci16_le" or len(capture)!=1
            or capture[0]["core:sample_start"]!=0 or capture[0]["core:frequency"]!=CARRIER
            or capture[0]["core:datetime"]!=prefix["capture"]):
        raise ValueError("采样配置或时间戳不一致")
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".partial")
    with urlopen(Request(BASE+rel,method="HEAD"),timeout=80) as res:
        size = int(res.headers["Content-Length"])
    if size % 4 or not 240*FS*4 <= size <= 270*FS*4:
        raise ValueError("记录标称长度不符")
    if not path.exists():
        for trial in range(6):
            offset = temp.stat().st_size if temp.exists() else 0
            if offset==size:
                break
            try:
                req = Request(BASE+rel,headers={"Range":f"bytes={offset}-"}) if offset else Request(BASE+rel)
                with urlopen(req,timeout=120) as res:
                    if res.status==206:
                        if res.headers.get("Content-Range")!=f"bytes {offset}-{size-1}/{size}":
                            raise ValueError("服务器返回错误分段")
                    elif res.status==200:
                        offset = 0
                    else:
                        raise OSError("下载未成功")
                    with temp.open("ab" if offset else "wb") as f:
                        while buf:=res.read(1024*1024):
                            f.write(buf)
                if temp.stat().st_size==size:
                    break
                raise OSError("下载被截断")
            except OSError:
                if trial==5:
                    raise
                sleep(3**min(trial,3))
        if temp.stat().st_size!=size:
            raise ValueError("文件长度不符")
        temp.rename(path)
    if path.stat().st_size!=size:
        raise ValueError("本地长度变化")
    with path.open("rb") as f:
        if sha256(f.read(prefix["seconds"]*FS*4)).hexdigest()!=prefix["sha256"]:
            raise ValueError("与旧片头不符")
    if "core:sha512" in g:
        code = sha512()
        with path.open("rb") as f:
            while buf:=f.read(1024*1024):
                code.update(buf)
        if code.hexdigest()!=g["core:sha512"]:
            raise ValueError("公开的文件摘要不符")
    return dict(name=rel,bytes=size,sha256=digest(path),meta=prefix["meta"],capture=prefix["capture"],
                prefix_seconds=prefix["seconds"],prefix_sha256=prefix["sha256"])


def samples(log):
    p = RAW/log["name"]
    if p.stat().st_size!=log["bytes"] or digest(p)!=log["sha256"]:
        raise ValueError("录波内容变化")
    return np.memmap(p,dtype="<i2",mode="r").reshape(-1,2)


def verify_reference(meta, entry):
    g = read(fetch(meta))["global"]
    params = {"tx:period_samples":FS*60,"tx:repeats":4,"zc:chip_rate":RATE,"zc:length":LENGTH,
              "zc:root":Q,"zc:samples_per_chip":5,"zc:pulse_shape":"rect"}
    if any(g[k]!=v for k,v in params.items()) or entry["bytes"]!=240*FS*4:
        raise ValueError("发射配置错误")
    raw = samples(entry)
    error = 0.
    first = (raw[0,0]+1j*raw[0,1])/32767
    for s in range(240):
        col = raw[s*FS:(s+1)*FS].reshape(-1,5,2)
        if not np.all(col==col[:,:1]):
            raise ValueError("非矩形脉冲")
        x = (col[:,0,0]+1j*col[:,0,1])/32767
        ref = ideal(s*RATE+np.arange(RATE),LENGTH,Q)
        error = max(error,float(np.max(abs(x-first*ref))))
    if error>1e-4:
        raise ValueError("完整相位序列与四次连续发射不符")
    return dict(**params,max_error=error)


def run(mode):
    inputs = manifest()
    if mode=="seal":
        write_json(LOCK, inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("采集版本变化")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    ARCHIVE.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    if not (ARCHIVE/"run.json").exists():
        write_json(ARCHIVE/"run.json",dict(inputs=inputs,commit=git_head()))
    if read(ARCHIVE/"run.json")["inputs"]!=inputs:
        raise ValueError("采集摘要不符")
    rows = records()
    tx = rows[0]["tx"]
    first = read(old(rows[0]))["tx"]
    if mode=="fetch":
        log = download(tx,first)
        reference = verify_reference(tx,log)
        print("完整发射参考",reference["max_error"],flush=True)
        loaded = {}
        with ThreadPoolExecutor(2) as pool:
            todo = {}
            for r in rows:
                saved = read(old(r))
                if first!=saved["tx"] or saved["geo"]!=r["geo"]:
                    raise ValueError("旧发射参考或几何不一致")
                for m,p in zip(r["rx"],saved["receivers"],strict=True):
                    todo[pool.submit(download,m,p)] = m
            for job in as_completed(todo):
                item = todo[job]
                loaded[item] = job.result()
                print(len(loaded),item,flush=True)
        result = dict(tx=log,check=reference,rx=dict(sorted(loaded.items())))
        catalog = ARCHIVE/"files.json"
        if catalog.exists() and read(catalog)!=result:
            raise ValueError("重复下载摘要不符")
        if not catalog.exists():
            write_json(catalog,result)
    else:
        from .extract import extract
        extract(rows,read(ARCHIVE/"files.json"),read(PLAN))
    if manifest()!=inputs:
        raise ValueError("采集过程版本变化")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["seal","fetch","extract"])
    run(parser.parse_args().mode)
