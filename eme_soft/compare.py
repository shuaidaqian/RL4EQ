"""逐会话配对评价，固定方案的保留组回放使用独立入口。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from eme_stockert.archive import load, ROOT
from eme_stockert.front import Front
from eme_tail.replay import hashes
from measured_eme.observations import digest, files
from measured_eme.onset import aligned
from .online import Setting, StreamingReceiver


def provenance(protocol):
    sources = hashes(protocol)
    sources.update({f"eme_soft/{p.name}":digest(p) for p in Path(__file__).parent.glob("*.py")})
    return sources


def model_bank(plan,rate,noise):
    if asdict(Setting())!=plan["default"]:
        raise ValueError("默认接收参数不同于登记值")
    return {k:StreamingReceiver(rate,noise,Setting(**kw)) for k,kw in plan["arms"].items()}


def paired(plan,name,rate,noise,stream):
    bank = model_bank(plan,rate,noise)
    layout = bank["online"].layout
    first = np.flatnonzero(layout.data)<256
    for frame,(x,y) in enumerate(stream):
        pilot = x[layout.pilots]
        dec = {k:m.step(y,pilot) for k,m in bank.items()}
        truth = x[layout.data]>0
        ref = (dec["online"][0]>0)!=truth
        for k,(z,diag) in dec.items():
            miss = (z>0)!=truth
            yield dict(session=name,rate=rate,frame=frame,arm=k,bits=len(z),
                       errors=int(miss.sum()),first=int(miss[first].sum()),
                       online_only=int((ref&~miss).sum()),arm_only=int((miss&~ref).sum()),**diag)


def results(rows):
    by = {}
    for r in rows:
        by.setdefault((r["session"],r["rate"],r["arm"]),[]).append(r)
    out = []
    for (s,r,k),part in by.items():
        if [x["frame"] for x in part]!=list(range(len(part))):
            raise ValueError("存档缺帧")
        bits = sum(x["bits"] for x in part)
        errors = sum(x["errors"] for x in part)
        delta = np.array([x["arm_only"]-x["online_only"] for x in part])
        out.append(dict(session=s,rate=r,arm=k,bits=bits,errors=errors,ber=errors/bits,
                        first=sum(x["first"] for x in part),first_frame=part[0]["errors"],
                        wins=int((delta>0).sum()),losses=int((delta<0).sum()),saved=int(delta.sum()),
                        p95_ms=float(np.percentile([x["ms"] for x in part],95)),
                        max_residual=max(x["residual"] for x in part)))
    return out


def run(plan,name,source):
    if isinstance(name,int):
        hit,x,y = aligned(source,name,remove_sidelobe=True)
        return list(paired(plan,f"zenodo_{name}",name,hit["noise"],zip(x,y["early"],strict=True)))
    front = Front(source)
    stream = ((x,y["both"]) for x,y in front.stream())
    return list(paired(plan,name,50,front.noise["both"],stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True)
    protocol = ROOT/"docs/protocols/eme_memory_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    split = json.loads((ROOT/"docs/protocols/eme_stockert_split01.json").read_text(encoding="utf8"))
    if plan["sessions"]!=split["development"]:
        raise ValueError("未按开发划分")
    codes = provenance(protocol)
    sessions = {s["id"]:s for s in load()}
    paths = {item["name"]:p for item,p in files("zenodo")}
    jobs = [(r,paths) for r in plan["rates"] if r!=50]+[(s,sessions[s]) for s in plan["sessions"]]
    rows = []
    with ProcessPoolExecutor(3) as pool, (output/"frames.jsonl").open("x",encoding="utf8",newline="\n") as f:
        tasks = [pool.submit(run,plan,k,source) for k,source in jobs]
        for job in tasks:
            part = job.result()
            rows.extend(part)
            for row in part:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
            print(part[0]["session"],len(rows),flush=True)
    report = dict(status="completed",purpose="development",protocol=plan,row_count=len(rows),
                  hashes=codes,results=results(rows))
    (output/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
                                       encoding="utf8")


if __name__=="__main__":
    main()
