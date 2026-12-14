"""以相同捕获、相同计算方法评估公共频偏与统计先验的联合校准。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .block_eval import finish
from .blocks import Layout
from .calibrate import CalibratedReceiver
from .observations import DATA, ROOT, digest, files
from .onset import aligned


def methods(plan, rate, priors, noise):
    layout = Layout.clusters(4)
    for m,seconds,freq in plan["arms"]:
        receiver = CalibratedReceiver(layout,priors,m,noise,rate,seconds=seconds,frequency=freq)
        yield (m,seconds,freq), receiver


def session(plan,rate,hit,ref,wave):
    layout = Layout.clusters(4)
    with np.load(DATA/("maps.npz" if rate == 10 else "fast.npz")) as maps:
        priors = [maps[f"train_q{q}" if rate == 10 else f"train_{rate}_q{q}"] for q in (1,2)]
    all_models = dict(methods(plan,rate,priors,hit["noise"]))
    for i,(x,y) in enumerate(zip(ref,wave,strict=True)):
        outputs = []
        for key,r in all_models.items():
            pilot = x[layout.pilots]
            t = time.perf_counter()
            z,res = r.step(y,pilot)
            ms = (time.perf_counter()-t)*1000
            outputs.append((key,z,res,ms,r.diagnostic()))
        for (m,seconds,freq),z,res,ms,diag in outputs:
            errors = int(np.count_nonzero((z[layout.data]>0) != (x[layout.data]>0)))
            bits = int(layout.data.sum())
            yield dict(session=f"{rate}k",frame=i,clusters=4,q="fixed" if m=="exp" else "mix",
                       mode=m+("_cfo" if freq else "_zero"),history=seconds,ms=ms,
                       errors=errors,bits=bits,matched_errors=errors,matched_bits=bits,
                       residual=res,**diag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = ROOT/"docs/protocols/eme_calibrate_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    paths = {entry["name"]:path for entry,path in files("zenodo")}
    rows, sync = [], {}
    for rate in plan["rates"]:
        hit, ref, data = aligned(paths,rate)
        sync[str(rate)] = hit
        rows.extend(session(plan,rate,hit,ref,data["early"]))
        print(rate,len(rows),flush=True)
    finish(plan,rows,protocol,args.output,sync=sync,fast_sha256=digest(DATA/"fast.npz"))


if __name__ == "__main__":
    main()
