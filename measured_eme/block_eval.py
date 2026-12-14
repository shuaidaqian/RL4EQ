"""相同空气波形、等开销、相同数据位置的导频布局开发对照。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .blocks import BlockReceiver, Layout
from .observations import DATA, ROOT, digest
from .recording import prepare


def receivers(plan, prior, noise):
    for count in plan["clusters"]:
        layout = Layout.clusters(count)
        for mode in plan["modes"]:
            for history in plan["history"]:
                yield (count,mode,history), (layout,BlockReceiver(layout, prior, mode, history, noise))


def score(detectors, stream, q, session):
    rows = []
    common = np.logical_and.reduce([layout.data for layout, _ in detectors.values()])
    if not common.any():
        raise ValueError("无公共数据位置")
    for index, (tx, rx) in enumerate(stream):
        calls = []
        for key, (layout, model) in detectors.items():
            known = tx[layout.pilots]
            t = time.perf_counter()
            z, residual = model.step(rx,known)
            ms = 1000*(time.perf_counter()-t)
            calls.append((key,layout,z>0,residual,ms,model.weight))
        for (count, mode, hist), layout, dec, residual, ms, weight in calls:
            errors = dec != (tx>0)
            rows.append(dict(session=session,q=q,frame=index,clusters=count,mode=mode,history=hist,
                             errors=int(errors[layout.data].sum()),bits=int(layout.data.sum()),
                             matched_errors=int(errors[common].sum()),matched_bits=int(common.sum()),
                             residual=residual,ms=ms,weight=weight))
    return rows


def finish(plan, rows, protocol, output, **metadata):
    import sys
    import scipy
    items = {}
    for r in rows:
        key = tuple(r[k] for k in ("session","q","clusters","mode","history"))
        items.setdefault(key,[]).append(r)
    summary = []
    for (s,q,c,m,h), group in items.items():
        errors = sum(r["errors"] for r in group)
        matched = sum(r["matched_errors"] for r in group)
        summary.append(dict(session=s,q=q,clusters=c,mode=m,history=h,errors=errors,
                            ber=errors/sum(r["bits"] for r in group),matched_errors=matched,
                            matched_ber=matched/sum(r["matched_bits"] for r in group),
                            median_ms=float(np.median([r["ms"] for r in group])),
                            max_residual=max(r["residual"] for r in group)))
    inputs = [protocol, DATA/"maps.npz", DATA/"sources.json", *sorted(Path(__file__).parent.glob("*.py"))]
    out = dict(status="completed",purpose="development",protocol=plan,
               hashes={x.relative_to(ROOT).as_posix():digest(x) for x in inputs},
               versions=[sys.version.split()[0],np.__version__,scipy.__version__],
               row_count=len(rows),results=summary,**metadata)
    output.mkdir(parents=True)
    with (output/"frames.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False)+"\n")
    (output/"summary.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
                                       encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = ROOT/"docs/protocols/eme_blocks_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    if args.output.exists():
        raise FileExistsError(args.output)
    sync, _, noise, wave, ref = prepare()
    rows = []
    with np.load(DATA/"maps.npz") as maps:
        for q in plan["weights"]:
            detectors = dict(receivers(plan,maps[f"train_q{q}"],noise))
            rows.extend(score(detectors,zip(ref,wave,strict=True),q,"10k"))
            print(q,len(rows),flush=True)
    finish(plan,rows,protocol,args.output,sync=sync)


if __name__ == "__main__":
    main()
