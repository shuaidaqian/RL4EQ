"""四档实测开发回放。隔离导频决定的慢变量和同帧短时复状态更新。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from eme_tail.model import PilotModel, prior_bank
from eme_tail.detect import Detector
from eme_tail.replay import development, hashes
from measured_eme.observations import ROOT, digest
from .state import Smoother, detect, symbols


class Receiver:
    def __init__(self, rate, noise, priors, *, rank=4, hazard=.02, layout=None):
        self.model = PilotModel(rate,noise,priors,layout=layout,hazard=hazard)
        self.detector = Detector(self.model)
        self.refiner = Smoother(self.model,rank)
        self.layout = self.model.layout

    def estimates(self,rx,pilot,arms):
        t = time.perf_counter()
        p = self.model.update(rx,pilot)
        z,res,it = self.detector.solve(self.detector.form(rx,p),p)
        base = time.perf_counter()-t
        yield "base",z,dict(residual=res,it=it,ms=1000*base,omitted=0.)
        for method,arm in (("known","known"),("hard","hard1")):
            if arm not in arms:
                continue
            t = time.perf_counter()
            mu = p.known if method=="known" else symbols(p.known,self.layout.data,z,method=method)
            ch = self.refiner.estimate(rx,mu,p)
            result,stats = detect(ch,rx,p.known,self.model.noise)
            yield arm,result,self.measure(ch,stats,base+time.perf_counter()-t)
        elapsed = base
        while_soft = {f"soft{i}" for i in range(1,4)}
        count = max([int(a[-1]) for a in arms if a in while_soft]+[0])
        for i in range(1,count+1):
            t = time.perf_counter()
            mu = symbols(p.known,self.layout.data,z)
            ch = self.refiner.estimate(rx,mu,p)
            elapsed += time.perf_counter()-t
            if i==1 and "soft1_no_pilot_rows" in arms:
                t = time.perf_counter()
                sub,stats = detect(ch,rx,p.known,self.model.noise,include_pilot_rows=False)
                yield "soft1_no_pilot_rows",sub,self.measure(ch,stats,elapsed+time.perf_counter()-t)
            t = time.perf_counter()
            z,stats = detect(ch,rx,p.known,self.model.noise)
            elapsed += time.perf_counter()-t
            if f"soft{i}" in arms:
                yield f"soft{i}",z,self.measure(ch,stats,elapsed)

    @staticmethod
    def measure(ch,stats,elapsed):
        fit = ch.diagnostics
        return dict(residual=max(stats["residual"],fit["residual"]),it=stats["it"]+fit["it"],
                    ms=elapsed*1000,omitted=fit["omitted"])


def evaluate(plan,session,rate,noise,stream):
    methods = {m: Receiver(rate,noise,prior_bank(rate,m),rank=plan["rank"],hazard=plan["hazard"])
               for m in plan["modes"]}
    for i,(tx,rx) in enumerate(stream):
        output = {}
        for mode,model in methods.items():
            known = tx[model.layout.pilots]
            for arm,z,stats in model.estimates(rx,known,plan["arms"]):
                output[mode,arm] = (z[model.layout.data]>0,stats)
        if len(output)!=len(methods)*len(plan["arms"]):
            raise ValueError("接收方法数不匹配")
        labels = tx[model.layout.data]>0
        for (mode,arm),(z,stats) in output.items():
            wrong = z!=labels
            ref = output[mode,"base"][0]!=labels
            yield dict(session=session,rate=rate,frame=i,mode=mode,arm=arm,bits=len(labels),
                       errors=int(wrong.sum()),fixed=int((ref & ~wrong).sum()),
                       extra=int((wrong & ~ref).sum()),**stats)


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["session"],r["rate"],r["mode"],r["arm"]),[]).append(r)
    out = []
    for (s,rate,m,a),part in groups.items():
        bits = sum(r["bits"] for r in part)
        errors = sum(r["errors"] for r in part)
        delta = np.array([r["fixed"]-r["extra"] for r in part])
        out.append(dict(session=s,rate=rate,mode=m,arm=a,bits=bits,errors=errors,ber=errors/bits,
                        fixed=sum(r["fixed"] for r in part),extra=sum(r["extra"] for r in part),
                        wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                        p95_ms=float(np.percentile([r["ms"] for r in part],95)),
                        max_residual=max(r["residual"] for r in part)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True)
    protocol = ROOT/"docs/protocols/eme_soft_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    provenance = hashes(protocol)
    provenance.update({f"eme_soft/{p.name}":digest(p) for p in Path(__file__).parent.glob("*.py")})
    rows = []
    with (output/"frames.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for s,r,noise,stream in development(plan):
            for row in evaluate(plan,s,r,noise,stream):
                f.write(json.dumps(row,allow_nan=False)+"\n")
                rows.append(row)
            f.flush()
            print(s,len(rows),flush=True)
    out = dict(status="completed",purpose="development",protocol=plan,row_count=len(rows),
               hashes=provenance,results=summarize(rows))
    (output/"summary.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
                                       encoding="utf8")


if __name__=="__main__":
    main()
