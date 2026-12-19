"""时间协方差、频率不确定度与双先验交叉实验。"""
import argparse

import numpy as np

from .experiment import ROOT, run_protocol, load_rate, windows
from .receiver import Mode, MomentReceiver


PLAN = ROOT/"docs/protocols/eme_moments_dev01.json"


def build(rate,noise,options):
    return MomentReceiver(rate,noise,Mode(**options))


def check_pilots(arms,data):
    names = list(arms)
    for k,opt in enumerate(arms.values()):
        ref = names.index("JJ" if opt.get("pilot","joint")=="joint" else "PP")
        for key in ("hz","q2","reset"):
            if not np.array_equal(data[key][...,k,:],data[key][...,ref,:]):
                raise ValueError("相同导频模型的频率路径发生改变")
        beta = opt.get("strength",.5)
        target = beta*(1.-data["reset"][...,k,:]) if opt.get("gate") else beta
        if not np.allclose(target,data["beta"][...,k,:],rtol=0,atol=6e-8):
            raise ValueError("端点强度与约定不符")


def analyze(plan,folder):
    results = {}
    for rate in plan["rates"]:
        d,hz,runs = load_rate(plan,folder,rate)
        check_pilots(plan["arms"],d)
        s = rate//10
        e = d["errors"]/768.
        ev = windows(rate,e,runs)
        entries = {}
        for k,n in enumerate(plan["arms"]):
            x = e[:,:,k]
            pair = (e[:,:,0]-x).mean((1,2))
            entries[n] = dict(bits=x.size*768,errors=int(d["errors"][:,:,k].sum()),ber=float(x.mean()),
                              snr=x.mean((0,2)).tolist(),delta=float(pair.mean()),
                              wins=int((pair>0).sum()),ties=int((pair==0).sum()),losses=int((pair<0).sum()),
                              first=float(x[:,:,:s].mean()),last=float(x[:,:,-s:].mean()),
                              event=ev[:,:,k].mean((0,1)).tolist(),
                              mae=float(abs(d["hz"][:,:,k]-hz[:,None]).mean()),
                              beta=float(d["beta"][:,:,k,1:].mean(dtype=np.float64)),
                              reset=float(d["reset"][:,:,k,1:].mean(dtype=np.float64)))
        jj,jp,pj,pp = np.moveaxis(e[:,:,:4].mean(-1),2,0)
        results[str(rate)] = dict(arms=entries,
            pilot=((jj+ jp-pj-pp)*.5).mean(0).tolist(),
            channel=((jj+pj-jp-pp)*.5).mean(0).tolist(),
            interaction=(jj-jp-pj+pp).mean(0).tolist())
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["seal","real","sim"],required=True)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    run_protocol(PLAN,args.mode,build,analyze,args.workers)
