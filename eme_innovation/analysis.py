"""只在解调完成后按段合并四档与四个位置，始终保留未发生重选的段和打平。"""
import numpy as np

from eme_recovery.analysis import sign_tests
from eme_transition.train import digest
from .receiver import DTYPE

WINDOWS = dict(event=(32,33),after1_3=(33,36),after4_7=(36,40),after8_15=(40,48),
               late=(48,64),early=(32,48),all=(0,64))


def validate(log,wrong):
    if (wrong.shape!=log.shape+(96,) or wrong.dtype!=np.uint8 or log.dtype!=DTYPE
            or log.shape[-2]!=6 or log.shape[-1]<1):
        raise ValueError("输出形状或类型错误")
    if not all(np.isfinite(log[k]).all() for k in DTYPE.names):
        raise ArithmeticError("数值无效")
    if (log["residual"].max()>1.05e-5 or log["residual"].min()<0
            or not np.all(wrong[...,0:1,0,:]==wrong[...,1:,0,:])):
        raise ArithmeticError("解算精度或首帧不一致")
    for i in range(6):
        a = log[...,i,:]
        if (a["renewed"][...,0].any() or a["tested"][...,0].any()
                or not np.all(a["tested"][...,1:]==bool(i%3))
                or not np.array_equal(a["strength"]==0,a["renewed"])
                or not np.array_equal(a["renew_probability"]>.5,a["renewed"])):
            raise ValueError("接收器决策不符")
        if i%3==1 and not np.allclose(a["renew_probability"][...,1:],a["reset_probability"][...,1:],
                                      atol=1e-12,rtol=0):
            raise ValueError("重选诊断不一致")
    return np.unpackbits(wrong,axis=-1).sum(-1,dtype=np.int32)


def check(d):
    a,w,n = d["diag"],d["wrong"],d["noise"]
    if (a.shape!=(4,4,5,6,64) or n.shape!=(4,) or not np.isfinite(n).all() or n.min()<=0
            or not np.all(w[:,:,1:,:,:32]==w[:,:,:1,:,:32])
            or not np.all(a[:,:,1:,:,:32]==a[:,:,:1,:,:32])):
        raise ValueError("窗口、估噪或变化前输出不符")
    return validate(a,w)


def summarize(folder,p,rows):
    archive,counts,active = {},[],[]
    for name in rows:
        path = folder/(name+".npz")
        with np.load(path,allow_pickle=False) as f:
            d = {k:f[k] for k in f.files}
        e = check(d)
        g = d["diag"]["renewed"]
        archive[name] = dict(sha256=digest(path),noise=d["noise"].tolist(),
                             early=e[...,32:48].sum((0,1,4)).tolist(),
                             renewals=g[...,32:48].sum((0,1,4)).tolist())
        counts.append(e)
        active.append(g)
    e,g = np.stack(counts),np.stack(active)
    dates = np.array([k[:8] for k in rows])
    tests,summary = {},{}
    for c,key in enumerate(p["cases"]):
        a = e[:,:,:,c]
        summary[key] = {}
        for win,(i,j) in WINDOWS.items():
            error = a[...,i:j]
            triggers = g[:,:,:,c,:,i:j]
            summary[key][win] = dict(bits=int(np.prod(error.shape)/6*768),
                                     ber=(error.mean((0,1,2,4))/768).tolist(),
                                     by_snr=(error.mean((0,2,4))/768).tolist(),
                                     counts=error.sum((0,1,2,4)).tolist(),
                                     renewals=triggers.sum((0,1,2,4)).tolist())
        if c:
            for label,(i,j) in p["comparisons"].items():
                tests[key+"_"+label] = (a[...,i,32:48]-a[...,j,32:48]).mean((1,2,3))/768
    return dict(rows=archive,tests=sign_tests(tests,dates),windows=summary)
