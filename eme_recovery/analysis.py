"""每条轨迹仅算一次。正负阶跃和相邻窗口均为配对重复。"""
from math import comb

import numpy as np

from eme_moments.experiment import validate, digest
from eme_learned.calibrate import index
from eme_validation.analysis import holm


def validate_trial(record, plan, policy):
    a, r, noise = (record[k] for k in ("data","reset","noise"))
    cut = plan["event_frame"]
    if (a.shape != (4,4,3,3,250) or r.shape != (4,4,2,129) or noise.shape != (4,)
            or not np.all(np.isfinite(noise) & (noise>0)) or cut != 121
            or plan["deltas"] != [0,7,-7] or plan["arms"] != ["joint","old","without_prediction"]):
        raise ValueError("不完整的阶跃与重启试验")
    validate(a)
    validate(r)
    for j in (1,2):
        if not np.array_equal(a[:,:,j,:,:cut], a[:,:,0,:,:cut]):
            raise ValueError("扰动前记录不同")
    if not np.array_equal(a[:,:,0,0,cut:], r[:,:,0]):
        raise ValueError("同一时刻连续参照不一致")
    beta = np.array(policy["discount"]["shared"])[index(noise,policy["centers"])]
    if (not np.all(r["beta"] == beta[:,None,None,None])
            or not np.all(a["beta"][:,:,:,1] == .5)
            or not np.all(a["beta"][:,:,:,(0,2)] == beta[:,None,None,None,None])):
        raise ValueError("折扣查表错误")


def sign_tests(values, dates):
    n = len(dates)
    days = sorted(set(dates.tolist()))
    rows = {}
    for k, a in values.items():
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError("每条轨迹须有且仅有一个方向")
        wins = int((a>0).sum())
        bound = sum(comb(n,j) for j in range(wins,n+1))/2**n
        rows[k] = dict(wins=wins, ties=int((a==0).sum()), p=bound, difference=float(a.mean()),
                       by_date={s: float(a[dates==s].mean()) for s in days}, per_track=a.tolist())
    for r, adj in zip(rows.values(), holm([r["p"] for r in rows.values()]), strict=True):
        r["holm"] = float(adj)
        r["supported"] = bool(adj<.05 and r["difference"]>0 and min(r["by_date"].values())>0)
    return rows


def contrasts(e, restart, dates, snrs):
    # 维度依次为轨迹、档位、窗口、条件、方法、帧。除法在整数组合完成之后。
    early = 2*restart[...,:5].sum(-1)-restart[...,40:50].sum(-1)
    changes = early.sum(2)/(4*10*768)
    contrasts = {}
    for k,snr in enumerate(snrs):
        contrasts[f"own_{snr}"] = changes[:,k,1]
        contrasts[f"history_{snr}"] = (early[:,k,:,1]-early[:,k,:,0]).sum(1)/(4*10*768)
    begin, end = e[...,122:137].sum(-1), e[...,-15:].sum(-1)
    shocked = begin[:,:,:,1:].sum(3)
    left = shocked-2*begin[:,:,:,0]
    right = end[:,:,:,1:].sum(3)-2*end[:,:,:,0]
    scale = 4*4*2*15*768
    contrasts["old"] = (shocked[...,1]-shocked[...,0]).sum((1,2))/scale
    contrasts["reduction"] = (left[...,0]-right[...,0]).sum((1,2))/scale
    contrasts["prediction"] = (left[...,2]-left[...,0]).sum((1,2))/scale
    return sign_tests(contrasts, dates)


def completion(error):
    """从第一完整帧起，连续达标三帧后才记完成，负一表示右删失。"""
    good = np.lib.stride_tricks.sliding_window_view(error<=1.5, 3, axis=-1).all(-1)
    return np.where(good.any(-1), good.argmax(-1)+3, -1)


def summarize(folder, rows, plan, policy):
    records, resets, results = [], [], {}
    for name in rows:
        path = folder/(name+".npz")
        with np.load(path,allow_pickle=False) as f:
            item = {k:f[k] for k in ("data","reset","noise")}
        validate_trial(item, plan, policy)
        records.append(item["data"])
        resets.append(item["reset"]["errors"])
        results[name] = dict(sha256=digest(path), noise=item["noise"].tolist())
    dates = np.array([s[:8] for s in rows])
    if len(rows)!=21 or len(set(dates.tolist()))!=5:
        raise ValueError("轨迹组不完整")
    a = np.stack(records)
    e, r = a["errors"].astype(np.int64), np.stack(resets).astype(np.int64)
    h = a["hz"][...,122:]
    response = np.abs(h[:,:,:,1:] - h[:,:,:,:1] - np.array([7.,-7.])[:,None,None])
    finish = completion(response)
    histogram = np.stack([(finish==i).sum((0,2,3)) for i in range(-1,129)], axis=-1)
    ranges = [(0,1),(1,4),(4,8),(8,15),(15,32),(32,64),(64,113),(113,128)]
    by_time = {f"{lo+1}-{hi}":dict(
        ber=(e[...,122+lo:122+hi].mean((0,2,-1))/768).tolist(),
        frequency=response[...,lo:hi].mean((0,2,3,-1)).tolist()) for lo,hi in ranges}
    starts = [(0,1),(1,5),(0,5),(5,10),(10,20),(20,40),(40,50),(50,129)]
    return dict(rows=results, tests=contrasts(e,r,dates,plan["snrs"]),
        restart={f"{lo+1}-{hi}":(r[...,lo:hi].mean((0,2,-1))/768).tolist() for lo,hi in starts},
        shock=by_time, first15=(e[...,122:137].mean((0,2,-1))/768).tolist(),
        event=(e[...,121].mean((0,2))/768).tolist(),
        completion=histogram.tolist(), late_fraction=(response[...,-15:]<=1.5).mean((0,2,3,5)).tolist())
