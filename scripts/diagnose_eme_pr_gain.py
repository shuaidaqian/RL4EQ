"""复核 55 段的等比例衰减中，清除回归历史的时刻和各窗口代价。"""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[1]/"docs/results/eme_integrated_change01"


def counts():
    rows = json.loads((DIR/"summary.json").read_text(encoding="utf8"))["rows"]
    errors,flags = [],[]
    for k,r in rows.items():
        path = DIR/(k+".npz")
        if sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError("判决摘要变化")
        with np.load(path,allow_pickle=False) as f:
            w = f["wrong"][:,:,3,1:]
            d = f["diag"][:,:,3,2]["renewed"]
        # 从没有改变的策略出发，首次触发之前包含完整的公共前缀。
        prefix = ~np.logical_or.accumulate(d,axis=-1)
        if not np.array_equal(w[:,:,0][prefix],w[:,:,1][prefix]):
            raise ValueError("清除之前判决应相同")
        errors.append(np.unpackbits(w,axis=-1).sum(-1,dtype=np.int64))
        flags.append(d)
    e,g = np.stack(errors),np.stack(flags)
    delta = e[:,:,:,1]-e[:,:,:,0]
    if delta.shape!=(55,4,2,64) or delta[...,32:48].sum()!=568:
        raise ValueError("与主窗误码差不符")
    return delta,g


if __name__=="__main__":
    diff,trigger = counts()
    with (DIR/"attenuation.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["snr_db","offset_symbols","relative_frame","sp_minus_s_errors","clear_count"])
        for j,snr in enumerate((0,5,10,15)):
            for k,offset in enumerate((0,512)):
                for t in range(32,64):
                    writer.writerow([snr,offset,t-32,diff[:,j,k,t].sum(),trigger[:,j,k,t].sum()])
    print("SP 减 S",diff[...,32:48].sum((0,2,3)),"清除时刻",trigger[...,32:48].sum((0,1,2)))
