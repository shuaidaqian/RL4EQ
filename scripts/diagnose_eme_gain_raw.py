"""自然录波中的接收机尺度占用及配对误码差。只供评分后的回溯诊断。"""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[1]/"docs/results/eme_gain_real01"


def summarize():
    lines = [["session","gain","frames","total_frames","changes","first_nonunit_frame",
              "sp_errors","pilot_errors","pilot_minus_sp"]]
    for k,r in json.loads((FOLDER/"summary.json").read_text(encoding="utf8"))["rows"].items():
        p = FOLDER/(k+".npz")
        if sha256(p.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError("文件摘要变化")
        with np.load(p,allow_pickle=False) as f:
            a = f["diag"][0,2]["gain"]
            e = np.unpackbits(f["wrong"][0],axis=-1).sum(-1,dtype=np.int64)
        if e.sum(1).tolist()!=r["errors"][0]:
            raise ValueError("总误码不一致")
        loc = np.flatnonzero(a!=1.)
        for level in np.unique(a):
            use = a==level
            old,_,new = e[:,use].sum(1)
            lines.append([k,level,use.sum(),len(a),(np.diff(a)!=0).sum(),int(loc[0])+1 if len(loc) else "",
                          old,new,new-old])
    with (FOLDER/"levels.csv").open("w",encoding="utf8",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(lines)


if __name__=="__main__":
    summarize()
