"""把完整异常日的归档转成总表、逐块表和末块逐帧表。无再次接收或参数拟合。"""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[1]/"docs"
DIR = DOC/"results/eme_event_replay01"
ARMS = ["J","JF","JP","S","SF","SP"]


def table(name, rows):
    with (DIR/name).open("w",encoding="utf8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerows(rows)


def report():
    summary = json.loads((DIR/"summary.json").read_text(encoding="utf8"))
    common = ["record","snr_db"]
    totals = [[*common,"range","frames","bound_expected_errors",*ARMS]]
    blocks = [[*common,"block","bound_expected_errors",*ARMS,"tail5_bound_expected_errors",
               *[k+"_tail5" for k in ARMS],"anchor_tail5","fresh_tail5","short_tail5"]]
    frames = [[*common,"frame","mean_energy","bound_expected_errors",*ARMS,"anchor","fresh",
               *[k+"_hz" for k in ARMS],*[k+"_renew" for k in ARMS]]]
    for name,r in summary.items():
        path = DIR/(name+".npz")
        if sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError("逐位文件摘要错误")
        with np.load(path,allow_pickle=False) as f,np.load(
                DIR.parent/"eme_integrated01"/path.name,allow_pickle=False) as g:
            e = np.unpackbits(f["wrong"],axis=-1).sum(-1,dtype=np.int64)
            ref = np.unpackbits(g["wrong"],axis=-1).sum(-1,dtype=np.int64)
            if not np.array_equal(e[:,:,0],ref[:,:,0,:64]):
                raise ValueError("原始主方法未复现")
            d = f["diag"]
            bound = f["oracle"].reshape(4,15,64)*768
            power = f["power"].reshape(15,64)
        for i,db in enumerate((0,5,10,15)):
            for key,sl in (("all",slice(64)),("early",slice(5)),("late",slice(59,64))):
                row = [name,db,key,15*len(range(64)[sl]),bound[i,:,sl].sum(),
                       *e[i,:,:,sl].sum((0,2))]
                if row[5:]!=r[key]["errors"][i]:
                    raise ValueError("统计表不符")
                totals.append(row)
            for j,errors in enumerate(e[i]):
                blocks.append([name,db,j+1,bound[i,j].sum(),*errors.sum(-1),bound[i,j,59:].sum(),
                               *errors[:,59:].sum(-1),*ref[i,j,1:,59:64].sum(-1),ref[i,j,0,-5:].sum()])
            for t in range(64):
                diag = d[i,-1,:,t]
                frames.append([name,db,897+t,power[-1,t],bound[i,-1,t],*e[i,-1,:,t],*ref[i,-1,1:,t],
                               *diag["hz"],*diag["renewed"].astype(int)])
    table("windows.csv",totals)
    table("blocks.csv",blocks)
    table("last_frames.csv",frames)


if __name__=="__main__":
    report()
