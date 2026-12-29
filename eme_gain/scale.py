"""只读训练日的复探测轨迹，确定九档公共尺度的间距。"""
from pathlib import Path
import json
from hashlib import sha256

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"docs/results/eme_tracks_train01/summary.json"
PARAM = ROOT/"docs/results/eme_gain_fit01/scale.json"


def fit():
    rows = json.loads(SOURCE.read_text(encoding="utf8"))["records"]
    if len(rows)!=11 or not all(k.startswith("2025-09-10T") for k in rows):
        raise ValueError("只能使用固定训练日的十一段")
    moments = {}
    for stamp,record in rows.items():
        k = stamp.replace("-","").replace(":","")
        p = ROOT/"artifacts/eme_tracks_train01"/(k+".npy")
        if sha256(p.read_bytes()).hexdigest()!=record["trajectory_sha256"]:
            raise ValueError("训练轨迹变化")
        h = np.load(p,allow_pickle=False)
        power = (abs(h)**2).sum(1)
        if h.shape!=(2400,581) or not np.isfinite(h).all() or power.min()<=0:
            raise ValueError("训练轨迹无效")
        v = .5*np.log(power/power.mean())
        moments[k] = float((v*v).mean())
    s = float(np.sqrt(np.mean(list(moments.values()))))
    return dict(log_rms=s,step_db=float(40*s/np.log(10)),moment=moments,
                source=sha256(SOURCE.read_bytes().replace(b"\r\n",b"\n")).hexdigest())


def grid(scale):
    """电压比取对数后等间隔。重尾权重是设计的备选分布，尺度来自训练日。"""
    if not 0<scale<1:
        raise ValueError("对数电压尺度无效")
    x = 2.*np.arange(-4,5)
    v = 1./(1.+x*x)
    return np.exp(x*scale),v/v.sum()


if __name__=="__main__":
    profile = fit()
    PARAM.parent.mkdir(parents=True,exist_ok=True)
    if PARAM.exists():
        if json.loads(PARAM.read_text(encoding="utf8"))!=profile:
            raise ValueError("已有尺度与复算不一致")
    else:
        with PARAM.open("x",encoding="utf8",newline="\n") as f:
            json.dump(profile,f,indent=2,allow_nan=False)
            f.write("\n")
    print(profile["log_rms"],grid(profile["log_rms"])[0])
