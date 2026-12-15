"""为六月回放单独从 9 月 10 日观测训练 50 ksymbol/s 先验。"""
import json
import numpy as np

from measured_eme.observations import CACHE, DATA, ROOT, digest, profile


def extract():
    from astropy.io import fits
    split = json.loads((ROOT/"docs/protocols/eme_stockert_split01.json").read_text(encoding="utf8"))
    entries = json.loads((DATA/"sources.json").read_text(encoding="utf8"))["camras"]
    train, = [e for e in entries if e["id"] in split["train_only"]]
    if train["role"]!="train" or train["id"]!="obs2":
        raise ValueError("来源与日期隔离规则不符")
    path = CACHE/"camras"/train["name"]
    if "sha256:"+digest(path)!=train["digest"]:
        raise ValueError("训练观测校验失败")
    a,h = fits.getdata(path,header=True)
    if h["DATE-OBS"][:10]!="2025-09-10":
        raise ValueError("训练日期不符")
    out = {f"obs2_q{q}":profile(a,h,q,50)[0] for q in (1,2)}
    np.savez_compressed(DATA/"september50.npz",**out)


if __name__=="__main__":
    extract()
