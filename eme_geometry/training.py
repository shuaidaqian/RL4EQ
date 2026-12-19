"""按观测分别保留原统计，供接收端按天平动尺度改变时间坐标。"""
import argparse
import json
from pathlib import Path

import numpy as np

from measured_eme.observations import DATA, files, profile


def resolve():
    from astropy.io import fits
    tables = {}
    for entry,path in files("camras"):
        if entry["role"]!="train":
            continue
        a,h = fits.getdata(path,header=True)
        if (h["TXSITE"],h["RXSITE"]) != ("DWINGELOO","STOCKERT"):
            raise ValueError("台站不符")
        for rate in (20,40):
            tables[f"{entry['id']}_{rate}"] = np.stack([profile(a,h,q,rate)[0] for q in (1,2)])
    with np.load(DATA/"fast.npz") as maps:
        for rate in (20,40):
            merged = np.mean([tables[f"obs{i}_{rate}"] for i in range(3)],axis=0)
            expected = np.stack([maps[f"train_{rate}_q{q}"] for q in (1,2)])
            np.testing.assert_allclose(merged,expected,rtol=1e-12,atol=1e-15)
    return tables


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    output = parser.parse_args().output
    tables = resolve()
    with output.open("xb") as f:
        np.savez_compressed(f,**tables)
    print(json.dumps({k:list(v.shape) for k,v in tables.items()}))
