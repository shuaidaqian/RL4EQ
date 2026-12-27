"""在仓库外编译接收包，仅以捕获后的长实录与导频复现全部六种自然判决。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from lunar_cpu.measure import recording,REAL,SCORES,read,digest
from lunar_switching.real import OUT,PLAN
from scripts.package_lunar import contents
from scripts.verify_lunar_package import python


def verify(archive):
    name = "11_30_02"
    expected = read(OUT/"summary.json")["rows"][name]
    trial = OUT/(name+".npz")
    if digest(trial)!=expected["sha256"]:
        raise ValueError("归档变化")
    with np.load(trial,allow_pickle=False) as f:
        hashes = dict(zip(read(PLAN)["arms"],f["decisions"][0],strict=True))
    hashes["native"] = read(SCORES/(name+".json"))["results"]["native"]["decisions"]
    span = read(REAL/"run.json")["span"]
    _,wave,pilots,meta,_ = recording(name)
    versions = dict(joint=("joint","reference"),native=("joint","native"),two=("joint","two"),
                    independent=("switching","reference"),native_independent=("switching","native"),
                    two_independent=("switching","two"))
    report = dict(package=digest(archive),input=meta,span=span,session=name,frames=len(wave),
                  bits=int(len(wave)*768),decisions={})
    with TemporaryDirectory(prefix="lunar-wave-") as temp:
        work = Path(temp)
        files = contents()
        with ZipFile(archive) as z:
            if sorted(files)!=sorted(z.namelist()) or any(z.read(k)!=b for k,b in files.items()):
                raise ValueError("请使用由当前源码生成的接收包")
            z.extractall(work)
        python(work,"lunar_eq.build")
        python(work,"lunar_cpu.build")
        np.save(work/"samples.npy",wave)
        np.save(work/"pilots.npy",pilots)
        for arm,(mode,budget) in versions.items():
            path = work/(arm+".npy")
            python(work,"lunar_online","run","--samples","samples.npy","--pilots","pilots.npy",
                   "--span-hz",str(span),"--noise",str(meta["noise"]),"--budget",budget,
                   "--tracking",mode,"--dest",path.name)
            data = np.load(path,allow_pickle=False)
            if not np.array_equal(data["bits"],data["soft"]>0) or not np.isfinite(data["soft"]).all():
                raise ValueError("硬判决与软值不一致")
            value = sha256(np.packbits(data["bits"]).tobytes()).hexdigest()
            if value!=hashes[arm]:
                raise ValueError(f"{arm} 与自然回放不同")
            report["decisions"][arm] = value
            print(arm,"逐位一致",flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    result = verify(args.archive)
    with args.dest.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write("\n")
