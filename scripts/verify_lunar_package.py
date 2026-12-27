"""在独立临时目录编译本次导出的源码包，和工作区做数值与逐位复核。"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from scripts.package_lunar import ROOT,contents,package


def python(folder,*args):
    proc = subprocess.run([sys.executable,"-E","-s","-X","utf8","-m",*args],
                          cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          env={**os.environ,"MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                               "OMP_NUM_THREADS":"1"})
    if proc.returncode:
        raise RuntimeError(proc.stdout.decode("utf8","replace")[-1800:])
    return proc.stdout.decode("utf8","replace")


def verify(archive):
    expected = contents()
    with TemporaryDirectory(prefix="lunar-check-") as temp:
        base = Path(temp)
        with ZipFile(archive) as z:
            if sorted(z.namelist())!=sorted(expected):
                raise ValueError("存在未预期的包内容")
            for name,body in expected.items():
                if z.read(name)!=body:
                    raise ValueError("压缩包与当前源码不符")
            z.extractall(base)
        info = json.loads((base/"manifest.json").read_text(encoding="utf8"))
        if any(sha256((base/k).read_bytes()).hexdigest()!=v for k,v in info["files"].items()):
            raise ValueError("文件摘要错误")
        python(base,"lunar_eq.build")
        python(base,"lunar_cpu.build")
        result = python(base,"lunar_online","smoke")
        if result!=python(ROOT,"lunar_online","smoke"):
            raise ValueError("两份代码六组判决摘要不符")
        print("独立构建和六组自测完成",flush=True)
        t = np.arange(7*1024).reshape(7,-1)
        wave = np.exp(2j*np.pi*(t*t/827+np.maximum(t-2753,0)*8.2/50000))
        inputs = base/"in.npy"
        pilots = base/"known.npy"
        np.save(inputs,wave)
        np.save(pilots,np.sign(np.sin(.25+np.arange(7*224))).reshape(7,224))
        for tracking,budget in [("joint","reference"),("switching","two")]:
            common = ["lunar_online","run","--samples",str(inputs),"--pilots",str(pilots),
                      "--tracking",tracking,"--budget",budget,"--span-hz","12.1","--noise",".3"]
            files = []
            for j,cwd in enumerate((base,ROOT)):
                p = base/f"{tracking}_{j}.npy"
                python(cwd,*common,"--dest",str(p))
                files.append(np.load(p,allow_pickle=False))
            if not np.array_equal(*files):
                raise ValueError("逐帧判决、软值或诊断量不符")
            print(tracking,budget,len(files[0]),"帧与研究仓库完全一致",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--create",action="store_true")
    args = cli.parse_args()
    if args.create:
        package(args.archive)
    verify(args.archive)
