"""在独立临时目录编译和检查接收包。可选原始实录复核，只向子进程提供接收侧输入。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from scripts.package_lunar_pr import ROOT, contents, package
from scripts.verify_lunar_package import python

MODES = ("joint","switch","evidence")


def predict(folder, root, mode, span, noise, filename):
    dest = root/filename
    python(folder,"lunar_pr","run","--samples",str(root/"samples.npy"),
           "--pilots",str(root/"known.npy"),"--dest",str(dest),"--mode",mode,
           "--span-hz",str(span),"--noise",str(noise))
    return np.load(dest,allow_pickle=False)


def recording(base, session, arms):
    from eme_transition import real
    original = real.read(real.OUT/"summary.json")[session]
    span = real.read(real.OUT/"run.json")["span"]
    src = next(row for row in real.load() if row["id"]==session)
    waves,known,meta = real.capture(real.Front(src))
    if len(waves)!=original["frames"] or any(original[k]!=v for k,v in meta.items()):
        raise ValueError("采集波形、导频或捕获噪声与原归档不一致")
    np.save(base/"samples.npy",waves,allow_pickle=False)
    np.save(base/"known.npy",known,allow_pickle=False)
    digests = {}
    for mode in arms:
        rows = predict(base,base,mode,span,meta["noise"],f"obs_{session}_{mode}.npy")
        if (len(rows)!=len(waves) or not np.array_equal(rows["bits"],rows["soft"]>0)
                or not np.isfinite(rows["soft"]).all() or not np.isfinite(rows["residual"]).all()
                or rows["residual"].max()>1.05e-5):
            raise ArithmeticError("实录输出无效")
        digests[mode] = sha256(np.packbits(rows["bits"],axis=-1).tobytes()).hexdigest()
        print(session,mode,len(rows),"帧已交卷",flush=True)
    results = ROOT/"docs/results"
    with np.load(results/"eme_projection_real01"/(session+".npz"),allow_pickle=False) as f:
        if digests["joint"]!=f["decisions"][3]:
            raise ValueError("主方法与八先验实录归档不一致")
    if len(arms)>1:
        with np.load(results/"eme_integrated_change_real01"/(session+".npz"),allow_pickle=False) as f:
            if list(digests.values())!=f["decisions"][0].tolist():
                raise ValueError("自然条件的判决摘要未复现三种方法")
    return dict(session=session, frames=len(waves), bits=len(waves)*768, span=span,
                input=meta, decisions=digests)


def verify(archive, sessions=(), joint_only=False):
    expected = contents()
    with TemporaryDirectory(prefix="lunar-pr-") as temp:
        base = Path(temp)
        with ZipFile(archive) as z:
            if sorted(z.namelist())!=sorted(expected) or any(z.read(k)!=v for k,v in expected.items()):
                raise ValueError("导出文件或文件清单不一致")
            z.extractall(base)
        python(base,"lunar_eq.build")
        smoke = python(base,"lunar_pr","smoke")
        if smoke!=python(ROOT,"lunar_pr","smoke"):
            raise ArithmeticError("独立构建的自测结果不符")
        n = np.arange(7*1024).reshape(7,-1)
        np.save(base/"samples.npy",np.exp(2j*np.pi*(n*n/827+np.maximum(n-2753,0)*8.2/50000)))
        np.save(base/"known.npy",np.sign(np.sin(.25+np.arange(7*224))).reshape(7,-1))
        for mode in MODES:
            a,b = (predict(d,base,mode,12.1,.3,f"check_{mode}_{i}.npy")
                   for i,d in enumerate((base,ROOT)))
            if not np.array_equal(a,b):
                raise ArithmeticError("独立构建的判决、软值或诊断与原代码不一致")
        print("独立构建、自测和三组逐帧输出检查通过",flush=True)
        checked = [recording(base,session,MODES[:1] if joint_only else MODES) for session in sessions]
    return dict(package=sha256(archive.read_bytes()).hexdigest(),
                smoke=dict(row.split() for row in smoke.splitlines()),records=checked)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--create",action="store_true")
    cli.add_argument("--sessions",nargs="+",default=[])
    cli.add_argument("--joint-only",action="store_true")
    cli.add_argument("--report",type=Path)
    args = cli.parse_args()
    if args.create:
        package(args.archive)
    result = verify(args.archive,args.sessions,args.joint_only)
    if args.report:
        with args.report.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,ensure_ascii=False,indent=2)
            f.write("\n")
    print("全部核验完成")
