"""命令行处理同步后的连续基带信号，全程无需发送数据标签。"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .stream import Stream

OUTPUT = np.dtype([("bits","u1",(768,)),("soft","<f8",(768,)),("hz","<f8"),
                   ("reset_probability","<f8"),("residual","<f8"),("beta","<f8")])


def process(samples,pilots,dest,**settings):
    waves = np.load(samples,mmap_mode="r",allow_pickle=False)
    known = np.load(pilots,mmap_mode="r",allow_pickle=False)
    if (waves.ndim!=2 or not len(waves) or waves.shape[1]!=1024 or known.shape!=(len(waves),224)
            or waves.dtype.kind!="c" or known.dtype.kind not in "ifu"):
        raise ValueError("需要按帧排成两维的复波形与等帧数的实导频")
    stream = Stream(**settings)
    output = Path(dest)
    if output.suffix!=".npy":
        raise ValueError("输出应为新的 .npy 文件")
    file = output.open("xb")
    try:
        with file:
            header = dict(descr=OUTPUT.descr,fortran_order=False,shape=(len(waves),))
            np.lib.format.write_array_header_2_0(file,header)
            row = np.empty(1,dtype=OUTPUT)
            for y,p in zip(waves,known,strict=True):
                z,info = stream.step(y,p)
                row[0] = (z>0,z,info["hz"],info["reset_probability"],info["residual"],info["strength"])
                file.write(row.tobytes())
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return stream.frames


def smoke():
    """非随机数值自测，不定义数据标签和通信性能。"""
    n = np.arange(4*1024).reshape(4,-1)
    y = np.exp(2j*np.pi*n**2/827)
    p = np.sign(np.cos(.25+np.arange(4*224))).reshape(4,-1)
    for tracking in ("joint","switching"):
        for budget in ("reference","native","two"):
            state = Stream(13.2,.5,tracking=tracking,budget=budget)
            zs = np.stack([state.step(a,b)[0] for a,b in zip(y,p,strict=True)])
            if not np.isfinite(zs).all() or state.frames!=4:
                raise ArithmeticError("连续帧计算失败")
            state.reset()
            if not np.array_equal(state.step(y[0],p[0])[0],zs[0]):
                raise ArithmeticError("重置后首帧有变化")
            print(tracking,budget,sha256(np.packbits(zs>0)).hexdigest())


def main():
    command = argparse.ArgumentParser(description=__doc__)
    sub = command.add_subparsers(dest="action",required=True)
    sub.add_parser("smoke",help="用确定性输入检查六种配置，无需录波")
    parse = sub.add_parser("run",help="用原始 .npy 数组逐帧接收")
    for key in ("samples","pilots","dest"):
        parse.add_argument("--"+key,type=Path,required=True)
    parse.add_argument("--span-hz",type=float,required=True)
    parse.add_argument("--noise",type=float,required=True)
    parse.add_argument("--weights",type=Path)
    parse.add_argument("--tracking",choices=["joint","switching"],default="joint")
    parse.add_argument("--budget",choices=["reference","native","two"],default="reference")
    args = vars(command.parse_args())
    action = args.pop("action")
    if action=="smoke":
        smoke()
    else:
        total = process(**args)
        print(f"连续处理 {total} 帧，输出 {total*768} 个数据位置")


if __name__=="__main__":
    main()
