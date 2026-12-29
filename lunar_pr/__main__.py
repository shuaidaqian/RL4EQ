"""从已同步的波形按帧产生数据软值和判决，不需要载荷标签。"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .stream import MODES, Stream


OUTPUT = np.dtype([("bits","u1",(768,)), ("soft","<f8",(768,)), ("hz","<f8"),
                   ("residual","<f8"), ("strength","<f8"), ("reset_probability","<f8"),
                   ("tested","?"), ("renewed","?"), ("renew_probability","<f8")])


def process(samples, pilots, dest, **options):
    waves = np.load(samples, mmap_mode="r", allow_pickle=False)
    known = np.load(pilots, mmap_mode="r", allow_pickle=False)
    dest = Path(dest)
    if (waves.ndim!=2 or not len(waves) or waves.shape[1]!=1024
            or known.shape!=(len(waves),224) or dest.suffix!=".npy"):
        raise ValueError("需要等帧数的两维复波形、已知导频和新的 .npy 输出路径")
    state = Stream(**options)
    row = np.empty(1,dtype=OUTPUT)
    output = dest.open("xb")
    try:
        with output:
            header = dict(descr=OUTPUT.descr, fortran_order=False, shape=(len(waves),))
            np.lib.format.write_array_header_2_0(output,header)
            for y,p in zip(waves,known,strict=True):
                z,d = state.step(y,p)
                row[0] = (z>0,z,d["hz"],d["residual"],d["strength"],d["reset_probability"],
                          d.get("tested",False),d.get("renewed",False),d.get("renew_probability",0.))
                output.write(row.tobytes())
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return state.frames


def smoke():
    """数值与状态自检，不含轨迹或发送数据标签。"""
    n = np.arange(4*1024).reshape(4,-1)
    wave = np.exp(2j*np.pi*n**2/827)
    pilot = np.sign(np.cos(.25+np.arange(4*224))).reshape(4,-1)
    for mode in MODES:
        rx = Stream(13.2,.5,mode=mode)
        z = np.stack([rx.step(y,p)[0] for y,p in zip(wave,pilot,strict=True)])
        if z.shape!=(4,768) or not np.isfinite(z).all() or rx.frames!=4:
            raise ArithmeticError("连续接收失败")
        rx.reset()
        if rx.frames or not np.array_equal(rx.step(wave[0],pilot[0])[0],z[0]):
            raise ArithmeticError("清空会话状态后首帧不一致")
        print(mode,sha256(np.packbits(z>0)).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("smoke",help="三种模式的数值和重置自检")
    run = sub.add_parser("run",help="同步和归一化后的波形回放")
    for name in ("samples","pilots","dest"):
        run.add_argument("--"+name,type=Path,required=True)
    run.add_argument("--span-hz",type=float,required=True)
    run.add_argument("--noise",type=float,required=True)
    run.add_argument("--mode",choices=MODES,default="joint")
    run.add_argument("--weights",type=Path)
    args = vars(cli.parse_args())
    if args.pop("action")=="smoke":
        smoke()
    else:
        n = process(**args)
        print(f"连续接收 {n} 帧，共 {768*n} 个数据位置")


if __name__=="__main__":
    main()
