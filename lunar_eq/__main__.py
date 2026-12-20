"""离线拟合、导出标定参数，无需运行任何留出数据评测。"""
import argparse
from pathlib import Path

from .model import fit, Fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate",type=int,choices=(10,20,40,50),required=True,help="单位为千符号/秒")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--span-hz",type=float,help="预先获取的月盘两侧几何频差，单位 Hz")
    source.add_argument("--observation",choices=("zenodo","stockert_bpsk","sep16_stockert","sep16_ata"))
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.observation:
        from eme_geometry.law import width
        span = width(args.observation)
    else:
        span = args.span_hz
    fitted = fit(args.rate,span)
    fitted.save(args.output)
    check = Fitted.load(args.output)
    print(f"已写入 {args.output}，符号率 {check.rate} 千符号/秒，几何全宽 {check.span_hz:.5f} Hz，时间基维数 {check.rank}")


if __name__=="__main__":
    main()
