"""训练并导出指定符号率和目标几何跨度的接收模型。"""
import argparse
from .model import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=int, choices=(10, 20, 40, 50), required=True)
    parser.add_argument("--span-hz", type=float, required=True, help="按站点和时刻计算的盘缘几何全宽")
    parser.add_argument("--output", required=True)
    opts = parser.parse_args()
    model = fit(opts.rate, opts.span_hz)
    model.save(opts.output)
    print("已保存", opts.output, "时间基维数", model.fitted.rank)


if __name__ == "__main__":
    main()
