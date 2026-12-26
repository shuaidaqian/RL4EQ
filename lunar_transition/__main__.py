"""按训练文件导出参数，输出不得覆盖已有文件。"""
from argparse import ArgumentParser
from pathlib import Path

from eme_tracks.train import law
from eme_transition.benchmark import POLICY, LOCK, manifest, RULE, read
from .model import Offline, REFERENCE


def export():
    if manifest() != read(LOCK):
        raise ValueError("训练与开发的已锁定输入不一致")
    policy, rule = read(POLICY)["policy"], read(RULE)
    if (policy["centers"] != rule["centers"] or rule["rounds"] != 2 or rule["damping"] != .5):
        raise ValueError("噪声分档或末级检测设置不符")
    return Offline(law(REFERENCE).mass[0].copy(), tuple(rule["centers"]),
                   tuple(rule["alpha"]), tuple(policy["discount"]["shared"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    export().save(parser.parse_args().output)
