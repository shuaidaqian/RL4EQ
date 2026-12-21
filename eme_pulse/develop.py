"""开发阶段对照相邻抽头建模与历史信息强度，接收端不接触评分标签。"""
import argparse
from pathlib import Path

from eme_moments.experiment import ROOT, decode
from eme_tracks.develop import execute, receiver
from .receiver import build, learned_rho


PLAN = ROOT / "docs/protocols/eme_pulse_dev01.json"


def create(name, span, noise):
    if name == "track":
        return receiver(name, span, noise)
    base, _, suffix = name.partition("_")
    strength = {"": .5, "full": 1., "low": .25}[suffix]
    kind = {"pulse": "track", "fixed": "track"}.get(base, base)
    rho = learned_rho() if base == "pulse" else (0. if base == "track" else .25)
    return build(kind, span, noise, rho=rho, strength=strength)


def submit(name, span, noise, rx, pilots):
    return decode(create(name, span, noise), rx, pilots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    execute(PLAN, submit, sorted((ROOT / "eme_pulse").glob("*.py")),
            args.workers, args.output)
