"""区分带相邻相关的解析先验和不带相关的原有对照，保留逐帧重算校验。"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_pulse.develop import submit as pulse
from eme_tracks.develop import execute, submit as original

PLAN = ROOT / "docs/protocols/eme_pulse_dev02.json"


def submit(name, span, noise, rx, pilots):
    if name == "hand":
        return original(name, span, noise, rx, pilots)
    return pulse("hand" if name == "hand_adj" else name, span, noise, rx, pilots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = [Path(__file__).resolve(), *sorted((ROOT / "eme_pulse").glob("*.py"))]
    execute(PLAN, submit, paths, args.workers, args.output)
