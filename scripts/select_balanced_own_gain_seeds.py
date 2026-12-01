# -*- coding: utf-8 -*-
"""为 own_gain 平衡筛查选择 early→plateau 漂移零均值的开发 seed。

只模拟冻结信道的 CIR 轨迹，不读取 BER。目标分布为均值 0、sd 等于候选池 sd 的
对称分位点，按最近未使用候选逐点匹配。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EARLY = (64, 256)
PLATEAU = (1024, 2048)


def normal_quantile(p):
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def simulate(task):
    seed, frames, config_path = task
    import json as _json
    from env.comm_env import CommunicationEnvironment
    from env.experiment_config import build_comm_env_config

    config = _json.loads(Path(config_path).read_text(encoding='utf8'))
    env = CommunicationEnvironment(build_comm_env_config(
        config, level='B', snr_db=0, seed=seed, max_delay=config['max_delay'],
        total_pilot=config['pilot_total'], reward_pilot_total=config['reward_pilot_total'],
        pilot_layout='prefix', state_split='offline_train'))
    env.reset_episode()
    sums = {'early': [0.0, 0], 'plateau': [0.0, 0]}
    for index in range(frames):
        power = float(env.channel._current_cir.norm()) ** 2
        for name, (start, stop) in (('early', EARLY), ('plateau', PLATEAU)):
            if start <= index < stop:
                sums[name][0] += power
                sums[name][1] += 1
        env.channel._evolve_eme_taps()
    early = sums['early'][0] / sums['early'][1]
    plateau = sums['plateau'][0] / sums['plateau'][1]
    return {'seed': seed, 'early_power': early, 'plateau_power': plateau,
            'drift_db': 10.0 * math.log10(plateau / early)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=254001)
    parser.add_argument('--count', type=int, default=240)
    parser.add_argument('--select', type=int, default=12)
    parser.add_argument('--frames', type=int, default=2048)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config_path = str(ROOT / 'configs/eme_long_memory_v2_online_dd_tail_v1.json')
    tasks = [(seed, args.frames, config_path) for seed in range(args.start, args.start + args.count)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        candidates = list(pool.map(simulate, tasks))
    sd = statistics.stdev([row['drift_db'] for row in candidates])
    targets = [normal_quantile((i + 0.5) / args.select) * sd for i in range(args.select)]
    used = set()
    chosen = []
    for target in sorted(targets, key=abs):
        best = None
        for row in candidates:
            if row['seed'] in used:
                continue
            distance = abs(row['drift_db'] - target)
            if best is None or distance < best[0]:
                best = (distance, row)
        used.add(best[1]['seed'])
        chosen.append(best[1])
    result = {
        'candidates': {'start': args.start, 'count': args.count, 'frames': args.frames,
                       'drift_mean_db': statistics.mean(row['drift_db'] for row in candidates),
                       'drift_sd_db': sd},
        'target_sd_db': sd,
        'selected': sorted(chosen, key=lambda row: row['seed']),
        'summary': {
            'n': len(chosen),
            'drift_mean_db': statistics.mean(row['drift_db'] for row in chosen),
            'drift_sd_db': statistics.stdev([row['drift_db'] for row in chosen]),
            'drift_range_db': [min(row['drift_db'] for row in chosen),
                               max(row['drift_db'] for row in chosen)],
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result['summary'], ensure_ascii=False))
    print('seeds', [row['seed'] for row in result['selected']])


if __name__ == '__main__':
    main()
