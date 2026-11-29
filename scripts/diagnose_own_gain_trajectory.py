# -*- coding: utf-8 -*-
"""只读归因：P5 确认中递归 Pilot 的自身 early→plateau 变化是否与真实信道漂移同向。

使用确认 JSONL 的 true_cir_norm_diagnostic（仅事后诊断）与 analysis.json 的
session 级 own_gain；不重跑、不改确认结论。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
EARLY = (64, 256)
PLATEAU = (1024, 2048)


def load_true_power(stream, arms):
    sums = collections.defaultdict(lambda: [0.0, 0])
    seen = set()
    for line in open(stream, encoding='utf8'):
        row = json.loads(line)
        key = (row['seed'], row['frame_index'])
        if key in seen:
            continue
        seen.add(key)
        norm = row['true_cir_norm_diagnostic']
        for name, (start, stop) in (('early', EARLY), ('plateau', PLATEAU)):
            if start <= row['frame_index'] < stop:
                cell = sums[(row['seed'], name)]
                cell[0] += norm * norm
                cell[1] += 1
    return {seed: {name: sums[(seed, name)][0] / sums[(seed, name)][1]
                   for name in ('early', 'plateau')}
            for seed in {key[0] for key in sums}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--streams-dir', required=True)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    analysis = json.loads(Path(args.analysis).read_text(encoding='utf8'))
    result = {}
    for snr, payload in analysis['results'].items():
        stream = Path(args.streams_dir) / f'snr{snr}.jsonl'
        power = load_true_power(stream, ())
        own = {str(row['seed']): row['own_gain'] for row in payload['sessions']}
        rows = []
        for seed in own:
            cell = power.get(int(seed))
            if not cell or not cell['early'] or not cell['plateau']:
                continue
            delta_db = 10.0 * math.log10(cell['plateau'] / cell['early'])
            rows.append({'seed': int(seed), 'own_gain': own[seed],
                         'true_esn0_delta_db': delta_db})
        if len(rows) > 2:
            xs = [row['true_esn0_delta_db'] for row in rows]
            ys = [row['own_gain'] for row in rows]
            r = statistics.correlation(xs, ys)
            # 漂移方向分组
            up = [row['own_gain'] for row in rows if row['true_esn0_delta_db'] > 0]
            down = [row['own_gain'] for row in rows if row['true_esn0_delta_db'] <= 0]
        else:
            r, up, down = None, [], []
        result[snr] = {
            'sessions': len(rows),
            'mean_true_esn0_delta_db': statistics.mean(row['true_esn0_delta_db'] for row in rows),
            'mean_own_gain': statistics.mean(row['own_gain'] for row in rows),
            'correlation': r,
            'mean_own_gain_when_esn0_up': statistics.mean(up) if up else None,
            'n_when_esn0_up': len(up),
            'mean_own_gain_when_esn0_down': statistics.mean(down) if down else None,
            'n_when_esn0_down': len(down),
            'sessions_detail': rows,
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    for snr, payload in result.items():
        print(f"snr={snr} n={payload['sessions']} dESNR={payload['mean_true_esn0_delta_db']:+.3f} dB "
              f"own={payload['mean_own_gain']:+.5f} r={payload['correlation']} "
              f"up/own={payload['mean_own_gain_when_esn0_up']} down/own={payload['mean_own_gain_when_esn0_down']}")


if __name__ == '__main__':
    main()
