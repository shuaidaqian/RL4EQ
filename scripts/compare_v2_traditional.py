# -*- coding: utf-8 -*-
"""v2 递归 Pilot 与传统均衡器的严格同条件开发对照。

所有方法共享同一 episode、逐帧接收波形、acquisition CIR/CFO、初始 tail 和
合法 Adapt Pilot；传统方法不读取 Data/Reward 标签。递归 Pilot 使用冻结模型与
AR(1) 后验；传统方法使用同一 acquisition CIR，并按同一估计噪声构造内部噪声。
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.traditional_equalizers import TraditionalPhaseState, run_traditional_equalizer
from env.comm_env import CommunicationEnvironment
from env.experiment_config import build_comm_env_config
from evaluation.channel_dynamics import load_ar1_dynamics
from evaluation.pilot_transfer import _load_branch
from evaluation.seed_registry import reserve_seeds
from training.continual_receiver import (
    ContinualReceiver, acquisition_transition_intervals, estimate_acquisition, receiver_frame,
)
from training.pilot_transfer import frame_to_device

TRADITIONAL = ('CFO+DD-Phase LMMSE-FIR', 'CFO+DD-Phase DFE-RLS', 'SC-FDE-MMSE')
RECURSIVE = 'recursive_pilot_ar1'
WINDOWS = {'early': (64, 256), 'plateau': (1024, 2048),
           'late': (4096, 8192), 'hold': (8192, 11719)}


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def build_episode(config, seed, snr, device):
    env = CommunicationEnvironment(build_comm_env_config(
        config, level='B', snr_db=snr, seed=seed, max_delay=config['max_delay'],
        total_pilot=config['pilot_total'], reward_pilot_total=config['reward_pilot_total'],
        pilot_layout='prefix', state_split='offline_train'))
    start = env.reset_episode()
    acquisition = estimate_acquisition(
        start.acquisition.tx_symbols, start.acquisition.rx_symbols,
        config['max_delay'], cfo_limit=config['acquisition_cfo_limit'])
    acquisition = replace(acquisition, mean=acquisition.mean.to(device),
                          covariance=acquisition.covariance.to(device))
    return env, acquisition, start.initial_soft_tail.to(device)


def run(config, model, checkpoint, *, seed, snr, frames, device, output_rows):
    dynamics = load_ar1_dynamics(
        resolve(config['_dynamics_file']), expected_sha256=config['_dynamics_sha256'],
        tap_count=config['max_delay'] + 1)
    env, acquisition, tail = build_episode(config, seed, snr, device)
    intervals = acquisition_transition_intervals(
        config['frame_duration_seconds'], config.get('acquisition_to_data_gap_seconds', 0.0))
    receiver = ContinualReceiver(
        acquisition, tail, arm='recursive_pilot', process_noise=0.0,
        phase_estimator='circular_all', phase_reference_backend='vectorized',
        state_model='ar1', state_rho=dynamics['rho_estimate'],
        stationary_power=dynamics['stationary_power_by_tap'],
        initial_prediction_intervals=intervals, current_pilot_prior='acquisition')
    noise_equivalent_snr = -10.0 * torch.log10(
        torch.tensor(acquisition.noise_variance)).item()
    traditional = {
        method: {'tail': tail.clone(),
                 'phase': TraditionalPhaseState(
                     cfo_cycles_per_symbol=float(acquisition.cfo),
                     smoothing=float(config.get('online_phase_tracking_smoothing', 0.5)))}
        for method in TRADITIONAL}
    rows = []
    for _ in range(frames):
        original = frame_to_device(env.next_frame(), device)
        visible = receiver_frame(original)
        trad_view = original.receiver_view()
        rx_hash = hashlib.sha256(original.rx_symbols.cpu().numpy().tobytes()).hexdigest()
        mask = original.data_mask
        bits = original.bits.bool()

        synchronize(device)
        began = time.perf_counter()
        logits, _ = receiver.step(model, visible, diagnostics=False)
        synchronize(device)
        neural_ms = (time.perf_counter() - began) * 1000.0
        errors = int(((logits[mask] >= 0) != bits[mask]).sum())
        rows.append(dict(seed=seed, snr_db=snr, frame_index=original.frame_index,
                         method=RECURSIVE, errors=errors, bits=int(mask.sum()),
                         elapsed_ms=neural_ms, rx_sha256=rx_hash,
                         uses_neural_network=True, uses_reward_or_data_labels=False))

        for method in TRADITIONAL:
            state = traditional[method]
            began = time.perf_counter()
            result = run_traditional_equalizer(
                method, trad_view, acquisition.mean, state['tail'], noise_equivalent_snr,
                state['phase'], residual_cfo_limit=float(config.get('residual_cfo_limit', 0.0012)))
            elapsed = (time.perf_counter() - began) * 1000.0
            state['tail'] = result.soft_tail
            errors = int(((result.logits[mask] >= 0) != bits[mask]).sum())
            rows.append(dict(seed=seed, snr_db=snr, frame_index=original.frame_index,
                             method=method, errors=errors, bits=int(mask.sum()),
                             elapsed_ms=elapsed, rx_sha256=rx_hash,
                             uses_neural_network=False,
                             uses_reward_or_data_labels=bool(
                                 result.extra.get('uses_reward_or_data_labels', False))))
        for row in rows[-len(TRADITIONAL) - 1:]:
            output_rows.write(json.dumps(row, ensure_ascii=False) + '\n')
        output_rows.flush()
    return rows


def window_of(index):
    for name, (start, stop) in WINDOWS.items():
        if start <= index < stop:
            return name
    return None


def summary(rows, seeds, frames):
    methods = [RECURSIVE, *TRADITIONAL]
    result = {'seeds': list(seeds), 'frames': frames, 'methods': methods,
              'per_snr': {}, 'fairness': {}}
    for snr in sorted({row['snr_db'] for row in rows}):
        payload = {'methods': {}, 'paired': {}}
        for method in methods:
            selected = [row for row in rows if row['snr_db'] == snr and row['method'] == method]
            if not selected:
                continue
            per_seed = {}
            for seed in seeds:
                cell = [row for row in selected if row['seed'] == seed]
                if cell:
                    per_seed[str(seed)] = sum(row['errors'] for row in cell) / sum(
                        row['bits'] for row in cell)
            windows = {}
            for name in WINDOWS:
                cell = [row for row in selected if window_of(row['frame_index']) == name]
                if cell:
                    windows[name] = sum(row['errors'] for row in cell) / sum(
                        row['bits'] for row in cell)
            payload['methods'][method] = {
                'ber': sum(row['errors'] for row in selected) / sum(row['bits'] for row in selected),
                'elapsed_ms': statistics.mean(row['elapsed_ms'] for row in selected),
                'per_seed': per_seed, 'windows': windows}
        for method in TRADITIONAL:
            if method not in payload['methods'] or RECURSIVE not in payload['methods']:
                continue
            diffs = []
            for seed in seeds:
                a = payload['methods'][RECURSIVE]['per_seed'].get(str(seed))
                b = payload['methods'][method]['per_seed'].get(str(seed))
                if a is not None and b is not None:
                    diffs.append(b - a)
            if len(diffs) > 1:
                mean = statistics.mean(diffs)
                sd = statistics.stdev(diffs)
                half = 1.96 * sd / (len(diffs) ** 0.5)
            else:
                mean, half = (diffs[0] if diffs else None), None
            payload['paired'][method] = {
                'traditional_minus_recursive': mean, 'ci95_halfwidth': half,
                'sessions': len(diffs), 'all_positive': all(d > 0 for d in diffs)}
        result['per_snr'][str(snr)] = payload
    result['fairness'] = {
        'per_frame_waveform_identical': all(
            len({row['rx_sha256'] for row in rows
                 if row['seed'] == seed and row['snr_db'] == snr
                 and row['frame_index'] == frame}) == 1
            for snr in {row['snr_db'] for row in rows} for seed in seeds
            for frame in range(frames)),
        'traditional_uses_neural_network': any(
            row['uses_neural_network'] for row in rows if row['method'] in TRADITIONAL),
        'traditional_uses_reward_or_data_labels': any(
            row['uses_reward_or_data_labels'] for row in rows if row['method'] in TRADITIONAL),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/eme_long_memory_v2_online_dd_tail_v1.json')
    parser.add_argument('--checkpoint', default='pretrained/eme_bce_all_32_20260905_pilot256/model_best.pt')
    parser.add_argument('--dynamics-file', default='docs/results/continual_v2_channel_dynamics_20261119/offline_estimate_10x11719.json')
    parser.add_argument('--dynamics-sha256', default='392cae39e89b9ffdd564a77bf3c3ebf852200c81bec43edcfdf7bc690e5a2e29')
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--snrs', nargs='+', type=int, default=[0, 5, 10, 15])
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    parser.add_argument('--rows', required=True)
    args = parser.parse_args()
    os.environ['RL4EQ_LINEAR_OPERATOR_BACKEND'] = 'fft'
    torch.set_num_threads(1)
    config = json.loads(resolve(args.config).read_text(encoding='utf8'))
    config['_dynamics_file'] = args.dynamics_file
    config['_dynamics_sha256'] = args.dynamics_sha256
    protocol = {
        'config': args.config, 'checkpoint': args.checkpoint,
        'dynamics_file': args.dynamics_file, 'dynamics_file_sha256': args.dynamics_sha256,
        'seeds': args.seeds, 'frames': args.frames, 'snrs': args.snrs,
        'methods': [RECURSIVE, *TRADITIONAL], 'purpose': 'development_traditional_comparison',
        'fairness': 'same episode/waveform, acquisition CIR/CFO, initial tail and pilot; '
                    'traditional no neural network and no Data/Reward labels.',
    }
    reserve_seeds(ROOT, experiment=args.experiment, seeds=args.seeds,
                  purpose='development', details=protocol)
    device = torch.device(args.device)
    model, _ = _load_branch(resolve(args.checkpoint), config, device)
    model.eval()
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(resolve(args.rows), 'w', encoding='utf8') as stream:
        for snr in args.snrs:
            for seed in args.seeds:
                rows.extend(run(config, model, args.checkpoint, seed=seed, snr=snr,
                                frames=args.frames, device=device, output_rows=stream))
    report = summary(rows, args.seeds, args.frames)
    report.update({'status': 'completed', 'config': args.config,
                   'checkpoint': args.checkpoint, 'snrs': args.snrs,
                   'dynamics_sha256': args.dynamics_sha256})
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    for snr, payload in report['per_snr'].items():
        print(f"snr={snr} " + ' '.join(
            f"{m}={payload['methods'][m]['ber']:.6f}" for m in report['methods']
            if m in payload['methods']), flush=True)


if __name__ == '__main__':
    main()
