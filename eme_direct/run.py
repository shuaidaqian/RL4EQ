"""同一实测复抽头轨迹上的虚拟数据回放。接收进程不拿到随机种子、轨迹或数据位。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_chirp.extract import (SOURCE, OUTPUT, PLAN as TRACE, LOCK as TRACE_LOCK, key,
                               manifest as chirp_inputs)
from eme_chirp.replay import propagate
from eme_chirp.source import RATE, TAPS
from eme_high.run import manifest as high_inputs
from eme_predict.experiment import (ROOT, LAYOUT, acquisition_noise, digest, environment, finish,
                                    git_head, read, reserve_seeds, score, verify_git, write_json)
from .analysis import analyze, verify
from .receiver import submit


PLAN = ROOT / "docs/protocols/eme_direct01.json"
LOCK = PLAN.with_suffix(".lock.json")


def manifest():
    paths = {**chirp_inputs(), **high_inputs()}
    for p in [PLAN, TRACE_LOCK, *sorted((ROOT / "eme_direct").glob("*.py"))]:
        paths[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(sorted(paths.items()))


def verify_traces(plan):
    ids = read(SOURCE)["evaluation"]
    folder = ROOT / "docs/results" / plan["trajectories"]
    run, summary = read(folder / "run.json"), read(folder / "summary.json")
    if (run["inputs"] != read(TRACE_LOCK) or run["mode"] != "evaluation"
            or run["plan"] != read(TRACE) or run["selected"] != ids or list(summary["records"]) != ids):
        raise ValueError("复轨迹来源与方案不符")
    paths = {}
    for stamp in ids:
        path = ROOT / "artifacts" / plan["trajectories"] / (key(stamp)+".npy")
        paths[stamp] = digest(path)
        if paths[stamp] != summary["records"][stamp]["trajectory_sha256"]:
            raise ValueError("本地复轨迹的摘要不符")
    return paths


def generate(plan, seed, h):
    if h.shape != (2400, TAPS) or not np.isfinite(h).all():
        raise ValueError("非预定复轨迹")
    rng = np.random.default_rng(seed)
    n = 1024*(plan["frames"]+plan["acquisition"])
    x = rng.choice([-1., 1.], n+TAPS-1)
    noise = (rng.standard_normal(n) + 1j*rng.standard_normal(n))/np.sqrt(2.)
    scale = float(np.sqrt(np.mean(np.sum(abs(h)**2, axis=1))))
    if not 0 < scale < np.inf:
        raise ValueError("复轨迹能量无效")
    y = propagate(h/scale, plan["first"], x)
    return x[TAPS-1:], y, noise


def pair(plan, noisy, delta):
    n = plan["acquisition"]*1024
    start = (plan["event_frame"]+plan["acquisition"])*1024 + plan["event_index"]
    rx = noisy[n:].reshape(-1, 1024)
    if len(rx) != plan["frames"] or start >= len(noisy):
        raise ValueError("人工跳变超出范围")
    alt = noisy.copy()
    time = np.arange(len(noisy)-start)/RATE
    alt[start:] *= np.exp((2j*np.pi*delta)*time)
    return rx, alt[n:].reshape(-1, 1024)


def run_trial(pool, plan, storage, seed, span, delta):
    # 清洁波形与噪声在接收进程外保存，避免中断后再抽取同一组随机数。
    path = storage / f"{seed}.npz"
    with np.load(path, allow_pickle=False) as f:
        x, clean, noise = f["tx"], f["signal"], f["noise"]
    block = plan["acquisition"]
    frames = x.reshape(-1, 1024)[block:]
    pilots = frames[:, LAYOUT.pilots].copy()
    audit = dict(seed=seed, stimulus=digest(path), delta=delta, snrs=[],
                 signal_power=float(np.mean(abs(clean)**2)), common_prefix=True)
    data = []
    for db in plan["snrs"]:
        noisy = clean + 10**(-db/20.)*noise
        estimate = acquisition_noise(x[:2560], noisy[:2560], TAPS)
        waves = pair(plan, noisy, delta)
        hashes = [sha256(y.tobytes()).hexdigest() for y in waves]
        audit["snrs"].append(dict(snr=db, noise=estimate, hashes=hashes))
        jobs = [pool.submit(submit, plan["arms"], span, estimate, y, pilots) for y in waves]
        results = [j.result() for j in jobs]
        if not np.array_equal(results[0][0][:, :plan["event_frame"]], results[1][0][:, :plan["event_frame"]]):
            raise ArithmeticError("共同波形前缀上的判决不同")
        # 同一信噪比两种条件的全部方法均提交完判决后才送评分器。
        truth = frames[:, LAYOUT.data] > 0
        group = []
        for packed, stats in results:
            bits = np.unpackbits(packed, axis=-1).astype(bool)
            group.append(score(list(zip(bits, stats, strict=True)), truth))
        data.append(np.stack(group))
        print(seed, db, flush=True)
    return np.stack(data), audit


def batch(plan, paths, folder, storage, workers):
    inputs = ROOT / "artifacts" / plan["trajectories"]
    configs = read(OUTPUT)["configs"]
    assignments = np.array(plan["seeds"], int).reshape(len(paths), plan["repeats"]).tolist()
    for stamp, seeds in zip(paths, assignments, strict=True):
        path = inputs / (key(stamp)+".npy")
        if digest(path) != paths[stamp]:
            raise ValueError("复轨迹变化")
        h = np.load(path, allow_pickle=False)
        for seed in seeds:
            x, y, noise = generate(plan, seed, h)
            with (storage / f"{seed}.npz").open("xb") as f:
                np.savez_compressed(f, tx=x, signal=y, noise=noise)
        print(stamp, "输入就绪", flush=True)
    audit = {}
    with ProcessPoolExecutor(workers) as pool:
        for stamp, seeds in zip(paths, assignments, strict=True):
            span = configs[stamp]["span_hz"]
            outputs, trials = [], []
            for seed, delta in zip(seeds, plan["delta_hz"], strict=True):
                d, meta = run_trial(pool, plan, storage, seed, span, delta)
                outputs.append(d)
                trials.append(meta)
                with (storage / f"result_{seed}.npz").open("xb") as f:
                    np.savez_compressed(f, data=d)
            data = np.stack(outputs)
            verify(plan, data)
            target = folder / (key(stamp)+".npz")
            with target.open("xb") as f:
                np.savez_compressed(f, data=data)
            record = dict(trials=trials, sha256=digest(target), span_hz=span)
            audit[stamp] = record
            write_json(storage / (key(stamp)+".json"), record)
    write_json(folder / "audit.json", audit)


def execute(plan, inputs, workers):
    paths = verify_traces(plan)
    name = plan["experiment"]
    folder = ROOT / "docs/results" / name
    storage = ROOT / "artifacts" / name
    if folder.exists() or storage.exists() or workers not in (1, 2):
        raise ValueError("输出已存在或进程数无效")
    verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    run = dict(plan=plan, inputs=inputs, trajectories=paths, workers=workers, commit=git_head(),
               env=environment())
    registry = reserve_seeds(ROOT, experiment=name, seeds=plan["seeds"], purpose=plan["purpose"],
                             details=dict(commit=run["commit"], protocol=PLAN.name,
                                          lock=sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()))
    try:
        folder.mkdir(parents=True)
        storage.mkdir(parents=True)
        write_json(folder / "run.json", run)
        batch(plan, paths, folder, storage, workers)
        if manifest() != inputs or verify_traces(plan) != paths:
            raise RuntimeError("运行输入改变")
        write_json(folder / "summary.json", analyze(plan, folder))
    except BaseException as exc:
        finish(registry, name, "failed", str(exc) or type(exc).__name__)
        raise
    finish(registry, name, "completed", "六段实测复轨迹和十二次独立虚拟载荷的逐帧评分完成。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    inputs = manifest()
    if args.seal:
        write_json(LOCK, inputs)
        return
    if read(LOCK) != inputs:
        raise ValueError("程序与预登记不符")
    execute(read(PLAN), inputs, args.workers)


if __name__ == "__main__":
    main()
