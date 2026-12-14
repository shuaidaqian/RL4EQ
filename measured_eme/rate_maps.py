"""为两种较高符号率直接在原始训练观测上分箱。"""
import numpy as np

from .observations import DATA, files, profile


def extract():
    from astropy.io import fits
    train = {}
    for entry, path in files("camras"):
        if entry["role"] != "train":
            continue
        a, h = fits.getdata(path, header=True)
        for rate in (20, 40):
            for q in (1, 2):
                w, _, _ = profile(a, h, q, rate)
                train.setdefault(f"train_{rate}_q{q}", []).append(w)
    if len(train) != 4 or not all(len(g) == 3 for g in train.values()):
        raise ValueError("需要三组训练日观测")
    np.savez_compressed(DATA/"fast.npz", **{k:np.mean(g, axis=0) for k,g in train.items()})


if __name__ == "__main__":
    extract()
