import os
import re
import json
import numpy as np
import pandas as pd
from config_bi_xattn_v4 import *

patA = re.compile(r"^edi(\d+)_A$", re.I)
patB = re.compile(r"^edi(\d+)_B$", re.I)


def main():
    expr_keep = pd.read_csv(os.path.join(SPLIT_DIR, "expr_keep.txt"), header=None)[0].astype(str).tolist()
    site_keep = pd.read_csv(os.path.join(SPLIT_DIR, "site_keep.txt"), header=None)[0].astype(int).tolist()
    meta = pd.read_csv(os.path.join(SPLIT_DIR, "sample_meta.tsv"), sep="\t")
    tr = np.load(os.path.join(SPLIT_DIR, "idx_train.npy"))

    cols0 = pd.read_csv(DATA_TSV, sep="\t", nrows=0).columns.tolist()
    ediA = {int(patA.match(c).group(1)): c for c in cols0 if patA.match(str(c))}
    ediB = {int(patB.match(c).group(1)): c for c in cols0 if patB.match(str(c))}

    A_cols = [ediA[s] for s in site_keep]
    B_cols = [ediB[s] for s in site_keep]
    usecols = ["sample_id", "sample_name"] + expr_keep + A_cols + B_cols

    n = len(meta)
    nE = len(expr_keep)
    nS = len(site_keep)

    X_expr_raw = np.memmap(os.path.join(CACHE_DIR, "X_expr_raw.dat"), dtype=DTYPE, mode="w+", shape=(n, nE))
    X_a_logit_raw = np.memmap(os.path.join(CACHE_DIR, "X_a_logit_raw.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    Y_a_logit = np.memmap(os.path.join(CACHE_DIR, "Y_a_logit.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    Y_a_ratio = np.memmap(os.path.join(CACHE_DIR, "Y_a_ratio.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    Y_a_cov = np.memmap(os.path.join(CACHE_DIR, "Y_a_cov.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    Y_a_Acount = np.memmap(os.path.join(CACHE_DIR, "Y_a_Acount.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    Y_a_Bcount = np.memmap(os.path.join(CACHE_DIR, "Y_a_Bcount.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    A_valid_train = np.memmap(os.path.join(CACHE_DIR, "A_valid_train.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    A_valid_eval = np.memmap(os.path.join(CACHE_DIR, "A_valid_eval.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    cond_id = meta["cond_id"].astype(int).values.astype(np.int64)

    r = 0
    for chunk in pd.read_csv(DATA_TSV, sep="\t", usecols=usecols, chunksize=CHUNK_ROWS):
        sz = len(chunk)
        xe = chunk[expr_keep].to_numpy(np.float32, copy=False)
        A = chunk[A_cols].to_numpy(np.float32, copy=False)
        B = chunk[B_cols].to_numpy(np.float32, copy=False)

        if np.any(np.isfinite(A) & (A < 0)) or np.any(np.isfinite(B) & (B < 0)):
            raise ValueError("Editing read counts must be non-negative.")

        cov = A + B
        ratio = np.where(cov > 0, B / np.maximum(cov, EPS), 0.0).astype(np.float32)
        logit = np.where(cov >= MIN_COV_TRAIN, np.log((B + EPS) / (A + EPS)), np.nan).astype(np.float32)
        logit = np.clip(logit, -LOGIT_CLIP, LOGIT_CLIP)

        X_expr_raw[r:r + sz] = np.nan_to_num(xe, nan=0.0)
        X_a_logit_raw[r:r + sz] = np.nan_to_num(logit, nan=0.0)
        Y_a_logit[r:r + sz] = np.nan_to_num(logit, nan=0.0)
        Y_a_ratio[r:r + sz] = np.nan_to_num(ratio, nan=0.0)
        Y_a_cov[r:r + sz] = np.nan_to_num(cov, nan=0.0)
        Y_a_Acount[r:r + sz] = np.nan_to_num(A, nan=0.0)
        Y_a_Bcount[r:r + sz] = np.nan_to_num(B, nan=0.0)
        A_valid_train[r:r + sz] = (cov >= MIN_COV_TRAIN).astype(np.float32)
        A_valid_eval[r:r + sz] = (cov >= MIN_COV_EVAL).astype(np.float32)
        r += sz

    if r != n:
        raise RuntimeError(f"Read {r} matrix rows, but sample metadata contain {n} rows.")

    # train-only scaling: expression
    Xtr = np.asarray(X_expr_raw[tr], dtype=np.float64)
    expr_mean = Xtr.mean(axis=0)
    expr_std = np.maximum(Xtr.std(axis=0), 1e-6)
    np.save(os.path.join(CACHE_DIR, "expr_mean.npy"), expr_mean.astype(np.float32))
    np.save(os.path.join(CACHE_DIR, "expr_std.npy"), expr_std.astype(np.float32))

    X_expr_z = np.memmap(os.path.join(CACHE_DIR, "X_expr_z.dat"), dtype=DTYPE, mode="w+", shape=(n, nE))
    bs = 2048
    for i in range(0, n, bs):
        x = np.asarray(X_expr_raw[i:i + bs], dtype=np.float32)
        X_expr_z[i:i + bs] = np.clip((x - expr_mean) / expr_std, -20, 20).astype(np.float32)

    # train-only scaling: A logit
    Atr = np.asarray(Y_a_logit[tr], dtype=np.float64)
    Vtr = np.asarray(A_valid_train[tr], dtype=np.float64)
    cnt = Vtr.sum(axis=0)
    a_mean = np.where(cnt > 0, (Atr * Vtr).sum(axis=0) / np.maximum(cnt, 1), 0.0)
    a_var = np.where(cnt > 0, ((Atr - a_mean) ** 2 * Vtr).sum(axis=0) / np.maximum(cnt, 1), 1.0)
    a_std = np.maximum(np.sqrt(a_var), 1e-6)
    np.save(os.path.join(CACHE_DIR, "a_mean.npy"), a_mean.astype(np.float32))
    np.save(os.path.join(CACHE_DIR, "a_std.npy"), a_std.astype(np.float32))

    X_a_z = np.memmap(os.path.join(CACHE_DIR, "X_a_logit_z.dat"), dtype=DTYPE, mode="w+", shape=(n, nS))
    for i in range(0, n, bs):
        x = np.asarray(Y_a_logit[i:i + bs], dtype=np.float32)
        v = np.asarray(A_valid_train[i:i + bs], dtype=np.float32)
        z = (x - a_mean) / a_std
        z = np.where(v > 0, z, 0.0)
        X_a_z[i:i + bs] = np.clip(z, -20, 20).astype(np.float32)

    # train-only rare-site weights
    freq = cnt / max(len(tr), 1)
    base = np.power(np.maximum(freq, 1e-6), -RARE_SITE_ALPHA)
    med = np.median(base[np.isfinite(base)]) if np.isfinite(base).any() else 1.0
    med = max(float(med), 1e-6)
    site_w = (base / med).astype(np.float32)
    site_w = np.clip(site_w, RARE_SITE_W_MIN, RARE_SITE_W_MAX).astype(np.float32)
    np.save(os.path.join(CACHE_DIR, "site_weight.npy"), site_w)

    X_expr_raw.flush()
    X_a_logit_raw.flush()
    Y_a_logit.flush()
    Y_a_ratio.flush()
    Y_a_cov.flush()
    Y_a_Acount.flush()
    Y_a_Bcount.flush()
    A_valid_train.flush()
    A_valid_eval.flush()
    X_expr_z.flush()
    X_a_z.flush()
    np.save(os.path.join(CACHE_DIR, "cond_id.npy"), cond_id)

    info = {
        "n": int(n),
        "n_expr": int(nE),
        "n_site": int(nS),
        "n_cond": int(meta["cond_id"].max() + 1),
        "min_coverage_train": int(MIN_COV_TRAIN),
        "min_coverage_eval": int(MIN_COV_EVAL),
        "split_seed": int(SPLIT_SEED),
        "split_mode": SPLIT_MODE,
    }
    with open(os.path.join(CACHE_DIR, "cache_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))
    print(f"[site_weight] min={site_w.min():.4f} median={np.median(site_w):.4f} max={site_w.max():.4f}")


if __name__ == "__main__":
    main()
