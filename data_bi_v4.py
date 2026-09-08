import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from config_bi_xattn_v4 import *


class BiDataset(Dataset):
    def __init__(self, split):
        with open(os.path.join(CACHE_DIR, "cache_info.json"), "r") as f:
            ci = json.load(f)
        self.n = int(ci["n"])
        self.n_expr = int(ci["n_expr"])
        self.n_site = int(ci["n_site"])

        self.Xe = np.memmap(os.path.join(CACHE_DIR, "X_expr_z.dat"),
                            dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_expr))
        self.Xa = np.memmap(os.path.join(CACHE_DIR, "X_a_logit_z.dat"),
                            dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.Ye = np.memmap(os.path.join(CACHE_DIR, "X_expr_z.dat"),
                            dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_expr))
        self.Ya_logit = np.memmap(os.path.join(CACHE_DIR, "Y_a_logit.dat"),
                                  dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.Ya_ratio = np.memmap(os.path.join(CACHE_DIR, "Y_a_ratio.dat"),
                                  dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.Ya_cov = np.memmap(os.path.join(CACHE_DIR, "Y_a_cov.dat"),
                                dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.Ya_A = np.memmap(os.path.join(CACHE_DIR, "Y_a_Acount.dat"),
                              dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.Ya_B = np.memmap(os.path.join(CACHE_DIR, "Y_a_Bcount.dat"),
                              dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.A_valid_train = np.memmap(os.path.join(CACHE_DIR, "A_valid_train.dat"),
                                       dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.A_valid_eval = np.memmap(os.path.join(CACHE_DIR, "A_valid_eval.dat"),
                                      dtype=np.dtype(DTYPE), mode="r", shape=(self.n, self.n_site))
        self.cond_id = np.load(os.path.join(CACHE_DIR, "cond_id.npy"))
        self.site_weight = np.load(os.path.join(CACHE_DIR, "site_weight.npy")).astype(np.float32)
        self.idx = np.load(os.path.join(SPLIT_DIR, f"idx_{split}.npy"))

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        rid = int(self.idx[i])

        xe = np.array(self.Xe[rid], copy=True)
        xa = np.array(self.Xa[rid], copy=True)
        ye = np.array(self.Ye[rid], copy=True)
        ya_logit = np.array(self.Ya_logit[rid], copy=True)
        ya_ratio = np.array(self.Ya_ratio[rid], copy=True)
        ya_cov = np.array(self.Ya_cov[rid], copy=True)
        ya_A = np.array(self.Ya_A[rid], copy=True)
        ya_B = np.array(self.Ya_B[rid], copy=True)
        av_tr = np.array(self.A_valid_train[rid], copy=True)
        av_ev = np.array(self.A_valid_eval[rid], copy=True)
        cid = int(self.cond_id[rid])

        # count-aware / rare-aware weights
        wA = np.log1p(ya_cov).astype(np.float32) * self.site_weight

        return (
            torch.from_numpy(np.nan_to_num(xe, nan=0.0)),
            torch.from_numpy(np.nan_to_num(xa, nan=0.0)),
            torch.from_numpy(np.nan_to_num(ye, nan=0.0)),
            torch.from_numpy(np.nan_to_num(ya_logit, nan=0.0)),
            torch.from_numpy(np.nan_to_num(ya_ratio, nan=0.0)),
            torch.from_numpy(np.nan_to_num(ya_cov, nan=0.0)),
            torch.from_numpy(np.nan_to_num(ya_A, nan=0.0)),
            torch.from_numpy(np.nan_to_num(ya_B, nan=0.0)),
            torch.from_numpy(np.nan_to_num(av_tr, nan=0.0)),
            torch.from_numpy(np.nan_to_num(av_ev, nan=0.0)),
            torch.from_numpy(np.nan_to_num(wA, nan=0.0)),
            torch.tensor(cid, dtype=torch.long),
        )


def make_loaders():
    ds_tr = BiDataset("train")
    ds_va = BiDataset("val")
    ds_te = BiDataset("test")

    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=False)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=False)
    return ds_tr, dl_tr, dl_va, dl_te