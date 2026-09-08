
import os
import json
import numpy as np
import pandas as pd
import torch
from config_bi_xattn_v4 import *
from data_bi_v4 import make_loaders
from evaluation_masks_bi_v4 import build_evaluation_inputs
from model_bi_xattn_v4 import BiCrossAttentionNet


@torch.no_grad()
def predict_mode(model, loader, device, mode):
    model.eval()

    all_ye_true = []
    all_ye_pred = []

    all_ya_ratio_true = []
    all_ya_ratio_pred = []

    all_ya_logit_true = []
    all_ya_logit_pred = []

    all_a_valid_eval = []
    all_e_eval_mask = []
    all_a_eval_mask = []
    all_cond_id = []

    all_xe = []
    all_xa = []

    row_offset = 0
    for batch in loader:
        xe, xa, ye, ya_logit, ya_ratio, ya_cov, ya_A, ya_B, a_valid_tr, a_valid_ev, wA, cid = batch

        xe = xe.to(device)
        xa = xa.to(device)
        ye = ye.to(device)
        ya_logit = ya_logit.to(device)
        ya_ratio = ya_ratio.to(device)
        a_valid_ev = a_valid_ev.to(device)
        cid = cid.to(device)

        xe_in, xa_in, mE, mA, e_eval, a_eval = build_evaluation_inputs(
            xe, xa, a_valid_ev, mode, row_offset=row_offset
        )

        pred_e, pred_a_logit, pred_a_ratio = model(xe_in, xa_in, mE, mA, cid)

        all_ye_true.append(ye.cpu().numpy().astype(np.float32))
        all_ye_pred.append(pred_e.cpu().numpy().astype(np.float32))

        all_ya_ratio_true.append(ya_ratio.cpu().numpy().astype(np.float32))
        all_ya_ratio_pred.append(pred_a_ratio.cpu().numpy().astype(np.float32))

        all_ya_logit_true.append(ya_logit.cpu().numpy().astype(np.float32))
        all_ya_logit_pred.append(pred_a_logit.cpu().numpy().astype(np.float32))

        all_a_valid_eval.append(a_valid_ev.cpu().numpy().astype(np.float32))
        all_e_eval_mask.append(e_eval.cpu().numpy().astype(np.float32))
        all_a_eval_mask.append(a_eval.cpu().numpy().astype(np.float32))
        all_cond_id.append(cid.cpu().numpy().astype(np.int64))

        all_xe.append(xe.cpu().numpy().astype(np.float32))
        all_xa.append(xa.cpu().numpy().astype(np.float32))
        row_offset += xe.shape[0]

    out = {
        "ye_true": np.concatenate(all_ye_true, axis=0),
        "ye_pred": np.concatenate(all_ye_pred, axis=0),

        "ya_ratio_true": np.concatenate(all_ya_ratio_true, axis=0),
        "ya_ratio_pred": np.concatenate(all_ya_ratio_pred, axis=0),

        "ya_logit_true": np.concatenate(all_ya_logit_true, axis=0),
        "ya_logit_pred": np.concatenate(all_ya_logit_pred, axis=0),

        "a_valid_eval": np.concatenate(all_a_valid_eval, axis=0),
        "e_eval_mask": np.concatenate(all_e_eval_mask, axis=0),
        "a_eval_mask": np.concatenate(all_a_eval_mask, axis=0),
        "cond_id": np.concatenate(all_cond_id, axis=0),

        "xe_input": np.concatenate(all_xe, axis=0),
        "xa_input": np.concatenate(all_xa, axis=0),
    }
    return out


def main():
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    with open(os.path.join(CACHE_DIR, "cache_info.json"), "r") as f:
        ci = json.load(f)

    _, _, _, dl_te = make_loaders()

    idx_te = np.load(os.path.join(SPLIT_DIR, "idx_test.npy"))
    meta = pd.read_csv(os.path.join(SPLIT_DIR, "sample_meta.tsv"), sep="\t")
    meta_te = meta.iloc[idx_te].reset_index(drop=True).copy()

    model = BiCrossAttentionNet(ci["n_expr"], ci["n_site"], ci["n_cond"]).to(device)

    ckpt = os.path.join(MODEL_DIR, f"{FINAL_CKPT_PHASE}_best.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    print("[INFO] exporting recon predictions ...")
    recon = predict_mode(model, dl_te, device, "recon")

    print("[INFO] exporting a_from_e predictions ...")
    a_from_e = predict_mode(model, dl_te, device, "a_from_e")

    print("[INFO] exporting e_from_a predictions ...")
    e_from_a = predict_mode(model, dl_te, device, "e_from_a")

    out_fp = os.path.join(RUN_DIR, "model_performance", "eval_cache_test.npz")
    os.makedirs(os.path.dirname(out_fp), exist_ok=True)

    np.savez_compressed(
        out_fp,

        ye_true=recon["ye_true"],

        ye_pred_recon=recon["ye_pred"],
        ye_pred_a_from_e=a_from_e["ye_pred"],
        ye_pred_e_from_a=e_from_a["ye_pred"],

        ya_ratio_true=recon["ya_ratio_true"],
        ya_ratio_pred_recon=recon["ya_ratio_pred"],
        ya_ratio_pred_a_from_e=a_from_e["ya_ratio_pred"],
        ya_ratio_pred_e_from_a=e_from_a["ya_ratio_pred"],

        ya_logit_true=recon["ya_logit_true"],
        ya_logit_pred_recon=recon["ya_logit_pred"],
        ya_logit_pred_a_from_e=a_from_e["ya_logit_pred"],
        ya_logit_pred_e_from_a=e_from_a["ya_logit_pred"],

        a_valid_eval=recon["a_valid_eval"],
        e_recon_mask=recon["e_eval_mask"],
        a_recon_mask=recon["a_eval_mask"],
        cond_id=recon["cond_id"],

        xe_input_test=recon["xe_input"],
        xa_input_test=recon["xa_input"],
        idx_test=idx_te.astype(np.int64),
        final_ckpt_phase=np.asarray(FINAL_CKPT_PHASE),
        split_seed=np.asarray(SPLIT_SEED, dtype=np.int64),
        recon_eval_seed=np.asarray(RECON_EVAL_SEED, dtype=np.int64),
        recon_mask_expression_rate=np.asarray(RECON_EVAL_MASK_E, dtype=np.float32),
        recon_mask_editing_rate=np.asarray(RECON_EVAL_MASK_A, dtype=np.float32),
    )

    meta_fp = os.path.join(RUN_DIR, "model_performance", "eval_cache_test.sample_meta.tsv")
    meta_te.to_csv(meta_fp, sep="\t", index=False)

    print(f"[DONE] saved npz: {out_fp}")
    print(f"[DONE] saved meta: {meta_fp}")
    print("[SHAPES]")
    print("  ye_true:", recon["ye_true"].shape)
    print("  ya_ratio_true:", recon["ya_ratio_true"].shape)
    print("  a_valid_eval:", recon["a_valid_eval"].shape)
    print("  e_recon_mask:", recon["e_eval_mask"].shape)
    print("  a_recon_mask:", recon["a_eval_mask"].shape)
    print("  xe_input_test:", recon["xe_input"].shape)
    print("  xa_input_test:", recon["xa_input"].shape)


if __name__ == "__main__":
    main()
