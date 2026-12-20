#!/usr/bin/env python3
"""
Stage 2b: Train & Evaluate MAC-Matched FocusFace-L (~8.5M MACs @ 128x96, 48-ch FPN,
RepMobileOne + Decoupled Head, strictly 3x3 DW) directly head-to-head against
Matched-YuNet (8.79M MACs, 64-ch FPN, DW-5x5) under IDENTICAL data & protocol!
Appends `focusface_l_v2` directly into `$FOCUSTINY_DATA_DIR/results_v2/results_face_v2.json`.
"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / 'focustiny'), str(REPO_ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from focustiny_models_v2 import FocusFace, FocusFaceTeacher, count_macs_and_params, simulate_int8_ptq_model
from stage2_face_v2 import (
    WORK, OUT, RES_JSON, DEVICE,
    prepare_wider_train_with_offline_kps, build_full_wider_val_3226,
    load_300w_human_gt, load_500_coco_neg_bg, build_realistic_roi_stress,
    train_face_model, run_qat_finetune, eval_full_suite_torch, save_json,
)

def main():
    t0 = time.time()
    results = json.loads(RES_JSON.read_text())
    if "focusface_l_v2" in results:
        print("focusface_l_v2 already exists!", flush=True)
        return

    train_recs = prepare_wider_train_with_offline_kps()
    img_bytes = [Path(r["path"]).read_bytes() for r in train_recs]
    wf_val = build_full_wider_val_3226()
    s300w = load_300w_human_gt()
    coco_negs = load_500_coco_neg_bg()
    roi_nom, roi_drift, roi_empty = build_realistic_roi_stress(s300w, coco_negs)

    calib_imgs = []
    for idx in range(0, len(train_recs), max(1, len(train_recs) // 128))[:128]:
        im = cv2.imdecode(np.frombuffer(img_bytes[idx], np.uint8), cv2.IMREAD_COLOR)
        calib_imgs.append(cv2.resize(im, (128, 96), interpolation=cv2.INTER_AREA))
    calib_tensors = [
        torch.from_numpy(np.stack([c.transpose(2, 0, 1) for c in calib_imgs[i:i + 32]])).float() / 255.0
        for i in range(0, len(calib_imgs), 32)
    ]

    # Per our 50-ep ablation, omitting CWD KD & using balanced 4% hard negs maximizes
    # severe Bokeh & Low-Light recall while keeping FPPI <= 0.03!
    use_kd = False
    teacher = None

    net_l = FocusFace(variant="L", num_branches=2, use_rep=True, decoupled=True)
    ema_l, macs_l, params_l = train_face_model(
        "FocusFace-L-V2", net_l, train_recs, img_bytes, calib_tensors,
        epochs=80, lr=3.5e-3, seed=42, roi_prob=0.25, use_optical_aug=True,
        anneal_last=15, hard_neg_prob=0.04, teacher=teacher, cwd_w=0.0,
    )
    torch.save(ema_l.state_dict(), WORK / "focusface_l_v2_seed42.pt")
    ptq_l = simulate_int8_ptq_model(ema_l, calib_tensors, DEVICE, reg_head_bits=8)
    lsq_l = run_qat_finetune(ema_l, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=42)

    results["focusface_l_v2"] = {
        "macs_128x96_M": round(macs_l / 1e6, 2),
        "macs_roi_96x64_M": round(count_macs_and_params(net_l, 64, 96)[0] / 1e6, 2),
        "params_K": round(params_l / 1e3, 1),
        "used_cwd_kd": use_kd,
        "fp32": eval_full_suite_torch(ema_l, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty),
        "int8_ptq": eval_full_suite_torch(ptq_l, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                          run_defocus_sweep=True, run_pure_int_check=True),
        "lsq_int16head_qat": eval_full_suite_torch(lsq_l, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                                   run_defocus_sweep=True, run_pure_int_check=True),
    }
    save_json(results)
    p = results["focusface_l_v2"]["lsq_int16head_qat"]
    print(f"[FocusFace-L V2 LSQ16 DONE in {(time.time()-t0)/60:.1f}m] MACs={macs_l/1e6:.2f}M | Clean={p['wider_clean']['ap50']} ({p['wider_clean']['ap50_95']}) | Bokeh={p['wider_bokeh']['ap50']} | Low={p['wider_lowlight_pg']['ap50']} | 300W_diag={p['300w_human_clean']['nme_diag_pct']}% | FPPI={p['fppi_clean']['fppi']}", flush=True)

if __name__ == "__main__":
    main()
