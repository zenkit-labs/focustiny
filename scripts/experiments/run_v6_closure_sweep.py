#!/usr/bin/env python3
"""
FocusTiny V6 Final Accept Closure Script:
  1. Unified WIDER_train-calibrated SCRFD-500M INT8 PTQ checkpoint evaluated on BOTH:
       - Table II full suite (>=10px WIDER, 300W, FPPI, blur=2 multi-threshold)
       - Table III size-unfiltered WIDER (38,726 faces) across score floors {0.01, 0.05, 0.10, 0.20}!
     Plus score-floor sensitivity {0.01, 0.05, 0.10, 0.20} on YuNet-2023 (FP32) & SCRFD-500M (FP32)
     and FocusFace-L-CWD (seed 42 LSQ16, trained cleanly with teacher).
  2. Matched-FastestDet FULL 3-SEED {42, 1024, 2025} at EXACT 50 EPOCHS (matching FocusAnimal-L's
     50-epoch schedule 100% verbatim!) + FULL 3-seed bilateral vs unilateral eye visibility split!
  3. FocusAnimal-L seeds 1024 & 2025 bilateral vs unilateral eye visibility split (combining with
     existing seed 42 -> FULL 3-seed {42, 1024, 2025} eye visibility split on BOTH wildlife models!).

Saves incrementally after every step to:
  $FOCUSTINY_DATA_DIR/results_v2/results_v6_closure.json
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / 'focustiny'), str(REPO_ROOT / 'scripts'), str(REPO_ROOT / 'scripts' / 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from focustiny.degradations import apply_deterministic_stress_v2
from focustiny.models import (
    FocusFace, FocusFaceTeacher, FocusAnimal, MatchedFastestDetBaseline,
    simulate_int8_ptq_model,
)
from focustiny.evaluation import compute_face_metrics_v2, compute_independent_eye_nme, compute_fppi
from train_face import (
    WORK, OUT, DEVICE,
    prepare_wider_train_with_offline_kps, build_full_wider_val_3226,
    load_300w_human_gt, load_500_coco_neg_bg,
    train_face_model, run_qat_finetune, predict_batch_torch, compute_real_blur_recall,
)
from train_wildlife import (
    load_cub200_official, load_ap10k_official, load_coco_val_disjoint,
    cache_resized_jpegs, build_eval_caches, train_animal_model,
    run_animal_lsq_qat, eval_animal_suite, predict_animal_batch,
)
from run_visibility_and_blur2_sweep import build_wider_val_unfiltered_gts, eval_eye_visibility_split

V6_JSON = OUT / "results_v6_closure.json"


def save_v6(d):
    V6_JSON.write_text(json.dumps(d, indent=2))


def eval_score_floor_sensitivity_from_preds(preds_low_floor, gts_unfilt, floors=(0.01, 0.05, 0.10, 0.20)):
    out = {}
    for fl in floors:
        filt = [[p for p in ps if p["score"] >= fl] for ps in preds_low_floor]
        m = compute_face_metrics_v2(filt, gts_unfilt, compute_coco_ap=False)
        out[f"floor_{fl:.2f}"] = m["ap50"]
    return out


def eval_unified_scrfd_and_score_floors(wf_val, gts_unfilt, s300w, coco_negs, train_recs, img_bytes):
    """
    Build ONE single WIDER_train-calibrated SCRFD-500M INT8 QDQ checkpoint (zero val leakage!)
    and run BOTH the full Table II suite AND size-unfiltered score-floor sensitivity {0.01, 0.05, 0.10, 0.20}
    for YuNet-2023 FP32, SCRFD-500M FP32, and SCRFD-500M INT8 PTQ!
    """
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
    from insightface.model_zoo.scrfd import SCRFD

    base_imgs = [r["im128"] for r in wf_val]
    gts_all   = [r["gts_all"] for r in wf_val]
    gts_blur2 = [r["gts_blur2"] for r in wf_val]
    imgs_300  = [s["im128"] for s in s300w]
    res = {}

    # 1) YuNet-2023 FP32 score-floor sensitivity (det_thresh=0.01!)
    yunet_onnx = str(WORK / "baselines/yunet_2023mar.onnx")
    det_yn = cv2.FaceDetectorYN.create(yunet_onnx, "", (128, 96), 0.01, 0.40, 200)
    yn_floors = {}
    for mode in ("clean", "bokeh", "lowlight_pg"):
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds = []
        for im in imgs:
            _, faces = det_yn.detect(im)
            ps = []
            if faces is not None:
                for f in faces:
                    ps.append({"score": float(f[14]), "cls": 0, "box": [float(f[0]), float(f[1]), float(f[0]+f[2]), float(f[1]+f[3])]})
            preds.append(ps)
        yn_floors[mode] = eval_score_floor_sensitivity_from_preds(preds, gts_unfilt)
    res["yunet_2023_fp32_score_floors"] = yn_floors

    # 2) Unified WIDER_train-calibrated SCRFD-500M INT8 PTQ (128 WIDER_train imgs, zero val leakage!)
    det_onnx = os.environ.get("SCRFD_500M_ONNX", str(Path.home() / ".insightface/models/buffalo_s/det_500m.onnx"))
    int8_onnx = WORK / "baselines/scrfd500m_int8_traincal_v6.onnx"
    if not int8_onnx.exists():
        sess_tmp = ort.InferenceSession(det_onnx, providers=["CPUExecutionProvider"])
        in_name = sess_tmp.get_inputs()[0].name
        del sess_tmp
        cal_data = []
        for idx in range(0, len(train_recs), max(1, len(train_recs) // 128))[:128]:
            im = cv2.imdecode(np.frombuffer(img_bytes[idx], np.uint8), cv2.IMREAD_COLOR)
            im128 = cv2.resize(im, (128, 96), interpolation=cv2.INTER_AREA)
            blob = cv2.dnn.blobFromImage(im128, 1.0 / 128.0, (128, 96), (127.5, 127.5, 127.5), swapRB=True)
            cal_data.append({in_name: blob})
        class _Cal(CalibrationDataReader):
            def __init__(self, items): self.it = iter(items)
            def get_next(self): return next(self.it, None)
        quantize_static(
            det_onnx, str(int8_onnx), _Cal(cal_data),
            quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        )

    def _run_scrfd(model_p, imgs, thr=0.01, max_num=200):
        sc = SCRFD(model_file=str(model_p))
        sc.prepare(ctx_id=0, input_size=(128, 96), det_thresh=thr)
        ps_all = []
        for im in imgs:
            bboxes, kpss = sc.detect(im, input_size=(128, 96), max_num=max_num)
            ps = []
            if bboxes is not None:
                for bi in range(len(bboxes)):
                    b = bboxes[bi]
                    kp = kpss[bi] if kpss is not None else None
                    eyes = [(float(kp[0, 0]), float(kp[0, 1])), (float(kp[1, 0]), float(kp[1, 1]))] if kp is not None else None
                    ps.append({"score": float(b[4]), "cls": 0, "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])], "eyes": eyes})
            ps_all.append(ps)
        return ps_all

    # Score-floor sensitivity on SCRFD FP32
    sc_fp_floors = {}
    for mode in ("clean", "bokeh", "lowlight_pg"):
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds = _run_scrfd(det_onnx, imgs, thr=0.01, max_num=200)
        sc_fp_floors[mode] = eval_score_floor_sensitivity_from_preds(preds, gts_unfilt)
    res["scrfd_500m_fp32_score_floors"] = sc_fp_floors

    # Full unified Table II + Table III suite on WIDER_train-calibrated SCRFD-500M INT8
    sc_i8_full = {"input_size": "128x96", "macs_M": 19.65, "calib": "WIDER_train_128"}
    sc_i8_floors = {}
    for mode in ("clean", "bokeh", "log_gamma", "motion", "lowlight_pg"):
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds_012 = _run_scrfd(int8_onnx, imgs, thr=0.12, max_num=100)
        sc_i8_full[f"wider_{mode}"] = compute_face_metrics_v2(preds_012, gts_all, compute_coco_ap=True)
        if mode in ("clean", "bokeh", "lowlight_pg"):
            preds_001 = _run_scrfd(int8_onnx, imgs, thr=0.01, max_num=200)
            sc_i8_floors[mode] = eval_score_floor_sensitivity_from_preds(preds_001, gts_unfilt)
        if mode == "clean":
            sc_i8_full["wider_real_blur2_recall"] = compute_real_blur_recall(preds_012, gts_blur2, score_thr=0.28)
            sc_i8_full["blur2_curve"] = {
                f"thr_{t:.2f}": compute_real_blur_recall(preds_012, gts_blur2, score_thr=t)
                for t in (0.15, 0.20, 0.28, 0.35)
            }
    sweep = {}
    for r in (0, 2, 3, 5, 7):
        imgs_r = [apply_deterministic_stress_v2(im, f"bokeh_r{r}") for im in base_imgs]
        sweep[f"r{r}"] = compute_face_metrics_v2(_run_scrfd(int8_onnx, imgs_r, thr=0.12, max_num=100), gts_all, compute_coco_ap=False)["ap50"]
    sc_i8_full["defocus_sweep_ap50"] = sweep
    for mode in ("clean", "bokeh"):
        im_300 = [apply_deterministic_stress_v2(im, mode) for im in imgs_300]
        sc_i8_full[f"300w_human_{mode}"] = compute_independent_eye_nme(_run_scrfd(int8_onnx, im_300, thr=0.12, max_num=100), s300w)
        im_neg = [apply_deterministic_stress_v2(im, mode) for im in coco_negs]
        sc_i8_full[f"fppi_{mode}"] = compute_fppi(_run_scrfd(int8_onnx, im_neg, thr=0.12, max_num=100), score_thr=0.45)

    res["scrfd_500m_int8_traincal_table2"] = sc_i8_full
    res["scrfd_500m_int8_traincal_score_floors"] = sc_i8_floors
    print("[V6 Unified SCRFD INT8 + Score Floors]", json.dumps({
        "scrfd_i8_t2": {k: sc_i8_full[k]["ap50"] for k in ("wider_clean", "wider_bokeh", "wider_log_gamma", "wider_motion", "wider_lowlight_pg")},
        "scrfd_i8_300w": sc_i8_full["300w_human_clean"],
        "scrfd_i8_fppi": sc_i8_full["fppi_clean"],
        "yn_low_floors": yn_floors["lowlight_pg"],
        "sc_fp_low_floors": sc_fp_floors["lowlight_pg"],
        "sc_i8_low_floors": sc_i8_floors["lowlight_pg"],
    }, indent=2), flush=True)
    return res


def main():
    t_all = time.time()
    v6 = json.loads(V6_JSON.read_text()) if V6_JSON.exists() else {}

    # ------------------------------------------------------------------
    # PART A: Unified SCRFD-500M INT8 + Score-Floor Sensitivity {0.01..0.20}
    # ------------------------------------------------------------------
    need_face = any(k not in v6 for k in ("unified_scrfd_and_floors", "focusface_l_cwd_s42_score_floors"))
    if need_face:
        wf_val = build_full_wider_val_3226()
        gts_unfilt = build_wider_val_unfiltered_gts()
        s300w = load_300w_human_gt()
        coco_negs = load_500_coco_neg_bg()
        train_recs = prepare_wider_train_with_offline_kps()
        img_bytes = [Path(r["path"]).read_bytes() for r in train_recs]

        if "unified_scrfd_and_floors" not in v6:
            print("\n=== [1/4] Unified WIDER_train-Calibrated SCRFD-500M INT8 + Score-Floor Sensitivity ===", flush=True)
            v6["unified_scrfd_and_floors"] = eval_unified_scrfd_and_score_floors(
                wf_val, gts_unfilt, s300w, coco_negs, train_recs, img_bytes
            )
            save_v6(v6)

        if "focusface_l_cwd_s42_score_floors" not in v6:
            print("\n=== [2/4] FocusFace-L-CWD (seed=42, LSQ16) Score-Floor Sensitivity {0.01, 0.05, 0.10, 0.20} ===", flush=True)
            t0 = time.time()
            calib_imgs = []
            for idx in range(0, len(train_recs), max(1, len(train_recs) // 128))[:128]:
                im = cv2.imdecode(np.frombuffer(img_bytes[idx], np.uint8), cv2.IMREAD_COLOR)
                calib_imgs.append(cv2.resize(im, (128, 96), interpolation=cv2.INTER_AREA))
            calib_tensors = [
                torch.from_numpy(np.stack([c.transpose(2, 0, 1) for c in calib_imgs[i:i + 32]])).float() / 255.0
                for i in range(0, len(calib_imgs), 32)
            ]
            teacher = FocusFaceTeacher().to(DEVICE)
            teacher, _, _ = train_face_model(
                "FocusFace-Teacher-v6", teacher, train_recs, img_bytes, calib_tensors,
                epochs=38, lr=2.2e-3, seed=42, roi_prob=0.20, use_optical_aug=False,
                anneal_last=0, hard_neg_prob=0.05, teacher=None,
            )
            net_lc = FocusFace(variant="L", num_branches=2, use_rep=True, decoupled=True)
            ema_lc, _, _ = train_face_model(
                "FocusFace-L-CWD-s42-v6", net_lc, train_recs, img_bytes, calib_tensors,
                epochs=80, lr=3.5e-3, seed=42, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.04, teacher=teacher, cwd_w=0.18,
            )
            lsq_lc = run_qat_finetune(ema_lc, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=42)
            base_imgs = [r["im128"] for r in wf_val]
            fl_floors = {}
            for mode in ("clean", "bokeh", "lowlight_pg"):
                imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
                preds_001 = predict_batch_torch(lsq_lc, imgs, 128, 96, score_thr=0.01)
                fl_floors[mode] = eval_score_floor_sensitivity_from_preds(preds_001, gts_unfilt)
            v6["focusface_l_cwd_s42_score_floors"] = {
                "score_floors": fl_floors,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v6(v6)
            print("[DONE FocusFace-L-CWD Score Floors]", json.dumps(fl_floors, indent=2), flush=True)

        del img_bytes, train_recs
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART B: EXACT 50-EPOCH Matched-FastestDet (FULL 3-SEED) + FULL 3-SEED FocusAnimal-L Eye Split
    # ------------------------------------------------------------------
    need_anim = any(k not in v6 for k in (
        "matched_fastestdet_50ep_seed42", "matched_fastestdet_50ep_seed1024", "matched_fastestdet_50ep_seed2025",
        "focusanimal_l_eye_vis_split_s1024", "focusanimal_l_eye_vis_split_s2025",
    ))
    if need_anim:
        cub_tr, cub_te = load_cub200_official()
        ap_tr, ap_va = load_ap10k_official()
        coco_tr, coco_ev, neg_imgs = load_coco_val_disjoint()
        tr_recs, tr_bytes = cache_resized_jpegs(cub_tr + ap_tr + coco_tr, max_side=384)
        caches = build_eval_caches(cub_te, ap_va, coco_ev)

        calib_imgs = []
        for idx in range(0, len(tr_recs), max(1, len(tr_recs) // 128))[:128]:
            im = cv2.imdecode(np.frombuffer(tr_bytes[idx], np.uint8), cv2.IMREAD_COLOR)
            calib_imgs.append(cv2.resize(im, (160, 128), interpolation=cv2.INTER_AREA))
        calib_t = [
            torch.from_numpy(np.stack([c.transpose(2, 0, 1) for c in calib_imgs[i:i + 32]])).float() / 255.0
            for i in range(0, len(calib_imgs), 32)
        ]

        # 3) Matched-FastestDet at EXACT 50 EPOCHS across ALL 3 SEEDS {42, 1024, 2025}!
        for seed in (42, 1024, 2025):
            key = f"matched_fastestdet_50ep_seed{seed}"
            if key in v6:
                continue
            print(f"\n=== [3/4] Matched-FastestDet (EXACT 50 ep, seed={seed}, INT8 PTQ + Eye Split) ===", flush=True)
            t0 = time.time()
            mfd = MatchedFastestDetBaseline()
            ema_fd, m_fd, p_fd = train_animal_model(
                f"Matched-FastestDet-50ep-s{seed}", mfd, tr_recs, tr_bytes,
                epochs=50, lr=3.2e-3, use_optical_aug=True, anneal_last=10, seed=seed,
            )
            ptq_fd = simulate_int8_ptq_model(ema_fd, calib_t, DEVICE)
            cub_preds = predict_animal_batch(ptq_fd, caches["cub_full_imgs"], 160, 128, score_thr=0.12)
            ap_preds  = predict_animal_batch(ptq_fd, caches["ap_full_imgs"], 160, 128, score_thr=0.12)
            v6[key] = {
                "seed": seed, "epochs": 50,
                "macs_160x128_M": round(m_fd / 1e6, 2), "params_K": round(p_fd / 1e3, 1),
                "fp32": eval_animal_suite(ema_fd, caches, neg_imgs),
                "int8_ptq": eval_animal_suite(ptq_fd, caches, neg_imgs),
                "eye_vis_split_ptq": {
                    "cub200_test": eval_eye_visibility_split(cub_preds, caches["cub_full_gts"]),
                    "ap10k_val":   eval_eye_visibility_split(ap_preds, caches["ap_full_gts"]),
                },
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v6(v6)
            p = v6[key]["int8_ptq"]
            print(f"[DONE {key} in {v6[key]['elapsed_min']}m] Clean={p['det4_clean']['mAP50']} ({p['det4_clean']['mAP50_95']}) | Bokeh={p['det4_bokeh']['mAP50']} | Low={p['det4_lowlight_pg']['mAP50']} | CUB={p['cub200_human_full_clean']['nme_diag_pct']}% | AP10K={p['ap10k_human_full_clean']['nme_diag_pct']}% | FPPI={p['fppi_clean']['fppi']}", flush=True)

        # 4) FocusAnimal-L seeds 1024 & 2025 bilateral vs unilateral eye split (completing FULL 3-seed!)
        for seed in (1024, 2025):
            key = f"focusanimal_l_eye_vis_split_s{seed}"
            if key in v6:
                continue
            print(f"\n=== [4/4] FocusAnimal-L (50 ep + 8 ep LSQ16, seed={seed}) Eye Visibility Split ===", flush=True)
            t0 = time.time()
            nl = FocusAnimal(variant="L")
            ema_a, _, _ = train_animal_model(
                f"FocusAnimal-L-vis{seed}", nl, tr_recs, tr_bytes,
                epochs=50, lr=3.2e-3, use_optical_aug=True, anneal_last=10, seed=seed,
            )
            lsq_a = run_animal_lsq_qat(ema_a, tr_recs, tr_bytes, qat_epochs=8, seed=seed)
            cub_preds = predict_animal_batch(lsq_a, caches["cub_full_imgs"], 160, 128, score_thr=0.12)
            ap_preds  = predict_animal_batch(lsq_a, caches["ap_full_imgs"], 160, 128, score_thr=0.12)
            v6[key] = {
                "seed": seed,
                "cub200_test": eval_eye_visibility_split(cub_preds, caches["cub_full_gts"]),
                "ap10k_val":   eval_eye_visibility_split(ap_preds, caches["ap_full_gts"]),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v6(v6)
            print(f"[DONE {key} in {v6[key]['elapsed_min']}m]", flush=True)

    print(f"\n[V6 ACCEPT CLOSURE COMPLETE in {(time.time()-t_all)/60.0:.1f} min! Saved -> {V6_JSON}]", flush=True)


if __name__ == "__main__":
    main()
