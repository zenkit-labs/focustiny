#!/usr/bin/env python3
"""
FocusTiny V5 Final Statistical Rigor Supplement:
  1. Unfiltered WIDER Val (38,726 valid faces) for SCRFD-500M INT8 PTQ + multi-threshold
     WIDER blur=2 recall ({0.15, 0.20, 0.28, 0.35}) for YuNet-2023 & SCRFD-500M.
  2. Matched-YuNet seeds 1024 & 2025 (matching seed 42 verbatim: 75 ep, INT8 PTQ) ->
     FULL 3-seed mean +/- std + unfiltered WIDER + blur=2 multi-threshold recall!
  3. FocusFace-L-CWD seed 42 (with Clean Teacher) -> Unfiltered WIDER (completing FULL
     3-seed {42, 1024, 2025} unfiltered WIDER in Table III!) + blur=2 multi-threshold recall!
  4. Matched-FastestDet seeds 1024 & 2025 (matching seed 42 verbatim: 45 ep, INT8 PTQ) ->
     FULL 3-seed mean +/- std + explicit two-visible-eye vs single-visible-eye NME split!
  5. FocusAnimal-L (seed 42, LSQ+INT16 QAT) -> explicit two-visible-eye vs single-visible-eye
     NME & Eye Recall@0.10 split on CUB-200 Official Test (5,623) and AP-10K Val (977)!

Saves incrementally after EVERY completed step to:
  $FOCUSTINY_DATA_DIR/results_v2/results_v5_supplement.json
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / 'focustiny'), str(REPO_ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from focustiny_aug_v2 import apply_deterministic_stress_v2
from focustiny_models_v2 import (
    FocusFace, FocusFaceTeacher, FocusAnimal,
    MatchedYuNetBaseline, MatchedFastestDetBaseline,
    count_macs_and_params, simulate_int8_ptq_model,
)
from focustiny_eval_v2 import iou_xyxy, compute_face_metrics_v2
from stage2_face_v2 import (
    WORK, OUT, DEVICE,
    parse_wider_txt, prepare_wider_train_with_offline_kps, build_full_wider_val_3226,
    load_300w_human_gt, load_500_coco_neg_bg, build_realistic_roi_stress,
    train_face_model, run_qat_finetune, eval_full_suite_torch, predict_batch_torch,
    compute_real_blur_recall,
)
from stage3_animal_v2 import (
    load_cub200_official, load_ap10k_official, load_coco_val_disjoint,
    cache_resized_jpegs, build_eval_caches, train_animal_model,
    run_animal_lsq_qat, eval_animal_suite, predict_animal_batch,
)

V5_JSON = OUT / "results_v5_supplement.json"


def save_v5(data):
    V5_JSON.write_text(json.dumps(data, indent=2))


def build_wider_val_unfiltered_gts():
    entries = parse_wider_txt(WORK / "wider_face/wider_face_split/wider_face_val_bbx_gt.txt")
    root = WORK / "wider_face/WIDER_val/images"
    gts_unfilt = []
    for rel, raw_b in entries:
        im = cv2.imread(str(root / rel))
        if im is None:
            continue
        H, W = im.shape[:2]
        sx, sy = 128.0 / float(W), 96.0 / float(H)
        g_list = []
        for (x, y, w, h, blur, occ, pose) in raw_b:
            gb = [x * sx, y * sy, (x + w) * sx, (y + h) * sy]
            if (gb[2] - gb[0]) <= 0.0 or (gb[3] - gb[1]) <= 0.0:
                continue
            g_list.append((gb, [[0.0, 0.0]] * 5, [0.0] * 5, False))
        gts_unfilt.append(g_list)
    return gts_unfilt


def eval_unfiltered_and_blur2_torch(model, wf_val, gts_unfilt):
    base_imgs = [r["im128"] for r in wf_val]
    gts_ge10  = [r["gts_all"] for r in wf_val]
    gts_blur2 = [r["gts_blur2"] for r in wf_val]
    unfilt = {}
    blur2_curve = {}
    for mode in ("clean", "bokeh", "lowlight_pg"):
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds = predict_batch_torch(model, imgs, 128, 96, score_thr=0.10)
        unfilt[f"{mode}_unfiltered"] = compute_face_metrics_v2(preds, gts_unfilt, compute_coco_ap=True)
        unfilt[f"{mode}_ge10px"]     = compute_face_metrics_v2(preds, gts_ge10, compute_coco_ap=True)
        if mode == "clean":
            for thr in (0.15, 0.20, 0.28, 0.35):
                blur2_curve[f"thr_{thr:.2f}"] = compute_real_blur_recall(preds, gts_blur2, score_thr=thr)
    return unfilt, blur2_curve


def eval_baselines_unfiltered_and_blur2(wf_val, gts_unfilt, train_recs, img_bytes):
    """Evaluate YuNet-2023 (FP32) and SCRFD-500M (FP32 & Static INT8 PTQ) on unfiltered WIDER + blur=2 curve."""
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
    from insightface.model_zoo.scrfd import SCRFD

    base_imgs = [r["im128"] for r in wf_val]
    gts_ge10  = [r["gts_all"] for r in wf_val]
    gts_blur2 = [r["gts_blur2"] for r in wf_val]
    res = {}

    # 1) YuNet-2023 multi-threshold blur=2 curve
    yunet_onnx = str(WORK / "baselines/yunet_2023mar.onnx")
    det = cv2.FaceDetectorYN.create(yunet_onnx, "", (128, 96), 0.12, 0.40, 100)
    yn_preds_clean = []
    for im in base_imgs:
        _, faces = det.detect(im)
        ps = []
        if faces is not None:
            for f in faces:
                ps.append({"score": float(f[14]), "cls": 0, "box": [float(f[0]), float(f[1]), float(f[0]+f[2]), float(f[1]+f[3])]})
        yn_preds_clean.append(ps)
    res["yunet_2023_blur2_curve"] = {
        f"thr_{t:.2f}": compute_real_blur_recall(yn_preds_clean, gts_blur2, score_thr=t)
        for t in (0.15, 0.20, 0.28, 0.35)
    }

    # 2) SCRFD-500M Static INT8 PTQ (exact same QInt8/QInt8 QDQ format as stage2_face_v2.py, calibrated on WIDER_train)
    det_onnx = os.environ.get("SCRFD_500M_ONNX", str(Path.home() / ".insightface/models/buffalo_s/det_500m.onnx"))
    int8_onnx = WORK / "baselines/scrfd500m_int8_v5.onnx"

    sess_tmp = ort.InferenceSession(det_onnx, providers=["CPUExecutionProvider"])
    in_name = sess_tmp.get_inputs()[0].name
    del sess_tmp
    cal_data = []
    for idx in range(0, len(train_recs), max(1, len(train_recs) // 128))[:128]:
        im = cv2.imdecode(np.frombuffer(img_bytes[idx], np.uint8), cv2.IMREAD_COLOR)
        im128 = cv2.resize(im, (128, 96), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(im128, 1.0 / 128.0, (128, 96), (127.5, 127.5, 127.5), swapRB=True)
        cal_data.append({in_name: blob})

    class _CalReader(CalibrationDataReader):
        def __init__(self, items):
            self.it = iter(items)
        def get_next(self):
            return next(self.it, None)

    if not int8_onnx.exists():
        quantize_static(
            det_onnx, str(int8_onnx), _CalReader(cal_data),
            quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        )

    def _run_scrfd(model_path, imgs):
        sc = SCRFD(model_file=str(model_path))
        sc.prepare(ctx_id=0, input_size=(128, 96), det_thresh=0.12)
        ps_all = []
        for im in imgs:
            bboxes, _ = sc.detect(im, input_size=(128, 96), max_num=100)
            ps = []
            if bboxes is not None:
                for b in bboxes:
                    ps.append({"score": float(b[4]), "cls": 0, "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])]})
            ps_all.append(ps)
        return ps_all

    # Also record SCRFD-500M FP32 blur=2 curve on clean
    sc_fp32_clean = _run_scrfd(det_onnx, base_imgs)
    res["scrfd_500m_fp32_blur2_curve"] = {
        f"thr_{t:.2f}": compute_real_blur_recall(sc_fp32_clean, gts_blur2, score_thr=t)
        for t in (0.15, 0.20, 0.28, 0.35)
    }

    sc_unfilt = {}
    sc_blur2 = {}
    for mode in ("clean", "bokeh", "lowlight_pg"):
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds = _run_scrfd(int8_onnx, imgs)
        sc_unfilt[f"{mode}_unfiltered"] = compute_face_metrics_v2(preds, gts_unfilt, compute_coco_ap=True)
        sc_unfilt[f"{mode}_ge10px"]     = compute_face_metrics_v2(preds, gts_ge10, compute_coco_ap=True)
        if mode == "clean":
            sc_blur2 = {
                f"thr_{t:.2f}": compute_real_blur_recall(preds, gts_blur2, score_thr=t)
                for t in (0.15, 0.20, 0.28, 0.35)
            }
    res["scrfd_500m_int8_unfiltered"] = sc_unfilt
    res["scrfd_500m_int8_blur2_curve"] = sc_blur2
    print("[V5 Baselines Unfilt + Blur2]", json.dumps({
        "scrfd_int8_unfilt": {k: v["ap50"] for k, v in sc_unfilt.items()},
        "yunet_blur2": {k: v["hits"] for k, v in res["yunet_2023_blur2_curve"].items()},
        "scrfd_fp32_blur2": {k: v["hits"] for k, v in res["scrfd_500m_fp32_blur2_curve"].items()},
        "scrfd_int8_blur2": {k: v["hits"] for k, v in sc_blur2.items()},
    }, indent=2), flush=True)
    return res


def eval_eye_visibility_split(all_preds, gt_list, iou_thr=0.35, score_thr=0.25):
    """
    Separate eye localization metrics by ground-truth visibility:
      - bilateral (both eyes visible: exact left/right eye correspondence, no swap leniency!)
      - unilateral (single visible profile eye: reports BOTH closest-predicted-eye AND strict-slot)
    """
    bi_nme, bi_iod = [], []
    uni_min_nme, uni_strict_nme = [], []
    bi_tot, bi_det, bi_er10 = 0, 0, 0
    uni_tot, uni_det, uni_er10_min, uni_er10_strict = 0, 0, 0, 0

    for preds, gt in zip(all_preds, gt_list):
        gbox, geyes, gvis = gt["box"], gt["eyes"], gt["vis"]
        both = (gvis[0] > 0.5 and gvis[1] > 0.5)
        single = (gvis[0] > 0.5) ^ (gvis[1] > 0.5)
        if not (both or single):
            continue
        if both:
            bi_tot += 1
        else:
            uni_tot += 1

        best_p = None
        for p in sorted(preds, key=lambda d: d["score"], reverse=True):
            if p["score"] < score_thr:
                continue
            if iou_xyxy(p["box"], gbox) >= iou_thr:
                best_p = p
                break
        if best_p is None or best_p.get("eyes") is None:
            continue

        peyes = best_p["eyes"]
        diag = max(1.0, math.hypot(gbox[2] - gbox[0], gbox[3] - gbox[1]))
        if both:
            bi_det += 1
            e1 = math.hypot(peyes[0][0] - geyes[0][0], peyes[0][1] - geyes[0][1])
            e2 = math.hypot(peyes[1][0] - geyes[1][0], peyes[1][1] - geyes[1][1])
            nd = 0.5 * (e1 + e2) / diag
            bi_nme.append(nd)
            iod = math.hypot(geyes[1][0] - geyes[0][0], geyes[1][1] - geyes[0][1])
            if iod >= max(2.0, 0.08 * diag):
                bi_iod.append(0.5 * (e1 + e2) / iod)
            if nd <= 0.10:
                bi_er10 += 1
        else:
            uni_det += 1
            slot = 0 if gvis[0] > 0.5 else 1
            gt_pt = geyes[slot]
            d0 = math.hypot(peyes[0][0] - gt_pt[0], peyes[0][1] - gt_pt[1])
            d1 = math.hypot(peyes[1][0] - gt_pt[0], peyes[1][1] - gt_pt[1])
            nd_min = min(d0, d1) / diag
            nd_strict = (d0 if slot == 0 else d1) / diag
            uni_min_nme.append(nd_min)
            uni_strict_nme.append(nd_strict)
            if nd_min <= 0.10:
                uni_er10_min += 1
            if nd_strict <= 0.10:
                uni_er10_strict += 1

    return {
        "bilateral_two_eyes": {
            "n_total": bi_tot, "n_matched": bi_det,
            "det_recall_pct": round(100.0 * bi_det / max(1, bi_tot), 2),
            "nme_diag_pct": round(100.0 * float(np.mean(bi_nme)), 2) if bi_nme else 99.0,
            "nme_iod_pct": round(100.0 * float(np.mean(bi_iod)), 2) if bi_iod else 99.0,
            "eye_recall_10_pct": round(100.0 * bi_er10 / max(1, bi_tot), 2),
        },
        "unilateral_single_eye": {
            "n_total": uni_tot, "n_matched": uni_det,
            "det_recall_pct": round(100.0 * uni_det / max(1, uni_tot), 2),
            "nme_diag_closest_pct": round(100.0 * float(np.mean(uni_min_nme)), 2) if uni_min_nme else 99.0,
            "nme_diag_strict_slot_pct": round(100.0 * float(np.mean(uni_strict_nme)), 2) if uni_strict_nme else 99.0,
            "eye_recall_10_closest_pct": round(100.0 * uni_er10_min / max(1, uni_tot), 2),
            "eye_recall_10_strict_slot_pct": round(100.0 * uni_er10_strict / max(1, uni_tot), 2),
        },
    }


def export_fig5_qualitative_pack(lsq_model, s300w, wf_val):
    """
    Export high-res (384x288 lossless PNG) qualitative cases + exact GT/pred coordinates for Fig. 5:
      - Case 1 (Success under synthetic Defocus r=5 & Low-Light -2 EV): FocusFace-L-CWD locks eyes, YuNet misses
      - Case 2 (Challenging Pose / Partial Occlusion under Clean & Bokeh r=3): both compared against Human GT
      - Case 3 (Honest Failure Case): real 300W occluded/profile face & WIDER blur=2 face where FocusFace-L-CWD fails
    """
    import tarfile
    out_dir = OUT / "fig5_cases_v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    yunet_onnx = str(WORK / "baselines/yunet_2023mar.onnx")
    det_yn = cv2.FaceDetectorYN.create(yunet_onnx, "", (128, 96), 0.12, 0.40, 100)

    def _run_yn_one(im128):
        _, faces = det_yn.detect(im128)
        ps = []
        if faces is not None:
            for f in faces:
                x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                ps.append({
                    "score": float(f[14]), "box": [x, y, x + bw, y + bh],
                    "eyes": [[float(f[4]), float(f[5])], [float(f[6]), float(f[7])]],
                })
        return sorted(ps, key=lambda d: d["score"], reverse=True)

    def _best_match(preds, gbox, min_score=0.22):
        for p in preds:
            if p["score"] >= min_score and iou_xyxy(p["box"], gbox) >= 0.35:
                return p
        return None

    def _eye_nme(p, gt):
        if p is None or p.get("eyes") is None:
            return 99.0
        gbox, geyes = gt["box"], gt["eyes"]
        diag = max(1.0, math.hypot(gbox[2] - gbox[0], gbox[3] - gbox[1]))
        pe = p["eyes"]
        e1 = math.hypot(pe[0][0] - geyes[0][0], pe[0][1] - geyes[0][1])
        e2 = math.hypot(pe[1][0] - geyes[1][0], pe[1][1] - geyes[1][1])
        return 100.0 * 0.5 * (e1 + e2) / diag

    def _render_hi_res(path_str, mode, seed_i):
        im = cv2.imread(path_str)
        # Apply degradation at high-res (384x288) scaled proportionally for crisp 300+ DPI display,
        # while inference strictly runs on the exact 128x96 degraded tensor!
        im384 = cv2.resize(im, (384, 288), interpolation=cv2.INTER_AREA)
        if mode == "clean":
            return im384
        elif mode == "bokeh_r5":
            # Disk radius 5 at 128x96 == radius 15 at 384x288
            r = 15
            yy, xx = np.ogrid[-r:r+1, -r:r+1]
            k = ((xx*xx + yy*yy) <= r*r).astype(np.float32)
            k /= k.sum()
            return cv2.filter2D(im384, -1, k)
        elif mode == "bokeh_r3":
            r = 9
            yy, xx = np.ogrid[-r:r+1, -r:r+1]
            k = ((xx*xx + yy*yy) <= r*r).astype(np.float32)
            k /= k.sum()
            return cv2.filter2D(im384, -1, k)
        elif mode == "lowlight_pg":
            return apply_deterministic_stress_v2(im384, "lowlight_pg", seed=seed_i)
        return im384

    # Batch predict 300W across clean, bokeh_r5, bokeh_r3, lowlight_pg
    imgs_cln = [s["im128"] for s in s300w]
    imgs_b5  = [apply_deterministic_stress_v2(im, "bokeh_r5", seed=i) for i, im in enumerate(imgs_cln)]
    imgs_b3  = [apply_deterministic_stress_v2(im, "bokeh", seed=i) for i, im in enumerate(imgs_cln)]
    imgs_low = [apply_deterministic_stress_v2(im, "lowlight_pg", seed=i) for i, im in enumerate(imgs_cln)]

    ff_cln = predict_batch_torch(lsq_model, imgs_cln, 128, 96, score_thr=0.15)
    ff_b5  = predict_batch_torch(lsq_model, imgs_b5,  128, 96, score_thr=0.15)
    ff_b3  = predict_batch_torch(lsq_model, imgs_b3,  128, 96, score_thr=0.15)
    ff_low = predict_batch_torch(lsq_model, imgs_low, 128, 96, score_thr=0.15)

    # 1) Pick Case 1 (Success under Bokeh r=5 AND Low-Light -2 EV):
    # FocusFace gets NME < 6% on both bokeh_r5 and lowlight_pg; YuNet misses on both!
    c1_idx = None
    best_c1_score = 1e9
    for i, s in enumerate(s300w):
        bw = s["box"][2] - s["box"][0]
        bh = s["box"][3] - s["box"][1]
        if bw < 26 or bw > 68 or bh < 30 or bh > 72:
            continue
        m_ff_b5  = _best_match(ff_b5[i],  s["box"], 0.35)
        m_ff_low = _best_match(ff_low[i], s["box"], 0.35)
        if m_ff_b5 is None or m_ff_low is None:
            continue
        nme_b5  = _eye_nme(m_ff_b5, s)
        nme_low = _eye_nme(m_ff_low, s)
        if nme_b5 > 6.5 or nme_low > 6.5:
            continue
        yn_b5  = _best_match(_run_yn_one(imgs_b5[i]),  s["box"], 0.25)
        yn_low = _best_match(_run_yn_one(imgs_low[i]), s["box"], 0.25)
        if yn_b5 is None and yn_low is None:
            sc = nme_b5 + nme_low
            if sc < best_c1_score:
                best_c1_score = sc
                c1_idx = i
    if c1_idx is None:
        c1_idx = 0

    # 2) Pick Case 2 (Challenging Pose / Partial Occlusion — strong yaw, small IOD/bw ratio < 0.28):
    # FocusFace detects under bokeh_r3 with reasonable accuracy while YuNet misses or has high NME
    c2_idx = None
    best_c2_score = 1e9
    for i, s in enumerate(s300w):
        if i == c1_idx:
            continue
        bw = s["box"][2] - s["box"][0]
        iod = math.hypot(s["eyes"][1][0] - s["eyes"][0][0], s["eyes"][1][1] - s["eyes"][0][1])
        if bw < 24 or bw > 68 or (iod / max(1.0, bw)) > 0.30:
            continue
        m_ff_b3 = _best_match(ff_b3[i], s["box"], 0.30)
        if m_ff_b3 is None:
            continue
        nme_ff = _eye_nme(m_ff_b3, s)
        m_yn_b3 = _best_match(_run_yn_one(imgs_b3[i]), s["box"], 0.25)
        nme_yn = _eye_nme(m_yn_b3, s) if m_yn_b3 else 99.0
        if 4.0 <= nme_ff <= 11.0 and (m_yn_b3 is None or nme_yn > nme_ff + 4.0):
            if nme_ff < best_c2_score:
                best_c2_score = nme_ff
                c2_idx = i
    if c2_idx is None:
        c2_idx = 1 if c1_idx != 1 else 2

    # 3) Pick Case 3 (Honest Failure Case on 300W Clean/Bokeh):
    # Real 300W face where FocusFace-L-CWD genuinely fails (missed or NME > 16%) while YuNet detects!
    c3_idx = None
    best_c3_nme = 0.0
    for i, s in enumerate(s300w):
        if i in (c1_idx, c2_idx):
            continue
        bw = s["box"][2] - s["box"][0]
        if bw < 20 or bw > 70:
            continue
        m_ff = _best_match(ff_cln[i], s["box"], 0.28)
        m_yn = _best_match(_run_yn_one(imgs_cln[i]), s["box"], 0.35)
        if m_yn is not None and _eye_nme(m_yn, s) < 10.0:
            if m_ff is None:
                c3_idx = i
                break
            nme_ff = _eye_nme(m_ff, s)
            if nme_ff > best_c3_nme and nme_ff >= 14.0:
                best_c3_nme = nme_ff
                c3_idx = i
    if c3_idx is None:
        # Fallback: pick any 300W clean miss of FocusFace
        for i, s in enumerate(s300w):
            if i not in (c1_idx, c2_idx) and _best_match(ff_cln[i], s["box"], 0.28) is None:
                c3_idx = i
                break
        if c3_idx is None:
            c3_idx = 3

    def _pack_frame(tag, s, idx, mode, im128_in, ff_preds):
        im_hi = _render_hi_res(s["path"], mode, idx)
        fname = f"{tag}.png"
        cv2.imwrite(str(out_dir / fname), im_hi)
        yn_preds = _run_yn_one(im128_in)
        m_ff = _best_match(ff_preds, s["box"], 0.25)
        m_yn = _best_match(yn_preds, s["box"], 0.25)
        return {
            "file": fname,
            "mode": mode,
            "gt_box": [round(v, 2) for v in s["box"]],
            "gt_eyes": [[round(v, 2) for v in pt] for pt in s["eyes"]],
            "ff_pred": None if m_ff is None else {
                "score": round(m_ff["score"], 3),
                "box": [round(v, 2) for v in m_ff["box"]],
                "eyes": [[round(v, 2) for v in pt] for pt in m_ff["eyes"]],
                "nme_diag_pct": round(_eye_nme(m_ff, s), 2),
            },
            "yn_pred": None if m_yn is None else {
                "score": round(m_yn["score"], 3),
                "box": [round(v, 2) for v in m_yn["box"]],
                "eyes": [[round(v, 2) for v in pt] for pt in m_yn["eyes"]],
                "nme_diag_pct": round(_eye_nme(m_yn, s), 2),
            },
        }

    pack = {
        "case1_success_clean":    _pack_frame("c1_clean",  s300w[c1_idx], c1_idx, "clean",       imgs_cln[c1_idx], ff_cln[c1_idx]),
        "case1_success_bokeh5":   _pack_frame("c1_bokeh5", s300w[c1_idx], c1_idx, "bokeh_r5",    imgs_b5[c1_idx],  ff_b5[c1_idx]),
        "case1_success_lowlight": _pack_frame("c1_low",    s300w[c1_idx], c1_idx, "lowlight_pg", imgs_low[c1_idx], ff_low[c1_idx]),
        "case2_pose_bokeh3":      _pack_frame("c2_pose_b3",s300w[c2_idx], c2_idx, "bokeh_r3",    imgs_b3[c2_idx],  ff_b3[c2_idx]),
        "case3_failure_clean":    _pack_frame("c3_fail",   s300w[c3_idx], c3_idx, "clean",       imgs_cln[c3_idx], ff_cln[c3_idx]),
    }
    (out_dir / "fig5_cases_v5.json").write_text(json.dumps(pack, indent=2))
    tar_p = OUT / "fig5_cases_v5.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        for p in sorted(out_dir.iterdir()):
            tf.add(p, arcname=p.name)
    print(f"[FIG5 PACK] Saved 5 high-res 384x288 cases -> {tar_p}", json.dumps({
        k: {"ff": v["ff_pred"]["nme_diag_pct"] if v["ff_pred"] else "MISS",
            "yn": v["yn_pred"]["nme_diag_pct"] if v["yn_pred"] else "MISS"}
        for k, v in pack.items()
    }), flush=True)
    return pack


def main():
    t_all = time.time()
    v5 = json.loads(V5_JSON.read_text()) if V5_JSON.exists() else {}

    # ------------------------------------------------------------------
    # PART A: Face Baselines Unfiltered + Matched-YuNet 3-seed + FocusFace-S/M/L-CWD Uniform 3-seed + Fig. 5 Pack
    # ------------------------------------------------------------------
    need_face = any(k not in v5 for k in (
        "baselines_unfiltered_and_blur2",
        "matched_yunet_seed1024", "matched_yunet_seed2025",
        "focusface_l_cwd_seed42_v5",
        "focusface_s_cwd_seed1024", "focusface_s_cwd_seed2025",
        "focusface_m_cwd_lsq_seed1024", "focusface_m_cwd_lsq_seed2025",
    ))
    if need_face:
        wf_val = build_full_wider_val_3226()
        gts_unfilt = build_wider_val_unfiltered_gts()
        s300w = load_300w_human_gt()
        coco_negs = load_500_coco_neg_bg()
        roi_nom, roi_drift, roi_empty = build_realistic_roi_stress(s300w, coco_negs)
        train_recs = prepare_wider_train_with_offline_kps()
        img_bytes = [Path(r["path"]).read_bytes() for r in train_recs]

        calib_imgs = []
        for idx in range(0, len(train_recs), max(1, len(train_recs) // 128))[:128]:
            im = cv2.imdecode(np.frombuffer(img_bytes[idx], np.uint8), cv2.IMREAD_COLOR)
            calib_imgs.append(cv2.resize(im, (128, 96), interpolation=cv2.INTER_AREA))
        calib_tensors = [
            torch.from_numpy(np.stack([c.transpose(2, 0, 1) for c in calib_imgs[i:i + 32]])).float() / 255.0
            for i in range(0, len(calib_imgs), 32)
        ]

        # 1) SCRFD-500M INT8 unfiltered + YuNet/SCRFD blur=2 curves
        if "baselines_unfiltered_and_blur2" not in v5:
            print("\n=== [1/7] SCRFD-500M INT8 Unfiltered WIDER + Blur2 Curves ===", flush=True)
            v5["baselines_unfiltered_and_blur2"] = eval_baselines_unfiltered_and_blur2(wf_val, gts_unfilt, train_recs, img_bytes)
            save_v5(v5)

        # 2) Matched-YuNet seeds 1024 & 2025 (matching stage2_face_v2.py seed 42 verbatim!)
        for seed in (1024, 2025):
            key = f"matched_yunet_seed{seed}"
            if key in v5:
                continue
            print(f"\n=== [2/7] Training Matched-YuNet (seed={seed}, 75 ep, INT8 PTQ) ===", flush=True)
            t0 = time.time()
            myn = MatchedYuNetBaseline()
            myn_ema, m_macs, m_params = train_face_model(
                f"Matched-YuNet-s{seed}", myn, train_recs, img_bytes, calib_tensors,
                epochs=75, lr=3.5e-3, seed=seed, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.08, teacher=None,
            )
            myn_i8 = simulate_int8_ptq_model(myn_ema, calib_tensors, DEVICE)
            uf, b2c = eval_unfiltered_and_blur2_torch(myn_i8, wf_val, gts_unfilt)
            v5[key] = {
                "seed": seed,
                "macs_128x96_M": round(m_macs / 1e6, 2),
                "params_K": round(m_params / 1e3, 1),
                "fp32": eval_full_suite_torch(myn_ema, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty),
                "int8_ptq": eval_full_suite_torch(myn_i8, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty, run_defocus_sweep=True),
                "unfiltered_wider_ptq": uf,
                "blur2_curve_ptq": b2c,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v5(v5)
            p = v5[key]["int8_ptq"]
            print(f"[DONE {key} in {v5[key]['elapsed_min']}m] Clean={p['wider_clean']['ap50']} ({p['wider_clean']['ap50_95']}) | Bokeh={p['wider_bokeh']['ap50']} | Low={p['wider_lowlight_pg']['ap50']} | 300W={p['300w_human_clean']['nme_diag_pct']}% (det={p['300w_human_clean']['det_recall_pct']}%, er10={p['300w_human_clean']['eye_recall_10_pct']}%) | unfilt_low={uf['lowlight_pg_unfiltered']['ap50']}", flush=True)

        # Shared Clean Teacher (loaded or trained once, reused for L-CWD s42, S-CWD s1024/2025, M-CWD s1024/2025!)
        need_teacher = any(k not in v5 for k in (
            "focusface_l_cwd_seed42_v5",
            "focusface_s_cwd_seed1024", "focusface_s_cwd_seed2025",
            "focusface_m_cwd_lsq_seed1024", "focusface_m_cwd_lsq_seed2025",
        ))
        teacher = None
        if need_teacher:
            teacher_pt = WORK / "focusface_teacher_v5.pt"
            teacher = FocusFaceTeacher().to(DEVICE)
            if teacher_pt.exists():
                teacher.load_state_dict(torch.load(teacher_pt, map_location=DEVICE))
                teacher.eval()
            else:
                print("\n=== [3a/7] Training Shared Clean Teacher (38 ep, seed=42) ===", flush=True)
                teacher, _, _ = train_face_model(
                    "FocusFace-Teacher", teacher, train_recs, img_bytes, calib_tensors,
                    epochs=38, lr=2.2e-3, seed=42, roi_prob=0.20, use_optical_aug=False,
                    anneal_last=0, hard_neg_prob=0.05, teacher=None,
                )
                torch.save(teacher.state_dict(), teacher_pt)

        # 3) FocusFace-L-CWD seed 42 -> Unfiltered WIDER + blur=2 multi-threshold curve + High-Res Fig. 5 Pack
        if "focusface_l_cwd_seed42_v5" not in v5:
            print("\n=== [3b/7] FocusFace-L-CWD (seed=42) for 3-Seed Unfiltered WIDER + Blur2 + Fig. 5 Pack ===", flush=True)
            t0 = time.time()
            net_lc = FocusFace(variant="L", num_branches=2, use_rep=True, decoupled=True)
            ema_lc, _, _ = train_face_model(
                "FocusFace-L-CWD-s42-v5", net_lc, train_recs, img_bytes, calib_tensors,
                epochs=80, lr=3.5e-3, seed=42, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.04, teacher=teacher, cwd_w=0.18,
            )
            ptq_lc = simulate_int8_ptq_model(ema_lc, calib_tensors, DEVICE, reg_head_bits=8)
            lsq_lc = run_qat_finetune(ema_lc, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=42)
            uf_ptq, b2_ptq = eval_unfiltered_and_blur2_torch(ptq_lc, wf_val, gts_unfilt)
            uf_lsq, b2_lsq = eval_unfiltered_and_blur2_torch(lsq_lc, wf_val, gts_unfilt)
            fig5_meta = export_fig5_qualitative_pack(lsq_lc, s300w, wf_val)
            v5["focusface_l_cwd_seed42_v5"] = {
                "seed": 42,
                "unfiltered_wider_ptq": uf_ptq,
                "unfiltered_wider_lsq": uf_lsq,
                "blur2_curve_ptq": b2_ptq,
                "blur2_curve_lsq": b2_lsq,
                "fig5_pack": fig5_meta,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v5(v5)
            print(f"[DONE FocusFace-L-CWD s42 Unfilt in {v5['focusface_l_cwd_seed42_v5']['elapsed_min']}m] Clean_unfilt={uf_lsq['clean_unfiltered']['ap50']} | Bokeh_unfilt={uf_lsq['bokeh_unfiltered']['ap50']} | Low_unfilt={uf_lsq['lowlight_pg_unfiltered']['ap50']} | blur2={ {k:v['hits'] for k,v in b2_lsq.items()} }", flush=True)

        # 4) FocusFace-S-CWD seeds 1024 & 2025 -> FULL 3-seed {42, 1024, 2025} LSQ16 for uniform Fig. 3(a) Pareto!
        for seed in (1024, 2025):
            key = f"focusface_s_cwd_seed{seed}"
            if key in v5:
                continue
            print(f"\n=== [4/7] FocusFace-S-CWD (seed={seed}, 75 ep + 10 ep LSQ16) ===", flush=True)
            t0 = time.time()
            net_s = FocusFace(variant="S", num_branches=2, use_rep=True, decoupled=True)
            ema_s, ms, ps = train_face_model(
                f"FocusFace-S-s{seed}", net_s, train_recs, img_bytes, calib_tensors,
                epochs=75, lr=3.5e-3, seed=seed, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.08, teacher=teacher, cwd_w=0.18,
            )
            ptq_s = simulate_int8_ptq_model(ema_s, calib_tensors, DEVICE, reg_head_bits=8)
            lsq_s = run_qat_finetune(ema_s, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=seed)
            v5[key] = {
                "seed": seed, "macs_128x96_M": round(ms / 1e6, 2), "params_K": round(ps / 1e3, 1),
                "int8_ptq": eval_full_suite_torch(ptq_s, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty),
                "lsq_int16head_qat": eval_full_suite_torch(lsq_s, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty, run_defocus_sweep=True),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v5(v5)
            p = v5[key]["lsq_int16head_qat"]
            print(f"[DONE {key} in {v5[key]['elapsed_min']}m] Clean={p['wider_clean']['ap50']} | Bokeh={p['wider_bokeh']['ap50']} | Low={p['wider_lowlight_pg']['ap50']} | 300W={p['300w_human_clean']['nme_diag_pct']}%", flush=True)

        # 5) FocusFace-M-CWD seeds 1024 & 2025 -> FULL 3-seed {42, 1024, 2025} LSQ16 + Defocus Sweep!
        for seed in (1024, 2025):
            key = f"focusface_m_cwd_lsq_seed{seed}"
            if key in v5:
                continue
            print(f"\n=== [5/7] FocusFace-M-CWD (seed={seed}, 75 ep + 10 ep LSQ16 + Defocus Sweep) ===", flush=True)
            t0 = time.time()
            net_m = FocusFace(variant="M", num_branches=2, use_rep=True, decoupled=True)
            ema_m, mm, pm = train_face_model(
                f"FocusFace-M-s{seed}", net_m, train_recs, img_bytes, calib_tensors,
                epochs=75, lr=3.5e-3, seed=seed, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.08, teacher=teacher, cwd_w=0.18,
            )
            lsq_m = run_qat_finetune(ema_m, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=seed)
            v5[key] = {
                "seed": seed, "macs_128x96_M": round(mm / 1e6, 2), "params_K": round(pm / 1e3, 1),
                "lsq_int16head_qat": eval_full_suite_torch(lsq_m, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty, run_defocus_sweep=True),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v5(v5)
            p = v5[key]["lsq_int16head_qat"]
            print(f"[DONE {key} in {v5[key]['elapsed_min']}m] Clean={p['wider_clean']['ap50']} | Bokeh={p['wider_bokeh']['ap50']} | Low={p['wider_lowlight_pg']['ap50']} | 300W={p['300w_human_clean']['nme_diag_pct']}% | r7={p['defocus_sweep_ap50']['r7']}", flush=True)

        del img_bytes, train_recs
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART B: Matched-FastestDet 3-Seed + Two-Eye vs Single-Eye Split on Wildlife
    # ------------------------------------------------------------------
    need_anim = any(k not in v5 for k in (
        "matched_fastestdet_seed1024", "matched_fastestdet_seed2025", "focusanimal_l_eye_vis_split_s42"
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

        # 6) Matched-FastestDet seeds 1024 & 2025 (matching stage3_animal_v2.py seed 42 verbatim!)
        for seed in (1024, 2025):
            key = f"matched_fastestdet_seed{seed}"
            if key in v5:
                continue
            print(f"\n=== [6/7] Training Matched-FastestDet (seed={seed}, 45 ep, INT8 PTQ) ===", flush=True)
            t0 = time.time()
            mfd = MatchedFastestDetBaseline()
            ema_fd, m_fd, p_fd = train_animal_model(
                f"Matched-FastestDet-s{seed}", mfd, tr_recs, tr_bytes,
                epochs=45, use_optical_aug=True, anneal_last=10, seed=seed,
            )
            ptq_fd = simulate_int8_ptq_model(ema_fd, calib_t, DEVICE)
            cub_preds = predict_animal_batch(ptq_fd, caches["cub_full_imgs"], 160, 128, score_thr=0.12)
            ap_preds  = predict_animal_batch(ptq_fd, caches["ap_full_imgs"], 160, 128, score_thr=0.12)
            v5[key] = {
                "seed": seed,
                "macs_160x128_M": round(m_fd / 1e6, 2),
                "params_K": round(p_fd / 1e3, 1),
                "fp32": eval_animal_suite(ema_fd, caches, neg_imgs),
                "int8_ptq": eval_animal_suite(ptq_fd, caches, neg_imgs),
                "eye_vis_split_ptq": {
                    "cub200_test": eval_eye_visibility_split(cub_preds, caches["cub_full_gts"]),
                    "ap10k_val":   eval_eye_visibility_split(ap_preds, caches["ap_full_gts"]),
                },
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v5(v5)
            p = v5[key]["int8_ptq"]
            print(f"[DONE {key} in {v5[key]['elapsed_min']}m] Clean={p['det4_clean']['mAP50']} ({p['det4_clean']['mAP50_95']}) | Bokeh={p['det4_bokeh']['mAP50']} | Low={p['det4_lowlight_pg']['mAP50']} | CUB={p['cub200_human_full_clean']['nme_diag_pct']}% | AP10K={p['ap10k_human_full_clean']['nme_diag_pct']}% | FPPI={p['fppi_clean']['fppi']}", flush=True)

        # 7) FocusAnimal-L (seed 42, LSQ+INT16 QAT) bilateral vs unilateral eye visibility split
        if "focusanimal_l_eye_vis_split_s42" not in v5:
            print("\n=== [7/7] FocusAnimal-L (seed=42) Bilateral vs Unilateral Eye Split ===", flush=True)
            t0 = time.time()
            nl = FocusAnimal(variant="L")
            ema_a, _, _ = train_animal_model(
                "FocusAnimal-L-vis42", nl, tr_recs, tr_bytes,
                epochs=50, lr=3.2e-3, use_optical_aug=True, anneal_last=10, seed=42,
            )
            lsq_a = run_animal_lsq_qat(ema_a, tr_recs, tr_bytes, qat_epochs=8, seed=42)
            cub_preds = predict_animal_batch(lsq_a, caches["cub_full_imgs"], 160, 128, score_thr=0.12)
            ap_preds  = predict_animal_batch(lsq_a, caches["ap_full_imgs"], 160, 128, score_thr=0.12)
            v5["focusanimal_l_eye_vis_split_s42"] = {
                "cub200_test": eval_eye_visibility_split(cub_preds, caches["cub_full_gts"]),
                "ap10k_val":   eval_eye_visibility_split(ap_preds, caches["ap_full_gts"]),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v5(v5)
            print("[DONE FocusAnimal-L Eye Visibility Split]", json.dumps(v5["focusanimal_l_eye_vis_split_s42"], indent=2), flush=True)

    print(f"\n[V5 FINAL SWEEP COMPLETE in {(time.time()-t_all)/60.0:.1f} min! Saved -> {V5_JSON}]", flush=True)


if __name__ == "__main__":
    main()
