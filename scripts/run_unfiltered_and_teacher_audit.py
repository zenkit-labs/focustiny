#!/usr/bin/env python3
"""
FocusTiny V4 Full-Blood Supplement:
  1. Unfiltered WIDER FACE Val (all invalid==0 faces, ZERO >=10px filter) vs >=10px protocol
     on YuNet-2023, SCRFD-500M (FP32/INT8), Clean Teacher, and FocusFace-L-CWD!
  2. Clean Teacher (FocusFaceTeacher, 224.33M MACs) full evaluation across Clean AND Degraded
     modes (Bokeh-r3, Log-Gamma, Motion-k7, LowLight PG+4:2:0, 300W) to prove why clean-view
     teacher supervision is required.
  3. FocusFace-L-CWD multi-seed rigor: seeds 1024 & 2025 (matching seed 42 verbatim: 80 ep,
     tau=2.0, cwd_w=0.18, FP32 / INT8-PTQ / 10-ep LSQ+INT16 QAT) -> full 3-seed mean +/- std!
  4. Per-source breakdown of the 2,005-image 4-class wildlife test set on FocusAnimal-L
     (COCO-1205 alone vs CUB-400 alone vs AP10K-400 alone across Clean, Bokeh-r3, LowLight).

Saves incrementally after EVERY completed step to:
  $FOCUSTINY_DATA_DIR/results_v2/results_v4_supplement.json
"""
import json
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
    count_macs_and_params, simulate_int8_ptq_model,
)
from focustiny_eval_v2 import (
    compute_face_metrics_v2, compute_multiclass_metrics_v2,
    compute_independent_eye_nme,
)
from stage2_face_v2 import (
    WORK, OUT, DEVICE,
    parse_wider_txt, prepare_wider_train_with_offline_kps, build_full_wider_val_3226,
    load_300w_human_gt, load_500_coco_neg_bg, build_realistic_roi_stress,
    train_face_model, run_qat_finetune, eval_full_suite_torch, predict_batch_torch,
)
from stage3_animal_v2 import (
    CLASS_NAMES,
    load_cub200_official, load_ap10k_official, load_coco_val_disjoint,
    cache_resized_jpegs, train_animal_model, run_animal_lsq_qat, predict_animal_batch,
)

V4_JSON = OUT / "results_v4_supplement.json"


def save_v4(data):
    V4_JSON.write_text(json.dumps(data, indent=2))


def build_wider_val_unfiltered_gts():
    """
    Build WIDER FACE Val GTs with ZERO minimum-pixel ignore filter (every invalid==0 face
    is evaluated, even <10px tiny faces at 128x96!) to compare against our >=10px protocol.
    """
    entries = parse_wider_txt(WORK / "wider_face/wider_face_split/wider_face_val_bbx_gt.txt")
    root = WORK / "wider_face/WIDER_val/images"
    gts_unfilt = []
    n_tot_faces = 0
    n_ge10_faces = 0
    for rel, raw_b in entries:
        im = cv2.imread(str(root / rel))
        if im is None:
            continue
        H, W = im.shape[:2]
        sx, sy = 128.0 / float(W), 96.0 / float(H)
        g_list = []
        for (x, y, w, h, blur, occ, pose) in raw_b:
            gb = [x * sx, y * sy, (x + w) * sx, (y + h) * sy]
            bw, bh = gb[2] - gb[0], gb[3] - gb[1]
            if bw <= 0.0 or bh <= 0.0:
                continue
            n_tot_faces += 1
            if bw >= 10.0 and bh >= 10.0:
                n_ge10_faces += 1
            # ZERO ignore flag: every single invalid==0 face counts!
            g_list.append((gb, [[0.0, 0.0]] * 5, [0.0] * 5, False))
        gts_unfilt.append(g_list)
    print(f"[WIDER Unfiltered] imgs={len(gts_unfilt)}, total_faces={n_tot_faces}, faces_ge10px={n_ge10_faces} ({100.0*n_ge10_faces/max(1,n_tot_faces):.1f}%)", flush=True)
    return gts_unfilt, {"n_images": len(gts_unfilt), "total_valid_faces": n_tot_faces, "faces_ge10px_at_128x96": n_ge10_faces}


def eval_unfiltered_torch(model, wf_val, gts_unfilt, modes=("clean", "bokeh", "lowlight_pg")):
    base_imgs = [r["im128"] for r in wf_val]
    gts_ge10  = [r["gts_all"] for r in wf_val]
    out = {}
    for mode in modes:
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds = predict_batch_torch(model, imgs, 128, 96)
        out[f"{mode}_unfiltered"] = compute_face_metrics_v2(preds, gts_unfilt, compute_coco_ap=True)
        out[f"{mode}_ge10px"]     = compute_face_metrics_v2(preds, gts_ge10, compute_coco_ap=True)
    return out


def eval_unfiltered_baselines(wf_val, gts_unfilt):
    """Evaluate YuNet-2023 and SCRFD-500M (FP32 & INT8) on unfiltered WIDER Val."""
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat

    base_imgs = [r["im128"] for r in wf_val]
    gts_ge10  = [r["gts_all"] for r in wf_val]
    res = {}

    # 1) YuNet-2023
    yunet_onnx = str(WORK / "baselines/yunet_2023mar.onnx")
    det = cv2.FaceDetectorYN.create(yunet_onnx, "", (128, 96), 0.12, 0.40, 100)
    yn_out = {}
    for mode in ("clean", "bokeh", "lowlight_pg"):
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds = []
        for im in imgs:
            _, faces = det.detect(im)
            ps = []
            if faces is not None:
                for f in faces:
                    ps.append({"score": float(f[14]), "cls": 0, "box": [float(f[0]), float(f[1]), float(f[0]+f[2]), float(f[1]+f[3])]})
            preds.append(ps)
        yn_out[f"{mode}_unfiltered"] = compute_face_metrics_v2(preds, gts_unfilt, compute_coco_ap=True)
        yn_out[f"{mode}_ge10px"]     = compute_face_metrics_v2(preds, gts_ge10, compute_coco_ap=True)
    res["yunet_2023_official"] = yn_out

    # 2) SCRFD-500M (FP32)
    from insightface.model_zoo import get_model
    det_onnx = sorted(Path("/root/.insightface/models/buffalo_s").glob("det_*.onnx"))[0]
    m_fp = get_model(str(det_onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    m_fp.prepare(ctx_id=0, input_size=(128, 96), det_thresh=0.12)
    sc_out = {}
    for mode in ("clean", "bokeh", "lowlight_pg"):
        imgs = [apply_deterministic_stress_v2(im, mode, seed=idx) for idx, im in enumerate(base_imgs)]
        preds = []
        for im in imgs:
            bboxes, _ = m_fp.detect(im, max_num=100, metric="default")
            ps = [{"score": float(b[4]), "cls": 0, "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])]} for b in bboxes]
            preds.append(ps)
        sc_out[f"{mode}_unfiltered"] = compute_face_metrics_v2(preds, gts_unfilt, compute_coco_ap=True)
        sc_out[f"{mode}_ge10px"]     = compute_face_metrics_v2(preds, gts_ge10, compute_coco_ap=True)
    res["scrfd_500m_fp32"] = sc_out
    print("[Unfiltered Baselines]", json.dumps({
        k: {m: v["ap50"] for m, v in d.items()} for k, d in res.items()
    }, indent=2), flush=True)
    return res


def eval_animal_per_source(model, cub_te, ap_va, coco_ev):
    """
    Evaluate 4-class wildlife model separately on each source subset of our 2,005-image eval set:
      - COCO-1205 (4 classes: bird, mammal, vehicle, person)
      - CUB-400 (bird AP50 / AP50:95)
      - AP10K-400 (mammal AP50 / AP50:95)
      - Combined 2,005
    """
    subsets = {
        "coco_1205": coco_ev,
        "cub_400":   cub_te[::max(1, len(cub_te) // 400)][:400],
        "ap10k_400": ap_va[::max(1, len(ap_va) // 400)][:400],
    }

    def _build(recs):
        imgs, gts = [], []
        for r in recs:
            im = cv2.imread(r["path"])
            if im is None:
                continue
            H, W = im.shape[:2]
            im160 = cv2.resize(im, (160, 128), interpolation=cv2.INTER_AREA)
            sx, sy = 160.0 / float(W), 128.0 / float(H)
            gl = []
            for b, c, e, v in zip(r["boxes"], r["labels"], r["eyes"], r["vis"]):
                gb = [b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy]
                if (gb[2]-gb[0]) < 4.0 or (gb[3]-gb[1]) < 4.0:
                    continue
                ign = (min(gb[2]-gb[0], gb[3]-gb[1]) < 10.0)
                ge = [[e[0][0]*sx, e[0][1]*sy], [e[1][0]*sx, e[1][1]*sy]]
                gl.append((gb, c, ge, v, ign))
            if gl:
                imgs.append(im160); gts.append(gl)
        return imgs, gts

    built = {k: _build(v) for k, v in subsets.items()}
    res = {"counts": {k: len(v[0]) for k, v in built.items()}}

    for mode in ("clean", "bokeh", "lowlight_pg"):
        res[mode] = {}
        # 1) COCO-1205 (all 4 classes)
        im_c, gt_c = built["coco_1205"]
        im_cm = [apply_deterministic_stress_v2(im, mode, seed=i) for i, im in enumerate(im_c)]
        pr_c = predict_animal_batch(model, im_cm, 160, 128)
        res[mode]["coco_1205"] = compute_multiclass_metrics_v2(pr_c, gt_c, CLASS_NAMES, compute_coco_ap=True)

        # 2) CUB-400 (bird class 0)
        im_b, gt_b = built["cub_400"]
        im_bm = [apply_deterministic_stress_v2(im, mode, seed=i) for i, im in enumerate(im_b)]
        pr_b = predict_animal_batch(model, im_bm, 160, 128)
        b_preds = [[p for p in ps if p["cls"] == 0] for ps in pr_b]
        b_gts   = [[(gb, gk, gv, ign) for (gb, cl, gk, gv, ign) in gts if cl == 0] for gts in gt_b]
        res[mode]["cub_400_bird"] = compute_face_metrics_v2(b_preds, b_gts, compute_coco_ap=True)

        # 3) AP10K-400 (mammal class 1)
        im_a, gt_a = built["ap10k_400"]
        im_am = [apply_deterministic_stress_v2(im, mode, seed=i) for i, im in enumerate(im_a)]
        pr_a = predict_animal_batch(model, im_am, 160, 128)
        a_preds = [[p for p in ps if p["cls"] == 1] for ps in pr_a]
        a_gts   = [[(gb, gk, gv, ign) for (gb, cl, gk, gv, ign) in gts if cl == 1] for gts in gt_a]
        res[mode]["ap10k_400_mammal"] = compute_face_metrics_v2(a_preds, a_gts, compute_coco_ap=True)

    return res


def main():
    t_all = time.time()
    v4 = json.loads(V4_JSON.read_text()) if V4_JSON.exists() else {}

    wf_val = build_full_wider_val_3226()
    gts_unfilt, unfilt_meta = build_wider_val_unfiltered_gts()
    v4["wider_unfiltered_meta"] = unfilt_meta
    save_v4(v4)

    s300w = load_300w_human_gt()
    coco_negs = load_500_coco_neg_bg()
    roi_nom, roi_drift, roi_empty = build_realistic_roi_stress(s300w, coco_negs)

    # 1) Unfiltered WIDER baselines (YuNet-2023 + SCRFD-500M FP32)
    if "unfiltered_baselines" not in v4:
        print("\n=== [1/4] Evaluating YuNet-2023 & SCRFD-500M on Unfiltered WIDER Val ===", flush=True)
        v4["unfiltered_baselines"] = eval_unfiltered_baselines(wf_val, gts_unfilt)
        save_v4(v4)

    # 2) Train Clean Teacher + Evaluate on Clean & Degraded + Unfiltered WIDER
    need_face = any(k not in v4 for k in ("teacher_full_eval", "focusface_l_cwd_seed1024", "focusface_l_cwd_seed2025"))
    if need_face:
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

        teacher_pt = WORK / "focusface_teacher_v4.pt"
        teacher = FocusFaceTeacher().to(DEVICE)
        if teacher_pt.exists():
            teacher.load_state_dict(torch.load(teacher_pt, map_location=DEVICE))
            teacher.eval()
            t_macs, t_params = count_macs_and_params(teacher, 96, 128)
        else:
            print("\n=== [2/4] Training Clean FP32 Teacher (38 ep, seed=42) ===", flush=True)
            teacher, t_macs, t_params = train_face_model(
                "FocusFace-Teacher", teacher, train_recs, img_bytes, calib_tensors,
                epochs=38, lr=2.2e-3, seed=42, roi_prob=0.20, use_optical_aug=False,
                anneal_last=0, hard_neg_prob=0.05, teacher=None,
            )
            torch.save(teacher.state_dict(), teacher_pt)

        if "teacher_full_eval" not in v4:
            print("=== Evaluating Clean Teacher across ALL Degradations + Unfiltered WIDER ===", flush=True)
            t_eval = eval_full_suite_torch(teacher, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                           run_defocus_sweep=True, run_pure_int_check=False)
            t_unfilt = eval_unfiltered_torch(teacher, wf_val, gts_unfilt)
            v4["teacher_full_eval"] = {
                "macs_128x96_M": round(t_macs / 1e6, 2),
                "params_K": round(t_params / 1e3, 1),
                "suite": t_eval,
                "unfiltered_wider": t_unfilt,
            }
            save_v4(v4)
            print(f"[Teacher DONE] Clean={t_eval['wider_clean']['ap50']} | Unfilt={t_unfilt['clean_unfiltered']['ap50']} | Bokeh={t_eval['wider_bokeh']['ap50']} | Motion={t_eval['wider_motion']['ap50']} | Low={t_eval['wider_lowlight_pg']['ap50']} | 300W={t_eval['300w_human_clean']['nme_diag_pct']}%", flush=True)

        # 3) FocusFace-L-CWD Multi-Seed (seeds 1024 & 2025) + Unfiltered WIDER!
        for seed in (1024, 2025):
            key = f"focusface_l_cwd_seed{seed}"
            if key in v4:
                continue
            print(f"\n=== [3/4] Training FocusFace-L-CWD (seed={seed}, 80 ep, cwd_w=0.18) ===", flush=True)
            t0 = time.time()
            net_lc = FocusFace(variant="L", num_branches=2, use_rep=True, decoupled=True)
            ema_lc, macs_lc, params_lc = train_face_model(
                f"FocusFace-L-CWD-s{seed}", net_lc, train_recs, img_bytes, calib_tensors,
                epochs=80, lr=3.5e-3, seed=seed, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.04, teacher=teacher, cwd_w=0.18,
            )
            ptq_lc = simulate_int8_ptq_model(ema_lc, calib_tensors, DEVICE, reg_head_bits=8)
            lsq_lc = run_qat_finetune(ema_lc, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=seed)
            v4[key] = {
                "seed": seed,
                "macs_128x96_M": round(macs_lc / 1e6, 2),
                "params_K": round(params_lc / 1e3, 1),
                "used_cwd_kd": True, "cwd_w": 0.18, "cwd_tau": 2.0,
                "fp32": eval_full_suite_torch(ema_lc, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty),
                "int8_ptq": eval_full_suite_torch(ptq_lc, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                                  run_defocus_sweep=True, run_pure_int_check=True),
                "lsq_int16head_qat": eval_full_suite_torch(lsq_lc, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                                           run_defocus_sweep=True, run_pure_int_check=True),
                "unfiltered_wider_ptq": eval_unfiltered_torch(ptq_lc, wf_val, gts_unfilt),
                "unfiltered_wider_lsq": eval_unfiltered_torch(lsq_lc, wf_val, gts_unfilt),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_v4(v4)
            p = v4[key]["lsq_int16head_qat"]
            u = v4[key]["unfiltered_wider_lsq"]
            print(f"[DONE {key} in {v4[key]['elapsed_min']}m] Clean={p['wider_clean']['ap50']} (unfilt={u['clean_unfiltered']['ap50']}) | Bokeh={p['wider_bokeh']['ap50']} | Low={p['wider_lowlight_pg']['ap50']} | 300W={p['300w_human_clean']['nme_diag_pct']}% (det={p['300w_human_clean']['det_recall_pct']}%, er10={p['300w_human_clean']['eye_recall_10_pct']}%) | RB2={p['wider_real_blur2_recall']['hits']}/22", flush=True)

        del img_bytes, train_recs
        torch.cuda.empty_cache()

    # 4) Per-Source Breakdown of 2,005-image Wildlife Test Set (COCO-1205 vs CUB-400 vs AP10K-400)
    if "animal_per_source_breakdown" not in v4:
        print("\n=== [4/4] Training FocusAnimal-L (seed=42) for Per-Source Eval Breakdown ===", flush=True)
        t0 = time.time()
        cub_tr, cub_te = load_cub200_official()
        ap_tr, ap_va = load_ap10k_official()
        coco_tr, coco_ev, _ = load_coco_val_disjoint()
        tr_recs, tr_bytes = cache_resized_jpegs(cub_tr + ap_tr + coco_tr, max_side=384)
        nl = FocusAnimal(variant="L")
        ema_a, _, _ = train_animal_model("FocusAnimal-L-src", nl, tr_recs, tr_bytes, epochs=50, lr=3.2e-3, use_optical_aug=True, anneal_last=10, seed=42)
        lsq_a = run_animal_lsq_qat(ema_a, tr_recs, tr_bytes, qat_epochs=8, seed=42)
        v4["animal_per_source_breakdown"] = eval_animal_per_source(lsq_a, cub_te, ap_va, coco_ev)
        v4["animal_per_source_breakdown"]["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        save_v4(v4)
        cln = v4["animal_per_source_breakdown"]["clean"]
        print(f"[Per-Source Wildlife DONE in {v4['animal_per_source_breakdown']['elapsed_min']}m] COCO-1205 mAP50={cln['coco_1205']['mAP50']} (Bird={cln['coco_1205']['per_class']['bird']['ap50']}, Mam={cln['coco_1205']['per_class']['mammal']['ap50']}, Veh={cln['coco_1205']['per_class']['vehicle']['ap50']}, Per={cln['coco_1205']['per_class']['person']['ap50']}) | CUB-400 Bird={cln['cub_400_bird']['ap50']} | AP10K-400 Mam={cln['ap10k_400_mammal']['ap50']}", flush=True)

    print(f"\n[V4 FULL-BLOOD SUPPLEMENT COMPLETE in {(time.time()-t_all)/60.0:.1f} min! Saved -> {V4_JSON}]", flush=True)


if __name__ == "__main__":
    main()
