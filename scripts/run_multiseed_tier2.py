#!/usr/bin/env python3
"""
FocusTiny V3 (Tier 2 Supplement):
  1. Exports 100% transparent, reproducible evaluation test manifests:
     - manifests/wider_val_3226.txt
     - manifests/wider_val_realblur2_22faces.json
     - manifests/300w_600.txt
     - manifests/coco_face_neg_500.txt
     - manifests/animal_4cls_eval_2005.json (exact source/class/instance breakdown!)
     - manifests/cub200_test_eye_manifest.txt
     - manifests/ap10k_val_eye_manifest.txt
     - manifests/coco_animal_neg_500.txt
  2. Face Multi-Seed Rigor + Controlled CWD Toggle on FocusFace-L:
     - FocusFace-L (seed 1024, cwd=False): FP32 / INT8-PTQ / LSQ+INT16-Head QAT
     - FocusFace-L (seed 2025, cwd=False): FP32 / INT8-PTQ / LSQ+INT16-Head QAT
     - FocusFace-Teacher (38 ep, clean) -> FocusFace-L WITH Online CWD KD (seed 42, tau=2.0, cwd_w=0.18):
       FP32 / INT8-PTQ / LSQ+INT16-Head QAT (direct single-variable On vs Off proof!)
  3. Wildlife Multi-Seed Rigor on FocusAnimal-L:
     - FocusAnimal-L (seed 1024): FP32 / INT8-PTQ / LSQ+INT16-Head QAT
     - FocusAnimal-L (seed 2025): FP32 / INT8-PTQ / LSQ+INT16-Head QAT

Saves incrementally after EVERY completed model to:
  $FOCUSTINY_DATA_DIR/results_v2/results_tier2_supplement.json
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / 'focustiny'), str(REPO_ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from focustiny_models_v2 import (
    FocusFace, FocusFaceTeacher, FocusAnimal,
    count_macs_and_params, simulate_int8_ptq_model,
)
from focustiny_eval_v2 import compute_face_metrics_v2, compute_independent_eye_nme
from stage2_face_v2 import (
    WORK, OUT, DEVICE,
    prepare_wider_train_with_offline_kps, build_full_wider_val_3226,
    load_300w_human_gt, load_500_coco_neg_bg, build_realistic_roi_stress,
    train_face_model, run_qat_finetune, eval_full_suite_torch, predict_batch_torch,
)
from stage3_animal_v2 import (
    COCO_TO_4CLS, CLASS_NAMES,
    load_cub200_official, load_ap10k_official, load_coco_val_disjoint,
    cache_resized_jpegs, build_eval_caches, train_animal_model,
    run_animal_lsq_qat, eval_animal_suite,
)

SUPP_JSON = OUT / "results_tier2_supplement.json"
MAN_DIR = WORK / "manifests"
MAN_DIR.mkdir(parents=True, exist_ok=True)


def save_supp(data):
    SUPP_JSON.write_text(json.dumps(data, indent=2))


def export_all_manifests(wf_val, s300w, cub_te, ap_va, coco_ev, caches):
    """Export exact, auditable file lists & class statistics for every benchmark split."""
    print("\n=== [Manifests] Exporting exact test-set manifests ===", flush=True)

    # 1) WIDER FACE Val 3,226 images + exact RealBlur2 (N=22) faces
    wider_root = str(WORK / "wider_face/WIDER_val/images") + "/"
    wider_rels = [r["path"].replace(wider_root, "") for r in wf_val]
    (MAN_DIR / "wider_val_3226.txt").write_text("\n".join(wider_rels) + "\n")

    rb2_faces = []
    for r in wf_val:
        rel = r["path"].replace(wider_root, "")
        for gb, _k, _v, ign in r["gts_blur2"]:
            if not ign:
                rb2_faces.append({
                    "image": rel,
                    "box_128x96": [round(float(x), 2) for x in gb],
                    "w_px": round(float(gb[2] - gb[0]), 2),
                    "h_px": round(float(gb[3] - gb[1]), 2),
                })
    (MAN_DIR / "wider_val_realblur2_22faces.json").write_text(json.dumps({
        "description": "All faces in WIDER FACE Val (3,226 imgs) with attribute blur==2, invalid==0, and resized width,height >= 10px at 128x96.",
        "n_faces": len(rb2_faces),
        "faces": rb2_faces,
    }, indent=2))

    # 2) 300W 600 human-annotated faces
    r300 = str(WORK / "300w") + "/"
    (MAN_DIR / "300w_600.txt").write_text("\n".join(s["path"].replace(r300, "") for s in s300w) + "\n")

    # 3) Face Background FPPI: 500 zero-person COCO val2017 filenames (reproducing load_500_coco_neg_bg exactly)
    ann_i = json.loads((WORK / "coco/annotations/instances_val2017.json").read_text())
    person_img_ids = {a["image_id"] for a in ann_i["annotations"] if a["category_id"] == 1}
    face_neg_files = []
    for info in sorted(ann_i["images"], key=lambda x: x["id"]):
        if info["id"] not in person_img_ids:
            p = WORK / "coco/val2017" / info["file_name"]
            if p.exists():
                face_neg_files.append(info["file_name"])
                if len(face_neg_files) >= 500:
                    break
    (MAN_DIR / "coco_face_neg_500.txt").write_text("\n".join(face_neg_files) + "\n")

    # 4) Wildlife 4-class 2,005 disjoint eval manifest (exact reproduction of build_eval_caches)
    det_pool = (
        coco_ev
        + cub_te[::max(1, len(cub_te) // 400)][:400]
        + ap_va[::max(1, len(ap_va) // 400)][:400]
    )
    src_counts = Counter()
    cls_valid_boxes = Counter()
    cls_ign_boxes = Counter()
    cls_img_presence = Counter()
    coco_cat_counts = Counter()

    # Map COCO file_name -> raw COCO category IDs for complete transparency
    img_id_by_fn = {info["file_name"]: info["id"] for info in ann_i["images"]}
    cat_name_by_id = {c["id"]: c["name"] for c in ann_i["categories"]}
    raw_coco_anns_by_id = {}
    for a in ann_i["annotations"]:
        if a.get("iscrowd", 0) or a["category_id"] not in COCO_TO_4CLS:
            continue
        x, y, w, h = a["bbox"]
        if w < 10.0 or h < 10.0:
            continue
        raw_coco_anns_by_id.setdefault(a["image_id"], []).append(a["category_id"])

    manifest_entries = []
    for r in det_pool:
        im = cv2.imread(r["path"])
        if im is None:
            continue
        H, W = im.shape[:2]
        sx, sy = 160.0 / float(W), 128.0 / float(H)
        valid_c, ign_c = [], []
        for b, c in zip(r["boxes"], r["labels"]):
            gb = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
            if (gb[2] - gb[0]) < 4.0 or (gb[3] - gb[1]) < 4.0:
                continue
            ign = (min(gb[2] - gb[0], gb[3] - gb[1]) < 10.0)
            if ign:
                ign_c.append(int(c))
            else:
                valid_c.append(int(c))
        if not (valid_c or ign_c):
            continue
        src = r["source"]
        src_counts[src] += 1
        fn = Path(r["path"]).name
        if src == "cub200":
            fn = str(Path(r["path"]).relative_to(WORK / "cub200/CUB_200_2011/images"))
        elif src == "coco":
            iid = img_id_by_fn.get(fn)
            for cid in raw_coco_anns_by_id.get(iid, []):
                coco_cat_counts[f"{cid}:{cat_name_by_id.get(cid, cid)}"] += 1
        for c in valid_c:
            cls_valid_boxes[CLASS_NAMES[c]] += 1
        for c in ign_c:
            cls_ign_boxes[CLASS_NAMES[c]] += 1
        for c in set(valid_c):
            cls_img_presence[CLASS_NAMES[c]] += 1
        manifest_entries.append({
            "source": src,
            "filename": fn,
            "valid_classes": [CLASS_NAMES[c] for c in valid_c],
            "n_valid_boxes": len(valid_c),
            "n_ignored_small_boxes": len(ign_c),
        })

    animal_manifest = {
        "total_images": len(manifest_entries),
        "source_image_counts": dict(src_counts),
        "split_protocol": {
            "coco_val2017": "Images sorted by COCO image_id; indices 0..3399 with target objects -> training supplement; indices 3400..4999 with target objects -> strictly disjoint evaluation; zero-target images (first 500) -> background FPPI test.",
            "cub200_2011": "Official Caltech train/test split (5,994 train / 5,794 test). 400 uniformly strided test images included in 4-class mAP; all 5,623 eye-visible test images evaluated for Bird Eye NME.",
            "ap10k": "Official train/val split (7,023 train / 995 val across 54 mammal species). 400 uniformly strided val images included in 4-class mAP; all 977 eye-visible val images evaluated for Mammal Eye NME.",
        },
        "coco_category_mapping": {
            "bird": [16],
            "mammal": [17, 18, 19, 20, 21, 22, 23, 24, 25],
            "vehicle": [2, 3, 4, 5, 6, 7, 8, 9],
            "person": [1],
        },
        "per_class_valid_instances_ge10px": dict(cls_valid_boxes),
        "per_class_ignored_small_instances_4to10px": dict(cls_ign_boxes),
        "per_class_images_with_valid_instance": dict(cls_img_presence),
        "coco_eval_raw_category_instances": dict(sorted(coco_cat_counts.items())),
        "images": manifest_entries,
    }
    (MAN_DIR / "animal_4cls_eval_2005.json").write_text(json.dumps(animal_manifest, indent=2))

    # 5) CUB-200 & AP-10K eye-visible manifests + Wildlife FPPI zero-target COCO filenames
    cub_eye_fns = [
        str(Path(r["path"]).relative_to(WORK / "cub200/CUB_200_2011/images"))
        for r in cub_te if (r["vis"][0][0] >= 0.5 or r["vis"][0][1] >= 0.5)
    ]
    (MAN_DIR / "cub200_test_eye_manifest.txt").write_text("\n".join(cub_eye_fns) + "\n")

    ap_eye_fns = [
        Path(r["path"]).name
        for r in ap_va if any((v[0] >= 0.5 or v[1] >= 0.5) for v in r["vis"])
    ]
    (MAN_DIR / "ap10k_val_eye_manifest.txt").write_text("\n".join(ap_eye_fns) + "\n")

    # Wildlife zero-target COCO negs
    by_img_4cls = set()
    for a in ann_i["annotations"]:
        if a.get("iscrowd", 0) or a["category_id"] not in COCO_TO_4CLS:
            continue
        x, y, w, h = a["bbox"]
        if w >= 10.0 and h >= 10.0:
            by_img_4cls.add(a["image_id"])
    anim_neg_files = []
    for info in sorted(ann_i["images"], key=lambda x: x["id"]):
        if info["id"] not in by_img_4cls:
            p = WORK / "coco/val2017" / info["file_name"]
            if p.exists():
                anim_neg_files.append(info["file_name"])
                if len(anim_neg_files) >= 500:
                    break
    (MAN_DIR / "coco_animal_neg_500.txt").write_text("\n".join(anim_neg_files) + "\n")

    summary = {
        "wider_val_imgs": len(wider_rels),
        "wider_realblur2_faces": len(rb2_faces),
        "300w_imgs": len(s300w),
        "coco_face_neg_imgs": len(face_neg_files),
        "animal_4cls_eval_imgs": len(manifest_entries),
        "animal_4cls_sources": dict(src_counts),
        "animal_4cls_valid_boxes": dict(cls_valid_boxes),
        "animal_4cls_ignored_boxes": dict(cls_ign_boxes),
        "animal_4cls_img_presence": dict(cls_img_presence),
        "cub200_eye_imgs": len(cub_eye_fns),
        "ap10k_eye_imgs": len(ap_eye_fns),
        "coco_animal_neg_imgs": len(anim_neg_files),
    }
    print("[Manifests Summary]", json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    t_all = time.time()
    supp = json.loads(SUPP_JSON.read_text()) if SUPP_JSON.exists() else {}

    # ------------------------------------------------------------------
    # PART A: Load Data & Export Exact Reproducible Manifests
    # ------------------------------------------------------------------
    wf_val = build_full_wider_val_3226()
    s300w = load_300w_human_gt()
    coco_negs = load_500_coco_neg_bg()
    roi_nom, roi_drift, roi_empty = build_realistic_roi_stress(s300w, coco_negs)

    cub_tr, cub_te = load_cub200_official()
    ap_tr, ap_va = load_ap10k_official()
    coco_tr, coco_ev, anim_neg_imgs = load_coco_val_disjoint()
    anim_caches = build_eval_caches(cub_te, ap_va, coco_ev)

    if "manifest_summary" not in supp:
        supp["manifest_summary"] = export_all_manifests(wf_val, s300w, cub_te, ap_va, coco_ev, anim_caches)
        save_supp(supp)

    # ------------------------------------------------------------------
    # PART B: Face Tier 2 Supplement (FocusFace-L seeds 1024/2025 + CWD Toggle)
    # ------------------------------------------------------------------
    need_face = any(
        k not in supp for k in ("focusface_l_seed1024", "focusface_l_seed2025", "focusface_l_with_cwd_seed42")
    )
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

        # B1 & B2: FocusFace-L seeds 1024 & 2025 (matching seed 42 protocol verbatim!)
        for seed in (1024, 2025):
            key = f"focusface_l_seed{seed}"
            if key in supp:
                continue
            print(f"\n=== [Face Multi-Seed] Training FocusFace-L (seed={seed}, cwd=False) ===", flush=True)
            t0 = time.time()
            net_l = FocusFace(variant="L", num_branches=2, use_rep=True, decoupled=True)
            ema_l, macs_l, params_l = train_face_model(
                f"FocusFace-L-s{seed}", net_l, train_recs, img_bytes, calib_tensors,
                epochs=80, lr=3.5e-3, seed=seed, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.04, teacher=None, cwd_w=0.0,
            )
            ptq_l = simulate_int8_ptq_model(ema_l, calib_tensors, DEVICE, reg_head_bits=8)
            lsq_l = run_qat_finetune(ema_l, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=seed)
            supp[key] = {
                "seed": seed,
                "macs_128x96_M": round(macs_l / 1e6, 2),
                "params_K": round(params_l / 1e3, 1),
                "used_cwd_kd": False,
                "fp32": eval_full_suite_torch(ema_l, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty),
                "int8_ptq": eval_full_suite_torch(ptq_l, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                                  run_defocus_sweep=True, run_pure_int_check=True),
                "lsq_int16head_qat": eval_full_suite_torch(lsq_l, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                                           run_defocus_sweep=True, run_pure_int_check=True),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_supp(supp)
            p = supp[key]["lsq_int16head_qat"]
            print(f"[DONE {key} in {supp[key]['elapsed_min']}m] Clean={p['wider_clean']['ap50']} ({p['wider_clean']['ap50_95']}) | Bokeh={p['wider_bokeh']['ap50']} | Low={p['wider_lowlight_pg']['ap50']} | 300W={p['300w_human_clean']['nme_diag_pct']}% | RB2={p['wider_real_blur2_recall']['hits']}/{p['wider_real_blur2_recall']['n_faces']} | FPPI={p['fppi_clean']['fppi']}", flush=True)

        # B3: Controlled CWD Toggle on FocusFace-L (seed=42, tau=2.0, cwd_w=0.18 vs seed=42 cwd=0)
        if "focusface_l_with_cwd_seed42" not in supp:
            print("\n=== [Face CWD Toggle] Training Clean Teacher (38 ep) + FocusFace-L WITH CWD (seed=42) ===", flush=True)
            t0 = time.time()
            teacher_pt = WORK / "focusface_teacher_v3.pt"
            teacher = FocusFaceTeacher().to(DEVICE)
            if teacher_pt.exists():
                teacher.load_state_dict(torch.load(teacher_pt, map_location=DEVICE))
                teacher.eval()
            else:
                teacher, t_macs, t_params = train_face_model(
                    "FocusFace-Teacher", teacher, train_recs, img_bytes, calib_tensors,
                    epochs=38, lr=2.2e-3, seed=42, roi_prob=0.20, use_optical_aug=False,
                    anneal_last=0, hard_neg_prob=0.05, teacher=None,
                )
                torch.save(teacher.state_dict(), teacher_pt)
                supp["teacher_fp32_check"] = {
                    "macs_M": round(t_macs / 1e6, 2),
                    "wider_clean": compute_face_metrics_v2(
                        predict_batch_torch(teacher, [r["im128"] for r in wf_val], 128, 96),
                        [r["gts_all"] for r in wf_val], compute_coco_ap=True,
                    ),
                }
                save_supp(supp)

            net_lc = FocusFace(variant="L", num_branches=2, use_rep=True, decoupled=True)
            ema_lc, macs_lc, params_lc = train_face_model(
                "FocusFace-L-CWD-s42", net_lc, train_recs, img_bytes, calib_tensors,
                epochs=80, lr=3.5e-3, seed=42, roi_prob=0.25, use_optical_aug=True,
                anneal_last=15, hard_neg_prob=0.04, teacher=teacher, cwd_w=0.18,
            )
            ptq_lc = simulate_int8_ptq_model(ema_lc, calib_tensors, DEVICE, reg_head_bits=8)
            lsq_lc = run_qat_finetune(ema_lc, train_recs, img_bytes, use_lsq=True, reg_head_bits=16, qat_epochs=10, seed=42)
            supp["focusface_l_with_cwd_seed42"] = {
                "seed": 42,
                "macs_128x96_M": round(macs_lc / 1e6, 2),
                "params_K": round(params_lc / 1e3, 1),
                "used_cwd_kd": True,
                "cwd_w": 0.18,
                "cwd_tau": 2.0,
                "fp32": eval_full_suite_torch(ema_lc, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty),
                "int8_ptq": eval_full_suite_torch(ptq_lc, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                                  run_defocus_sweep=True, run_pure_int_check=True),
                "lsq_int16head_qat": eval_full_suite_torch(lsq_lc, wf_val, s300w, coco_negs, roi_nom, roi_drift, roi_empty,
                                                           run_defocus_sweep=True, run_pure_int_check=True),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_supp(supp)
            p = supp["focusface_l_with_cwd_seed42"]["lsq_int16head_qat"]
            print(f"[DONE FocusFace-L w/ CWD in {supp['focusface_l_with_cwd_seed42']['elapsed_min']}m] Clean={p['wider_clean']['ap50']} | Bokeh={p['wider_bokeh']['ap50']} | Low={p['wider_lowlight_pg']['ap50']} | 300W={p['300w_human_clean']['nme_diag_pct']}% | RB2={p['wider_real_blur2_recall']['hits']}/{p['wider_real_blur2_recall']['n_faces']} | FPPI={p['fppi_clean']['fppi']}", flush=True)

        # Free Face RAM cache before loading Animal RAM cache
        del img_bytes, train_recs
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART C: Wildlife Multi-Seed Supplement (FocusAnimal-L seeds 1024 & 2025)
    # ------------------------------------------------------------------
    need_anim = any(k not in supp for k in ("focusanimal_l_seed1024", "focusanimal_l_seed2025"))
    if need_anim:
        all_tr_raw = cub_tr + ap_tr + coco_tr
        print(f"\n[RAM Cache] Encoding {len(all_tr_raw)} wildlife training JPEGs...", flush=True)
        tr_recs, tr_bytes = cache_resized_jpegs(all_tr_raw, max_side=384)
        calib_imgs = []
        for idx in range(0, len(tr_recs), max(1, len(tr_recs) // 128))[:128]:
            im = cv2.imdecode(np.frombuffer(tr_bytes[idx], np.uint8), cv2.IMREAD_COLOR)
            calib_imgs.append(cv2.resize(im, (160, 128), interpolation=cv2.INTER_AREA))
        calib_t = [
            torch.from_numpy(np.stack([c.transpose(2, 0, 1) for c in calib_imgs[i:i + 32]])).float() / 255.0
            for i in range(0, len(calib_imgs), 32)
        ]

        for seed in (1024, 2025):
            key = f"focusanimal_l_seed{seed}"
            if key in supp:
                continue
            print(f"\n=== [Animal Multi-Seed] Training FocusAnimal-L (seed={seed}) ===", flush=True)
            t0 = time.time()
            nl = FocusAnimal(variant="L")
            ema_a, m_a, p_a = train_animal_model(
                f"FocusAnimal-L-s{seed}", nl, tr_recs, tr_bytes,
                epochs=50, lr=3.2e-3, use_optical_aug=True, anneal_last=10, seed=seed,
            )
            ptq_a = simulate_int8_ptq_model(ema_a, calib_t, DEVICE)
            lsq_a = run_animal_lsq_qat(ema_a, tr_recs, tr_bytes, qat_epochs=8, seed=seed)
            supp[key] = {
                "seed": seed,
                "macs_160x128_M": round(m_a / 1e6, 2),
                "macs_roi_96x96_M": round(count_macs_and_params(nl, 96, 96)[0] / 1e6, 2),
                "params_K": round(p_a / 1e3, 1),
                "fp32": eval_animal_suite(ema_a, anim_caches, anim_neg_imgs),
                "int8_ptq": eval_animal_suite(ptq_a, anim_caches, anim_neg_imgs),
                "lsq_int16head_qat": eval_animal_suite(lsq_a, anim_caches, anim_neg_imgs),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            save_supp(supp)
            p = supp[key]["lsq_int16head_qat"]
            print(f"[DONE {key} in {supp[key]['elapsed_min']}m] Clean={p['det4_clean']['mAP50']} ({p['det4_clean']['mAP50_95']}) | Bokeh={p['det4_bokeh']['mAP50']} | Low={p['det4_lowlight_pg']['mAP50']} | CUB={p['cub200_test_full_clean']['nme_diag_pct']}% | AP10K={p['ap10k_val_full_clean']['nme_diag_pct']}% | FPPI={p['fppi_clean']['fppi']}", flush=True)

    print(f"\n[TIER 2 SUPPLEMENT ALL COMPLETE in {(time.time()-t_all)/60.0:.1f} min! Saved -> {SUPP_JSON}]", flush=True)


if __name__ == "__main__":
    main()
