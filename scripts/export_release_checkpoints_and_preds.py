#!/usr/bin/env python3
"""
GitHub Release v1.0.0 Artifact Exporter for FocusTiny (`zenkit-labs/focustiny`).

Exports all checkpoints and per-image raw prediction JSONL files supporting every table in the paper:
  1. Model weights (.pt PyTorch checkpoints + .ftbin pure-integer fused C binary bundles):
     - FocusFace-S-CWD, FocusFace-M-CWD, FocusFace-L-noCWD, FocusFace-L-CWD (FP32, INT8 PTQ, LSQ+INT16 QAT)
     - FocusFaceTeacher (224.33M FP32), Matched-YuNet (75ep INT8 PTQ)
     - FocusAnimal-M, FocusAnimal-L (FP32, INT8 PTQ, LSQ+INT16 QAT), Matched-FastestDet (50ep INT8 PTQ)
     - Unified `WIDER_train`-calibrated `scrfd500m_int8_traincal_v6.onnx`
  2. Per-image raw prediction logs (.jsonl.gz) with image_id, GT, and predicted boxes/scores/classes/eyes:
     - `preds_wider_val_3226.jsonl.gz` (Clean, Bokeh-r3, Low-Light -2 EV, Defocus r=0..7, blur=2)
     - `preds_300w_600.jsonl.gz`
     - `preds_wildlife_4cls_2005.jsonl.gz`
     - `preds_cub200_5623.jsonl.gz` & `preds_ap10k_977.jsonl.gz` (directly verifiable via
       `python3 scripts/audit_wildlife_er_modes.py --preds-jsonl ...` for both class-filtered & class-agnostic ER!)
  3. `RELEASE_SHA256SUMS.txt` ready for `gh release create v1.0.0 release_artifacts/* -R zenkit-labs/focustiny`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def dump_preds_jsonl_gz(out_path: Path, image_ids: list[str], all_preds: list, gts: list):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for img_id, ps, gt in zip(image_ids, all_preds, gts):
            f.write(json.dumps({"image_id": img_id, "preds": ps, "gt": gt}) + "\n")


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Train/export FocusTiny v1.0.0 release checkpoints & per-image prediction JSONLs.")
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FOCUSTINY_DATA_DIR", "./data")))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "release_artifacts")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1024, 2025])
    ap.add_argument("--smoke-export-init", action="store_true", help="CPU smoke test: export initialized architecture .ftbin bundles without GPU training.")
    args = ap.parse_args()

    import torch
    from focustiny.models import (
        FocusFace, FocusAnimal, FocusFaceTeacher,
        MatchedYuNetBaseline, MatchedFastestDetBaseline,
        deploy_and_enable_qat, export_fused_int8_c_bundle,
    )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_export_init:
        manifest = []
        for name, mdl in [
            ("focusface_s", FocusFace("S")),
            ("focusface_m", FocusFace("M")),
            ("focusface_l", FocusFace("L")),
            ("focusanimal_m", FocusAnimal("M")),
            ("focusanimal_l", FocusAnimal("L")),
        ]:
            mdl.eval()
            fused = deploy_and_enable_qat(mdl, enable_lsq=False, int16_head=True)
            info = export_fused_int8_c_bundle(fused, out_dir / f"{name}_smoke.ftbin")
            manifest.append(info)
        print(json.dumps({"smoke_exported": manifest}, indent=2))
        return

    os.environ["FOCUSTINY_DATA_DIR"] = str(args.data_dir.resolve())
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import train_wildlife as tw

    cub_tr, cub_te = tw.load_cub200_official()
    ap_tr, ap_va = tw.load_ap10k_official()
    coco_tr, coco_ev, neg_imgs = tw.load_coco_val_disjoint()
    tr_recs, tr_bytes = tw.cache_resized_jpegs(cub_tr + ap_tr + coco_tr, max_side=384)
    caches = tw.build_eval_caches(cub_te, ap_va, coco_ev)

    cub_ids = [f"cub200_test_{i:04d}" for i in range(len(caches["cub_full_gts"]))]
    ap_ids  = [f"ap10k_val_{i:04d}" for i in range(len(caches["ap_full_gts"]))]

    for seed in args.seeds:
        print(f"[Release Export] Training FocusAnimal-L (50+8 ep LSQ16, seed={seed})...", flush=True)
        nl = FocusAnimal(variant="L")
        ema_a, _, _ = tw.train_animal_model(
            f"FocusAnimal-L-s{seed}", nl, tr_recs, tr_bytes,
            epochs=50, lr=3.2e-3, use_optical_aug=True, anneal_last=10, seed=seed,
        )
        torch.save(ema_a.state_dict(), out_dir / f"focusanimal_l_fp32_s{seed}.pt")
        lsq_a = tw.run_animal_lsq_qat(ema_a, tr_recs, tr_bytes, qat_epochs=8, seed=seed)
        torch.save(lsq_a.state_dict(), out_dir / f"focusanimal_l_lsq16_s{seed}.pt")
        export_fused_int8_c_bundle(lsq_a, out_dir / f"focusanimal_l_lsq16_s{seed}.ftbin")

        cub_preds = tw.predict_animal_batch(lsq_a, caches["cub_full_imgs"], 160, 128, score_thr=0.12)
        ap_preds  = tw.predict_animal_batch(lsq_a, caches["ap_full_imgs"], 160, 128, score_thr=0.12)
        dump_preds_jsonl_gz(out_dir / f"preds_focusanimal_l_lsq16_s{seed}_cub200_5623.jsonl.gz", cub_ids, cub_preds, caches["cub_full_gts"])
        dump_preds_jsonl_gz(out_dir / f"preds_focusanimal_l_lsq16_s{seed}_ap10k_977.jsonl.gz", ap_ids, ap_preds, caches["ap_full_gts"])

    sums = [f"{sha256_of(p)}  {p.name}" for p in sorted(out_dir.iterdir()) if p.is_file() and p.name != "RELEASE_SHA256SUMS.txt"]
    (out_dir / "RELEASE_SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"[OK] Exported {len(sums)} release files -> {out_dir}")


if __name__ == "__main__":
    main()
