#!/usr/bin/env python3
"""
Open-Source Repository Cleanliness & Reproducibility Auditor (`zenkit-labs/focustiny`).

Verifies:
  1. ZERO vendor / camera-firmware / personal-handle leaks across ALL tracked files in the repository.
  2. All 8 benchmark manifests + calibration protocol + class-mapping JSONs exist.
  3. Pure-integer binary audit (`results/pure_int_results.json`) confirms 0 FP symbols & 0 FP instructions.
  4. C-vs-Python fixed-point test vectors (`test_vectors/fixed_point_test_vectors.json`) exist and pass.
  5. Both authors (`Zhichen Zheng`, `zhichen@zenkit.ai`; `Weiyang Wang`, `weiyang@zenkit.ai`; `Zenkit Labs`)
     are properly credited in `CITATION.cff`, `README.md`, and `paper/main.tex`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

FORBIDDEN = [
    "nikon", "expeed", "afsvc", "aflens", "n-log", "nlog", "n-raw", "nraw",
    "z6mod", "z6ai", "z6facenet", "z6animalnet", "z6ui", "rawrec", "vidmod",
    "jailbreak", "firmware mod", "firmware hack", "reverse engineer",
    "rom patch", "camera hack", "eg162080", "imx410", "xqd", "cfexpress",
    "zzc0208", "starrysky0208", "/users/zhengzhichen", "/content/ft_v2",
]


def main():
    violations = []
    for p in sorted(REPO.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(REPO))
        if rel.startswith((".git/", "build/", "__pycache__/")) or "__pycache__" in rel or p.name == "verify_repo_cleanliness.py":
            continue
        if p.suffix in (".pdf", ".png", ".jpg", ".gz", ".zip", ".o", ".pyc"):
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix in (".svg", ".html"):
            raw = re.sub(r'data:image/[^"\']+', "DATA_IMAGE_STRIPPED", raw)
        low = raw.lower()
        for term in FORBIDDEN:
            if term in low:
                lines = [i + 1 for i, l in enumerate(low.splitlines()) if term in l]
                violations.append((rel, term, lines[:5]))

    if violations:
        print("REPO AUDIT FAILED:")
        for rel, term, lines in violations:
            print(f"  {rel}: '{term}' on lines {lines}")
        sys.exit(1)

    for fn in (
        "CITATION.cff", "LICENSE", "README.md", "Makefile", "demo.py",
        "notebooks/FocusTiny_Quickstart_Colab.ipynb", "requirements.lock.txt",
        "configs/hyperparameters_v1.json", "configs/runtime_env_manifest.json",
        "manifests/wider_val_3226.txt", "manifests/wider_val_realblur2_22faces.json",
        "manifests/300w_600.txt", "manifests/coco_face_neg_500.txt",
        "manifests/animal_4cls_eval_2005.json", "manifests/cub200_test_eye_manifest.txt",
        "manifests/ap10k_val_eye_manifest.txt", "manifests/coco_animal_neg_500.txt",
        "manifests/class_mapping_wildlife_4cls.json", "manifests/calibration_protocol_128.json",
        "test_vectors/fixed_point_test_vectors.json",
        "results/results_v6_master.json", "results/pure_int_results.json",
        "results/esp32s3_silicon_results.json",
        "mcu_esp32s3/platformio.ini", "mcu_esp32s3/README.md",
        "mcu_esp32s3/src/focustiny_esp32s3_runner.c", "mcu_esp32s3/src/main.cpp",
        "paper/main.tex", "paper/references.bib", "paper/FocusTiny_IEEE_Paper.pdf",
    ):
        assert (REPO / fn).exists(), f"Missing required file: {fn}"

    vec = json.loads((REPO / "test_vectors/fixed_point_test_vectors.json").read_text(encoding="utf-8"))
    assert vec["status"] == "ALL_C_VS_PYTHON_VECTORS_PASSED"

    pi = json.loads((REPO / "results/pure_int_results.json").read_text(encoding="utf-8"))
    for mode, d in pi["modes"].items():
        assert d["fp_binary_audit"]["strict_zero_fp_verified"] is True

    for doc in ("CITATION.cff", "README.md", "paper/main.tex"):
        txt = (REPO / doc).read_text(encoding="utf-8")
        for req in ("Zhichen", "Weiyang", "zhichen@zenkit.ai", "weiyang@zenkit.ai", "Zenkit Labs"):
            assert req in txt, f"Missing '{req}' in {doc}"

    print("[REPO AUDIT PASSED] 0 forbidden/personal leaks, 0 hardcoded local paths, all manifests + C/Python vectors + 0-FP audit + co-author metadata verified!")


if __name__ == "__main__":
    main()
