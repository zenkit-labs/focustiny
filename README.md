# FocusTiny: Synthetic-Degradation-Aware, Pure-Integer Subject and Eye Detection Under Bounded SRAM

**Authors:** Zhichen Zheng* (`zhichen@zenkit.ai`) and Weiyang Wang (`weiyang@zenkit.ai`) — **Zenkit Labs** (*Corresponding author)

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zenkit-labs/focustiny/blob/main/notebooks/FocusTiny_Quickstart_Colab.ipynb)
[![C Core: Zero FP](https://img.shields.io/badge/ANSI--C11-0%20FP%20Instructions-success.svg)](c_core/pure_int_core.h)
[![Target MCU: ESP32-S3](https://img.shields.io/badge/ESP32--S3%20240MHz-19.5--35.0%20FPS%202C%20PIE-orange.svg)](mcu_esp32s3/README.md)

Official open-source implementation, portable zero-floating-point ANSI-C reference inference core, target-MCU **ESP32-S3R8** (`240 MHz` dual-core Xtensa LX7 + 128-bit PIE SIMD) 1-core/2-core benchmark firmware, fixed-point C-vs-Python test vectors, split manifests, and figure/table reproduction suite for **FocusTiny** ([paper/FocusTiny_IEEE_Paper.pdf](paper/FocusTiny_IEEE_Paper.pdf)).

---

## 1. Scope & Memory-Bounded Architecture Tiers

FocusTiny is a resource-bounded, degradation-aware, reproducible pure-integer deployment pipeline engineered for **memory and deployment efficiency under synthetic optical/sensor degradations** rather than clean-image or facial-landmark superiority over heavier unconstrained detectors. Under ISP line-buffer streaming (excluding `<4 KiB` call stack and external frame/OS/code buffers), FocusTiny targets two explicit binary-KiB **accounted model working arena** tiers:

| Model Family | Input (Full / ROI) | MACs (Full / ROI) | Peak Act. SRAM | Working Arena (1C / 2C)* | Flash/ROM (INT8) | ESP32-S3 PIE 1C / 2C (Full; ROI)† | Host Apple M4 SIMD |
|---|---|---:|---:|---:|---:|---:|---:|
| **FocusFace-S** | `128×96` / `96×64` | `4.25M` / `2.13M` | `72.0 KiB` | **`77.5` / `85.5 KiB`** (`<100 KiB`) | `71.3 KiB` | `82.6` / `72.5 ms` (`12.1` / `13.8 FPS`) | `0.99 ms` |
| **FocusFace-M** | `128×96` / `96×64` | `5.42M` / `2.71M` | `84.0 KiB` | **`89.5` / `97.9 KiB`** (`<100 KiB`) | `95.5 KiB` | **`53.5` / `40.5 ms`** (`18.7` / `24.7 FPS`; ROI `33.6` / `28.6 ms`, `35.0 FPS`) | `0.96 ms` |
| **FocusFace-L** | `128×96` / `96×64` | `7.80M` / `3.90M` | `84.0 KiB` | **`89.5` / `98.6 KiB`** (`<100 KiB`) | `137.9 KiB` | **`70.0` / `51.2 ms`** (`14.3` / `19.5 FPS`; ROI `44.2` / `37.0 ms`, `27.0 FPS`) | `1.19 ms` |
| **FocusAnimal-M** | `160×128` / `96×96` | `8.03M` / `3.61M` | `120.0 KiB` | **`125.5` / `134.3 KiB`** (`1C <128 KiB`) | `103.0 KiB` | `135.8` / `117.9 ms` (`7.4` / `8.5 FPS`) | `1.36 ms` |
| **FocusAnimal-L** | `160×128` / `96×96` | `9.56M` / `4.30M` | `120.0 KiB` | **`125.5` / `152.4 KiB`** (`1C <128 KiB`) | `139.2 KiB` | `142.8` / `121.5 ms` (`7.0` / `8.2 FPS`; ROI `74.1` / `64.5 ms`, `15.5 FPS`) | `1.47 ms` |

*\*1-Core (`1C`) Accounted Working Arena = Peak Ping-Pong Live Activation SRAM + `5.5 KiB` (`1,542 B` Q15/Q16 LUTs + `4,096 B` detection/NMS scratch, `0 B` extra heap); 2-Core (`2C`, `esp_nn_dual_core_enable`) adds worker core stack, TCB, and private slice scratch (`+7.8–9.1 KiB` on FocusFace, remaining `<100 KiB`; `+8.8–26.9 KiB` on FocusAnimal, exceeding `128 KiB` in `2C` while staying `125.5 KiB < 128 KiB` in `1C`). LSQ+INT16-head QAT adds `+0.75–1.97 KiB` Flash/ROM and `0 B` SRAM. †Measured strictly inside ESP32-S3R8 on-chip internal SRAM (`240 MHz` Xtensa LX7 + 128-bit PIE SIMD, `0` FP instructions, ISP-streamed); spilling the working arena to external `80 MHz` Octal PSRAM adds a `1.13–1.20×` latency penalty (see `results/esp32s3_silicon_results.json` and `mcu_esp32s3/`).*

---

## 2. Complete Reproducibility Map (15-Item Artifact Checklist)

| # | Reproducibility Component | Exact Location / Command |
|---|---|---|
| 1 | Training & evaluation pipelines | `scripts/train_face.py`, `scripts/train_wildlife.py`, `scripts/experiments/` (see [scripts/README.md](scripts/README.md)) |
| 2 | Model definitions & inference decoders | `focustiny/models.py`, `focustiny/degradations.py` (`decode_focustiny_outputs`, `decode_focustiny_pure_int_lut`) |
| 3 | Hyperparameters, QAT schedule & seeds `{42, 1024, 2025}` | `configs/hyperparameters_v1.json` (machine-readable Table I) |
| 4 | Model checkpoint & fused pure-integer `.ftbin` exporter | `scripts/export_release_checkpoints_and_preds.py`, `demo.py` (`--checkpoint` / `--export-ftbin`) |
| 5 | RepDS, RepConvBlock fusion, CWD KD, LSQ + INT16-head QAT | `focustiny/models.py` (`RepConvBlock`, `LSQFakeQuantAct`, `FakeQuantWeightInt16`), `focustiny/degradations.py` (`CleanToDegradedCWDLoss`) |
| 6 | Portable zero-FP ANSI-C11 core & **ESP32-S3 target-MCU firmware** | `c_core/pure_int_core.{h,c}`, `mcu_esp32s3/` (`focustiny_esp32s3_runner.c`, `results/esp32s3_silicon_results.json`) |
| 7 | Q8 box-area resize, Q16 ROI resize & fixed-point kernels | `ft_area_resize_q8_kernel`, `ft_bilinear_roi_q16`, `ft_conv2d_int8`, `ft_sigmoid_q15`, `ft_exp_q16`, `ft_isqrt32`, `ft_nms_int` |
| 8 | Compiler flags, scalar/SIMD build & `objdump` 0-FP audit | `Makefile` (`make all`, `make audit-zero-fp`) & `scripts/verify_pure_int_runtime.py` |
| 9 | Split manifests, 128-img PTQ calibration spec & SHA256 | `manifests/` (8 benchmark manifests + `calibration_protocol_128.json` + `class_mapping_wildlife_4cls.json` + `DATASET_SOURCES_AND_SHA256.md`) |
| 10 | Exact `INTER_AREA -> degradation` order & inference thresholds | `configs/hyperparameters_v1.json` & `focustiny/degradations.py` (`apply_deterministic_stress_v2`) |
| 11 | Automated vector figure & table reproduction | `scripts/reproduce_figures.py` (`make figures`), `scripts/experiments/aggregate_master_results.py` |
| 12 | Evaluation logs & per-image prediction `.jsonl.gz` exporter | `results/*.json`, `results/fig5_cases_v5/`, `scripts/export_release_checkpoints_and_preds.py` |
| 13 | **Target-class-filtered (Table VI) vs. class-agnostic (Sec. IV-E) ER@0.10** | `focustiny/evaluation.py` (`target_cls=0/1` vs `target_cls=None`) & `scripts/audit_wildlife_er_modes.py` (`make audit-er`) |
| 14 | Locked dependencies & host/GPU compiler metadata | `requirements.lock.txt`, `environment.yml`, `configs/runtime_env_manifest.json` |
| 15 | Fixed-point test vectors & Python-vs-ANSI-C verifier | `c_core/pure_int_vector_dump.c`, `scripts/verify_c_vs_python_vectors.py`, `test_vectors/fixed_point_test_vectors.json` (`make test-vectors`) |

---

## 3. Quick Verification (No Dataset Download Required, <10 Seconds)

You can immediately verify the **0-FP ANSI-C reference core**, **C-vs-Python fixed-point test vectors**, **class-filtered vs. class-agnostic Wildlife `ER@0.10` reconciliation**, and **vector figure generation** on any macOS/Linux host with `clang`/`gcc` and `python3` (`numpy`, `opencv-python`):

```bash
# 1. Run full C compilation, 0-FP symbol/disassembly audit, C-vs-Python test vectors, ER audit, and repo audit:
make audit

# 2. Regenerate all 6 vector figures (figures/fig1_arch.{svg,pdf} .. fig6_runtime.{svg,pdf}) from results/results_v6_master.json:
make figures

# 3. Single-image optical stress (r=5 bokeh + -2 EV low-light) + RepConv fusion + pure-integer LUT & SRAM arena demo:
python3 demo.py --mode face --variant L --out build/demo_grid.png
#    (With a trained checkpoint: python3 demo.py --image photo.jpg --checkpoint focusface_l_lsq16.pt --out demo_pred.png)
```

Or click **[Open in Colab](https://colab.research.google.com/github/zenkit-labs/focustiny/blob/main/notebooks/FocusTiny_Quickstart_Colab.ipynb)** (`notebooks/FocusTiny_Quickstart_Colab.ipynb`) to run the 0-FP GCC disassembly check, C-vs-Python fixed-point vector verification, SRAM ping-pong arena audit, and synthetic optical degradation + decoder walkthrough directly in your browser in under 30 seconds (no GPU or dataset download required).

> **Note on Pretrained Weights:** No large binary checkpoints or licensed dataset derivatives are tracked in Git. All reported `.pt` checkpoints, pure-integer `.ftbin` weight bundles, and per-image `.jsonl.gz` prediction dumps are reproduced deterministically from official upstream datasets using the commands in Section 4 (`scripts/export_release_checkpoints_and_preds.py --smoke-export-init` also exports fused `.ftbin` layout bundles on CPU without dataset downloads).

### Auditing Target-Class-Filtered vs. Class-Agnostic Wildlife `ER@0.10`

Table VI evaluates overall CUB-200 (`N=5,623`) and AP-10K (`N=977`) eye localization under **target-class-filtered matching** (`cls == 0` bird on CUB-200; `cls == 1` mammal on AP-10K), whereas Section IV-E's bilateral/unilateral visibility split evaluates **class-agnostic box matching** (`target_cls=None`) over the identical denominators (`5,623 = 244 + 5,379`; `977 = 705 + 272`) to isolate geometric eye-slot localization from species-label confusions:

```bash
# 1. Run algebraic unit test + 3-seed JSON audit:
python3 scripts/audit_wildlife_er_modes.py

# 2. Audit raw per-image prediction dumps (.jsonl.gz exported via scripts/export_release_checkpoints_and_preds.py) under BOTH rules side-by-side:
python3 scripts/audit_wildlife_er_modes.py --preds-jsonl release_artifacts/preds_focusanimal_l_lsq16_s42_cub200_5623.jsonl.gz --target-cls 0
```

---

## 4. Dataset Preparation & Full Training Reproduction

No licensed dataset images are stored in this repository. Download all official archives, verify SHA256 checksums, and export the deterministic 128-image PTQ calibration lists via:

```bash
pip install -r requirements.lock.txt
python3 scripts/download_datasets.py   --data-dir ./data   --write-sha256 manifests/SHA256SUMS.local.txt   --export-calib-lists
```

Then run training, 3-seed sweeps, and release checkpoint + per-image prediction export:

```bash
export FOCUSTINY_DATA_DIR=./data

# Face & 300W suite (FocusFace-S/M/L, Clean Teacher, Matched-YuNet, ablations):
python3 scripts/train_face.py
python3 scripts/experiments/train_focusface_l.py

# Wildlife & CUB-200 / AP-10K suite (FocusAnimal-M/L, Matched-FastestDet):
python3 scripts/train_wildlife.py

# Multi-seed closure, size-unfiltered score-floor sensitivity, and 3-seed visibility split:
python3 scripts/experiments/run_multiseed_tier2.py
python3 scripts/experiments/run_unfiltered_and_teacher_audit.py
python3 scripts/experiments/run_visibility_and_blur2_sweep.py
python3 scripts/experiments/run_v6_closure_sweep.py

# Export trained .pt + pure-integer .ftbin C bundles + per-image .jsonl.gz prediction logs:
python3 scripts/export_release_checkpoints_and_preds.py --data-dir ./data --out-dir ./release_artifacts
```

---

## 5. Citation

```bibtex
@article{zheng2026focustiny,
  title   = {FocusTiny: Synthetic-Degradation-Aware, Pure-Integer Subject and Eye Detection Under Bounded SRAM},
  author  = {Zheng, Zhichen and Wang, Weiyang},
  year    = {2026},
  note    = {Zenkit Labs. Code and manifests: https://github.com/zenkit-labs/focustiny}
}
```

## 6. License & Commercial Inquiries

FocusTiny (code, pure-integer ANSI-C runtime, ESP32-S3 PIE SIMD runner, fixed-point test vectors, and split manifests) is released strictly for academic and non-commercial research use under the **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](LICENSE)**.

For commercial licensing or closed-source embedded firmware integration, please contact **Zenkit Labs** (`zhichen@zenkit.ai`). Benchmark datasets remain subject to their respective upstream academic licenses; see [manifests/DATASET_SOURCES_AND_SHA256.md](manifests/DATASET_SOURCES_AND_SHA256.md).
