# FocusTiny Scripts Guide

This directory separates **primary user/reviewer entry points** (`scripts/`) from **multi-seed paper sweep & aggregation scripts** (`scripts/experiments/`).

## 1. Primary Entry Points (`scripts/`)

| Script | Purpose | Requires Dataset? |
|---|---|---|
| `verify_pure_int_runtime.py` | Compiles `c_core/pure_int_core.c` (`-DFOCUSTINY_STRICT_NO_FLOAT`), runs `nm` + `objdump` 0-FP audit, computes exact ping-pong SRAM bounds, and runs scalar/SIMD latency benchmarks. | No |
| `verify_c_vs_python_vectors.py` | Verifies bit-exact agreement between `c_core/pure_int_core.c` and Python fixed-point operators (`test_vectors/fixed_point_test_vectors.json`). | No |
| `audit_wildlife_er_modes.py` | Reconciles target-class-filtered (Table VI) vs. class-agnostic (Sec. IV-E) wildlife `ER@0.10` rules on both summary JSONs and raw `.jsonl.gz` prediction dumps. | No |
| `reproduce_figures.py` | Regenerates all 6 vector figures (`figures/fig1_arch.{svg,pdf}` .. `fig6_runtime.{svg,pdf}`) from `results/results_v6_master.json`. | No |
| `verify_repo_cleanliness.py` | Runs the repository hygiene, manifest, and zero-FP integrity audit (`make audit`). | No |
| `download_datasets.py` | Downloads official benchmark archives, verifies SHA-256 checksums, and exports deterministic 128-image PTQ calibration lists. | Yes |
| `train_face.py` | Main Face & Eye training, CWD distillation, LSQ+INT16 QAT, and WIDER FACE + 300W evaluation suite. | Yes |
| `train_wildlife.py` | Main Wildlife 4-class + CUB-200 / AP-10K eye training, QAT, and evaluation suite. | Yes |
| `export_release_checkpoints_and_preds.py` | Exports fused `.pt` checkpoints, pure-integer `.ftbin` weight bundles (`--smoke-export-init` works without GPU/datasets), and per-image `.jsonl.gz` predictions. | Optional (`--smoke-export-init` = No) |

## 2. Multi-Seed & Paper Closure Sweeps (`scripts/experiments/`)

These scripts reproduce the full 3-seed `{42, 1024, 2025}` statistical sweeps, ablations, size-unfiltered score-floor audits, visibility splits, and master JSON aggregation reported in Tables I–VII of the paper:

- `experiments/train_focusface_l.py` — `FocusFace-L` no-CWD seed-42 training & quantization sweep.
- `experiments/run_multiseed_tier2.py` — Exports all 8 benchmark manifests and runs 3-seed `FocusFace-L` / `FocusAnimal-L` + CWD toggle.
- `experiments/run_unfiltered_and_teacher_audit.py` — Size-unfiltered WIDER FACE Val audit, 224.33M Clean Teacher stress audit, and per-source wildlife breakdown.
- `experiments/run_visibility_and_blur2_sweep.py` — Multi-seed matched baselines (`Matched-YuNet`, `Matched-FastestDet`), WIDER `blur=2` multi-threshold sweep, and bilateral/unilateral eye visibility split.
- `experiments/run_v6_closure_sweep.py` — Unified `WIDER_train`-calibrated SCRFD-500M INT8 audit, score-floor sensitivity `{0.01, 0.05, 0.10, 0.20}`, and exact 50-epoch 3-seed `Matched-FastestDet` + visibility split closure.
- `experiments/aggregate_master_results.py` — Aggregates all JSON experiment logs into `results/results_v6_master.json`.
