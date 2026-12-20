#!/opt/homebrew/bin/python3.11
"""Aggregate V2 + V3 + V4 + V5 + V6 Closure into single-source-of-truth results_v6_master.json."""
import json
from pathlib import Path
import numpy as np

R  = Path(__file__).resolve().parent.parent / "results"
F  = json.loads((R / "results_face_v2.json").read_text())
A  = json.loads((R / "results_animal_v2.json").read_text())
S3 = json.loads((R / "results_tier2_supplement.json").read_text())
S4 = json.loads((R / "results_v4_supplement.json").read_text())
S5 = json.loads((R / "results_v5_supplement.json").read_text())
S6 = json.loads((R / "results_v6_closure.json").read_text())
M3 = json.loads((R / "results_v3_master.json").read_text())


def stats(vals, digits=2):
    arr = np.array(vals, dtype=float)
    return {
        "mean": round(float(arr.mean()), digits),
        "std": round(float(arr.std(ddof=1)), digits) if len(arr) > 1 else 0.0,
        "vals": [round(float(x), max(digits, 3)) for x in arr],
    }


def agg_face(runs, prec):
    sub = [r[prec] for r in runs]
    out = {
        "clean_ap50": stats([x["wider_clean"]["ap50"] for x in sub]),
        "clean_ap50_95": stats([x["wider_clean"]["ap50_95"] for x in sub]),
        "bokeh_r3": stats([x["wider_bokeh"]["ap50"] for x in sub]),
        "log_gamma": stats([x["wider_log_gamma"]["ap50"] for x in sub]),
        "motion_k7": stats([x["wider_motion"]["ap50"] for x in sub]),
        "lowlight_pg": stats([x["wider_lowlight_pg"]["ap50"] for x in sub]),
        "real_blur2_hits": stats([x["wider_real_blur2_recall"]["hits"] for x in sub]),
        "real_blur2_pct": stats([x["wider_real_blur2_recall"]["recall_pct"] for x in sub]),
        "300w_nme_diag": stats([x["300w_human_clean"]["nme_diag_pct"] for x in sub]),
        "300w_nme_iod": stats([x["300w_human_clean"]["nme_iod_pct"] for x in sub]),
        "300w_det_rec": stats([x["300w_human_clean"]["det_recall_pct"] for x in sub]),
        "300w_eye_rec10": stats([x["300w_human_clean"]["eye_recall_10_pct"] for x in sub]),
        "300w_n_eval": stats([x["300w_human_clean"]["n_evaluated"] for x in sub], digits=1),
        "fppi_clean": stats([x["fppi_clean"]["fppi"] for x in sub], digits=3),
        "roi_nom_clean_rec": stats([x["roi_nom_clean"]["det_recall_pct"] for x in sub]),
        "roi_nom_bokeh_rec": stats([x["roi_nom_bokeh"]["det_recall_pct"] for x in sub]),
        "roi_nom_bokeh_nme": stats([x["roi_nom_bokeh"]["nme_diag_pct"] for x in sub]),
        "roi_drift_clean_rec": stats([x["roi_drift_clean"]["det_recall_pct"] for x in sub]),
        "roi_drift_bokeh_rec": stats([x["roi_drift_bokeh"]["det_recall_pct"] for x in sub]),
        "roi_empty_fppi": stats([x["roi_empty_neg"]["fppi"] for x in sub], digits=3),
    }
    if all("defocus_sweep_ap50" in x for x in sub):
        out["defocus_sweep"] = {
            k: stats([x["defocus_sweep_ap50"][k] for x in sub])
            for k in ("r0", "r2", "r3", "r5", "r7")
        }
    if all("pure_int_lut_delta_ap50" in x for x in sub):
        out["pure_int_delta_ap50"] = stats([x["pure_int_lut_delta_ap50"] for x in sub], digits=3)
        out["pure_int_delta_iod"] = stats([x["pure_int_lut_delta_nme_iod"] for x in sub], digits=3)
    return out


def agg_animal(runs, prec):
    sub = [r[prec] for r in runs]
    out = {
        "clean_map50": stats([x["det4_clean"]["mAP50"] for x in sub]),
        "clean_map50_95": stats([x["det4_clean"]["mAP50_95"] for x in sub]),
        "bokeh_r3": stats([x["det4_bokeh"]["mAP50"] for x in sub]),
        "log_gamma": stats([x["det4_log_gamma"]["mAP50"] for x in sub]),
        "motion_k7": stats([x["det4_motion"]["mAP50"] for x in sub]),
        "lowlight_pg": stats([x["det4_lowlight_pg"]["mAP50"] for x in sub]),
        "cub_nme": stats([x["cub200_human_full_clean"]["nme_diag_pct"] for x in sub]),
        "cub_rec10": stats([x["cub200_human_full_clean"]["eye_recall_10_pct"] for x in sub]),
        "cub_det_rec": stats([x["cub200_human_full_clean"]["det_recall_pct"] for x in sub]),
        "cub_roi_nme": stats([x["cub200_human_roi_clean"]["nme_diag_pct"] for x in sub]),
        "ap10k_nme": stats([x["ap10k_human_full_clean"]["nme_diag_pct"] for x in sub]),
        "ap10k_rec10": stats([x["ap10k_human_full_clean"]["eye_recall_10_pct"] for x in sub]),
        "ap10k_det_rec": stats([x["ap10k_human_full_clean"]["det_recall_pct"] for x in sub]),
        "ap10k_roi_nme": stats([x["ap10k_human_roi_clean"]["nme_diag_pct"] for x in sub]),
        "fppi_clean": stats([x["fppi_clean"]["fppi"] for x in sub], digits=3),
        "per_class_clean": {
            c: stats([x["det4_clean"]["per_class"][c]["ap50"] for x in sub])
            for c in ("bird", "mammal", "vehicle", "person")
        },
        "per_class_clean_95": {
            c: stats([x["det4_clean"]["per_class"][c]["ap50_95"] for x in sub])
            for c in ("bird", "mammal", "vehicle", "person")
        },
    }
    return out


def agg_eye_vis_3seed(splits):
    """Aggregate bilateral vs unilateral eye visibility split across 3 seeds."""
    out = {}
    for dk in ("cub200_test", "ap10k_val"):
        bi_list = [s[dk]["bilateral_two_eyes"] for s in splits]
        un_list = [s[dk]["unilateral_single_eye"] for s in splits]
        out[dk] = {
            "bilateral_two_eyes": {
                "n_total": bi_list[0]["n_total"],
                "det_recall_pct": stats([b["det_recall_pct"] for b in bi_list]),
                "nme_diag_pct": stats([b["nme_diag_pct"] for b in bi_list]),
                "eye_recall_10_pct": stats([b["eye_recall_10_pct"] for b in bi_list]),
            },
            "unilateral_single_eye": {
                "n_total": un_list[0]["n_total"],
                "det_recall_pct": stats([u["det_recall_pct"] for u in un_list]),
                "nme_diag_closest_pct": stats([u["nme_diag_closest_pct"] for u in un_list]),
                "eye_recall_10_closest_pct": stats([u["eye_recall_10_closest_pct"] for u in un_list]),
                "nme_diag_strict_slot_pct": stats([u["nme_diag_strict_slot_pct"] for u in un_list]),
                "eye_recall_10_strict_slot_pct": stats([u["eye_recall_10_strict_slot_pct"] for u in un_list]),
            },
        }
    return out


# Face 3-seed groups (seeds 42, 1024, 2025)
fl_nocwd_runs = [F["focusface_l_v2"], S3["focusface_l_seed1024"], S3["focusface_l_seed2025"]]
fl_cwd_runs   = [S3["focusface_l_with_cwd_seed42"], S4["focusface_l_cwd_seed1024"], S4["focusface_l_cwd_seed2025"]]
fm_runs       = [F["focusface_m_v2_seeds"][f"seed_{s}"] for s in (42, 1024, 2025)]
fm_lsq_runs   = [F["focusface_m_v2_seeds"]["seed_42"], S5["focusface_m_cwd_lsq_seed1024"], S5["focusface_m_cwd_lsq_seed2025"]]
fs_runs       = [F["focusface_s_v2"], S5["focusface_s_cwd_seed1024"], S5["focusface_s_cwd_seed2025"]]
myn_runs      = [F["matched_yunet_v2"], S5["matched_yunet_seed1024"], S5["matched_yunet_seed2025"]]

# Animal 3-seed groups — BOTH FocusAnimal-L AND Matched-FastestDet at EXACT 50 EPOCHS!
fa_runs  = [A["focusanimal_l_v2"], S3["focusanimal_l_seed1024"], S3["focusanimal_l_seed2025"]]
mfd_50ep_runs = [
    S6["matched_fastestdet_50ep_seed42"],
    S6["matched_fastestdet_50ep_seed1024"],
    S6["matched_fastestdet_50ep_seed2025"],
]

# FULL 3-seed size-unfiltered WIDER Val for FocusFace-L-CWD (seeds 42, 1024, 2025)
fl_cwd_unfilt_sources = [
    S5["focusface_l_cwd_seed42_v5"],
    S4["focusface_l_cwd_seed1024"],
    S4["focusface_l_cwd_seed2025"],
]
fl_cwd_unfilt_3seed = {}
for prec_k in ("unfiltered_wider_ptq", "unfiltered_wider_lsq"):
    fl_cwd_unfilt_3seed[prec_k] = {}
    for m in ("clean_unfiltered", "clean_ge10px", "bokeh_unfiltered", "bokeh_ge10px", "lowlight_pg_unfiltered", "lowlight_pg_ge10px"):
        fl_cwd_unfilt_3seed[prec_k][m] = {
            "ap50": stats([src[prec_k][m]["ap50"] for src in fl_cwd_unfilt_sources]),
            "ap50_95": stats([src[prec_k][m]["ap50_95"] for src in fl_cwd_unfilt_sources]),
        }

# Matched-YuNet size-unfiltered WIDER (2-seed {1024, 2025})
myn_unfilt_2seed = {}
for m in ("clean_unfiltered", "clean_ge10px", "bokeh_unfiltered", "bokeh_ge10px", "lowlight_pg_unfiltered", "lowlight_pg_ge10px"):
    myn_unfilt_2seed[m] = {
        "ap50": stats([S5[f"matched_yunet_seed{s}"]["unfiltered_wider_ptq"][m]["ap50"] for s in (1024, 2025)]),
        "ap50_95": stats([S5[f"matched_yunet_seed{s}"]["unfiltered_wider_ptq"][m]["ap50_95"] for s in (1024, 2025)]),
    }

# ONE SINGLE UNIFIED WIDER_train-calibrated SCRFD-500M INT8 PTQ checkpoint across Table II, Table III & Figs!
u_scrfd = S6["unified_scrfd_and_floors"]
scrfd_i8_unified_t2 = u_scrfd["scrfd_500m_int8_traincal_table2"]

# Score-floor sensitivity {0.01, 0.05, 0.10, 0.20} on size-unfiltered WIDER Val (38,726 faces)
score_floor_sensitivity = {
    "yunet_2023_fp32":          u_scrfd["yunet_2023_fp32_score_floors"],
    "scrfd_500m_fp32":          u_scrfd["scrfd_500m_fp32_score_floors"],
    "scrfd_500m_int8_traincal": u_scrfd["scrfd_500m_int8_traincal_score_floors"],
    "focusface_l_cwd_lsq_s42":  S6["focusface_l_cwd_s42_score_floors"]["score_floors"],
}

# Multi-threshold blur=2 curves (using unified WIDER_train-calibrated SCRFD INT8!)
blur2_curves = {
    "yunet_2023_fp32":       S5["baselines_unfiltered_and_blur2"]["yunet_2023_blur2_curve"],
    "scrfd_500m_fp32":       S5["baselines_unfiltered_and_blur2"]["scrfd_500m_fp32_blur2_curve"],
    "scrfd_500m_int8":       scrfd_i8_unified_t2["blur2_curve"],
    "matched_yunet_s1024":   S5["matched_yunet_seed1024"]["blur2_curve_ptq"],
    "matched_yunet_s2025":   S5["matched_yunet_seed2025"]["blur2_curve_ptq"],
    "focusface_l_cwd_lsq42": S5["focusface_l_cwd_seed42_v5"]["blur2_curve_lsq"],
    "focusface_l_cwd_ptq42": S5["focusface_l_cwd_seed42_v5"]["blur2_curve_ptq"],
}

# FULL 3-SEED {42, 1024, 2025} Wildlife bilateral vs unilateral eye visibility split on BOTH models!
fa_vis_3seed_list = [
    S5["focusanimal_l_eye_vis_split_s42"],
    S6["focusanimal_l_eye_vis_split_s1024"],
    S6["focusanimal_l_eye_vis_split_s2025"],
]
mfd_vis_3seed_list = [
    S6["matched_fastestdet_50ep_seed42"]["eye_vis_split_ptq"],
    S6["matched_fastestdet_50ep_seed1024"]["eye_vis_split_ptq"],
    S6["matched_fastestdet_50ep_seed2025"]["eye_vis_split_ptq"],
]
eye_vis_split_3seed = {
    "focusanimal_l_lsq_3seed":       agg_eye_vis_3seed(fa_vis_3seed_list),
    "matched_fastestdet_50ep_3seed": agg_eye_vis_3seed(mfd_vis_3seed_list),
}

unfilt_baselines = dict(S4["unfiltered_baselines"])
unfilt_baselines["scrfd_500m_int8_traincal_floor010"] = {
    "clean_unfiltered":       {"ap50": u_scrfd["scrfd_500m_int8_traincal_score_floors"]["clean"]["floor_0.10"]},
    "bokeh_unfiltered":       {"ap50": u_scrfd["scrfd_500m_int8_traincal_score_floors"]["bokeh"]["floor_0.10"]},
    "lowlight_pg_unfiltered": {"ap50": u_scrfd["scrfd_500m_int8_traincal_score_floors"]["lowlight_pg"]["floor_0.10"]},
}
unfilt_baselines["scrfd_500m_int8"] = S5["baselines_unfiltered_and_blur2"]["scrfd_500m_int8_unfiltered"]

master = {
    "focusface_s_cwd_3seed":          {p: agg_face(fs_runs, p)       for p in ("int8_ptq", "lsq_int16head_qat")},
    "focusface_m_3seed_ptq":          agg_face(fm_runs, "int8_ptq"),
    "focusface_m_cwd_3seed_lsq":      agg_face(fm_lsq_runs, "lsq_int16head_qat"),
    "focusface_l_nocwd_3seed":        {p: agg_face(fl_nocwd_runs, p) for p in ("fp32", "int8_ptq", "lsq_int16head_qat")},
    "focusface_l_cwd_3seed":          {p: agg_face(fl_cwd_runs, p)   for p in ("fp32", "int8_ptq", "lsq_int16head_qat")},
    "matched_yunet_3seed":            {p: agg_face(myn_runs, p)      for p in ("fp32", "int8_ptq")},
    "scrfd_500m_int8_unified":        scrfd_i8_unified_t2,
    "focusanimal_l_3seed":            {p: agg_animal(fa_runs, p)       for p in ("fp32", "int8_ptq", "lsq_int16head_qat")},
    "matched_fastestdet_50ep_3seed":  {p: agg_animal(mfd_50ep_runs, p) for p in ("fp32", "int8_ptq")},
    "teacher_full_eval":              S4["teacher_full_eval"],
    "wider_unfiltered_meta":          S4["wider_unfiltered_meta"],
    "unfiltered_baselines":           unfilt_baselines,
    "score_floor_sensitivity":        score_floor_sensitivity,
    "focusface_l_cwd_unfilt_3seed":   fl_cwd_unfilt_3seed,
    "matched_yunet_unfilt_2seed":     myn_unfilt_2seed,
    "blur2_multi_threshold_curves":   blur2_curves,
    "animal_per_source":              S4["animal_per_source_breakdown"],
    "animal_eye_visibility_3seed":    eye_vis_split_3seed,
    "fig5_pack_meta":                 S5["focusface_l_cwd_seed42_v5"].get("fig5_pack", {}),
    "manifest_summary":               M3["manifest_summary"],
}

(R / "results_v6_master.json").write_text(json.dumps(master, indent=2))


def pm(d):
    return f"{d['mean']:.2f}±{d['std']:.2f}"


print("=== [1] Unified WIDER_train-Calibrated SCRFD-500M INT8 PTQ (Table II & III Single Checkpoint!) ===")
u = master["scrfd_500m_int8_unified"]
print(f"  Table II: Cln={u['wider_clean']['ap50']} ({u['wider_clean']['ap50_95']}) | Bok={u['wider_bokeh']['ap50']} | Log={u['wider_log_gamma']['ap50']} | Mot={u['wider_motion']['ap50']} | Low={u['wider_lowlight_pg']['ap50']} | blur2={u['wider_real_blur2_recall']['hits']}/22 | 300W={u['300w_human_clean']['nme_diag_pct']}% (det={u['300w_human_clean']['det_recall_pct']}%, er10={u['300w_human_clean']['eye_recall_10_pct']}%) | FPPI={u['fppi_clean']['fppi']:.3f}")

print("\n=== [2] Size-Unfiltered WIDER Val (38,726 faces) Score-Floor Sensitivity {0.01, 0.05, 0.10, 0.20} ===")
for mk, mv in score_floor_sensitivity.items():
    print(f"  [{mk}]")
    for mode in ("clean", "bokeh", "lowlight_pg"):
        print(f"    {mode:11s}: " + " | ".join(f"{fl}={v:.2f}" for fl, v in mv[mode].items()))

print("\n=== [3] EXACT 50-EPOCH Matched-FastestDet (FULL 3-seed) vs FocusAnimal-L (50-ep, FULL 3-seed) ===")
for name, grp, p in [
    ("Matched-FastestDet 50ep (I8)", master["matched_fastestdet_50ep_3seed"], "int8_ptq"),
    ("FocusAnimal-L 50ep (LSQ16)  ", master["focusanimal_l_3seed"], "lsq_int16head_qat"),
]:
    d = grp[p]
    print(f"  {name}: Cln={pm(d['clean_map50'])} ({pm(d['clean_map50_95'])}) | Bok={pm(d['bokeh_r3'])} | Log={pm(d['log_gamma'])} | Mot={pm(d['motion_k7'])} | Low={pm(d['lowlight_pg'])} | CUB={pm(d['cub_nme'])}% (ER10={pm(d['cub_rec10'])}%) | AP10K={pm(d['ap10k_nme'])}% (ER10={pm(d['ap10k_rec10'])}%) | FPPI={d['fppi_clean']['mean']:.3f}±{d['fppi_clean']['std']:.3f}")

print("\n=== [4] FULL 3-SEED Wildlife Eye Visibility Split (Bilateral vs Unilateral) ===")
for mk, mv in eye_vis_split_3seed.items():
    print(f"  [{mk}]")
    for dk in ("cub200_test", "ap10k_val"):
        bi = mv[dk]["bilateral_two_eyes"]
        un = mv[dk]["unilateral_single_eye"]
        print(f"    {dk:11s} | Bilateral(n={bi['n_total']}): det={pm(bi['det_recall_pct'])}%, NME={pm(bi['nme_diag_pct'])}%, ER10={pm(bi['eye_recall_10_pct'])}% | Unilateral(n={un['n_total']}): det={pm(un['det_recall_pct'])}%, closest={pm(un['nme_diag_closest_pct'])}% (ER10={pm(un['eye_recall_10_closest_pct'])}%), strict={pm(un['nme_diag_strict_slot_pct'])}% (ER10={pm(un['eye_recall_10_strict_slot_pct'])}%)")
