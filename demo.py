#!/usr/bin/env python3
"""
FocusTiny — Single-Image Inference, Optical Degradation & Pure-Integer Verification Demo.

Examples:
  # 1. Zero-download quick verification (RepConv fusion proof + SRAM arena + 3-panel stress grid):
  python3 demo.py --mode face --variant L --out build/demo_grid.png

  # 2. Run live pure-integer LUT inference with a trained checkpoint (.pt):
  python3 demo.py --image path/to/photo.jpg --mode face --variant L --checkpoint focusface_l_lsq16.pt --out build/demo_pred.png

  # 3. Export a fused pure-integer .ftbin C weight bundle alongside the visual grid:
  python3 demo.py --mode face --variant L --checkpoint focusface_l_lsq16.pt --export-ftbin build/focusface_l.ftbin
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from focustiny.degradations import (
        apply_disk_psf_blur,
        apply_poisson_gaussian_sensor_noise,
        apply_ycbcr_420_subsampling,
        decode_focustiny_outputs,
        decode_focustiny_pure_int_lut,
    )
    _HAS_TORCH_DEPS = True
except ImportError:
    _HAS_TORCH_DEPS = False

    def apply_disk_psf_blur(img: np.ndarray, r: int) -> np.ndarray:
        if r <= 0:
            return img
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        kernel = ((xx * xx + yy * yy) <= (r * r + 0.5)).astype(np.float32)
        kernel /= kernel.sum()
        return cv2.filter2D(img, -1, kernel)

    def apply_ycbcr_420_subsampling(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h < 4 or w < 4:
            return img
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        cw, ch = max(2, w // 2), max(2, h // 2)
        cr_up = cv2.resize(cv2.resize(cr_ch, (cw, ch), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        cb_up = cv2.resize(cv2.resize(cb_ch, (cw, ch), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(cv2.merge([y_ch, cr_up, cb_up]), cv2.COLOR_YCrCb2BGR)

    def apply_poisson_gaussian_sensor_noise(img: np.ndarray, exposure_gain: float = 1.0, shot_peak: float = 45.0,
                                            read_sigma: float = 0.015, rng=None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        x_srgb = img.astype(np.float32) * (1.0 / 255.0)
        x_lin = np.power(np.clip(x_srgb, 0.0, 1.0), 2.2) * float(exposure_gain)
        std_tot = np.sqrt(np.clip(x_lin, 0.0, 1.0) * (1.0 / float(shot_peak)) + float(read_sigma) ** 2)
        noisy_lin = np.clip(x_lin + rng.standard_normal(size=x_lin.shape, dtype=np.float32) * std_tot, 0.0, 1.0)
        return np.clip(np.power(noisy_lin, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)

ANIMAL_CLASSES = ("bird", "mammal", "vehicle", "person")

# Exact static ping-pong working arena specs (binary KiB, 1-core under ISP streaming)
MODEL_SPECS = {
    ("face", "S"):   dict(in_w=128, in_h=96,  act_kib=72.0,  arena_1c_kib=77.5,  arena_2c_kib=85.5,  flash_kib=71.3),
    ("face", "M"):   dict(in_w=128, in_h=96,  act_kib=84.0,  arena_1c_kib=89.5,  arena_2c_kib=97.9,  flash_kib=95.5),
    ("face", "L"):   dict(in_w=128, in_h=96,  act_kib=84.0,  arena_1c_kib=89.5,  arena_2c_kib=98.6,  flash_kib=137.9),
    ("animal", "M"): dict(in_w=160, in_h=128, act_kib=120.0, arena_1c_kib=125.5, arena_2c_kib=134.3, flash_kib=103.0),
    ("animal", "L"): dict(in_w=160, in_h=128, act_kib=120.0, arena_1c_kib=125.5, arena_2c_kib=152.4, flash_kib=139.2),
}


def apply_custom_stress(im_bgr: np.ndarray, mode: str, bokeh_r: int, lowlight_ev: float, seed: int) -> np.ndarray:
    """Apply FocusTiny's deterministic optical/sensor degradation after INTER_AREA downsampling."""
    if mode == "clean":
        return im_bgr.copy()
    if mode == "bokeh":
        return apply_disk_psf_blur(im_bgr, max(0, int(bokeh_r)))
    if mode == "lowlight":
        rng = np.random.default_rng(int(seed) + 1337)
        gain = float(2.0 ** float(lowlight_ev))
        noisy = apply_poisson_gaussian_sensor_noise(
            im_bgr, exposure_gain=gain, shot_peak=32.0, read_sigma=0.022, rng=rng
        )
        return apply_ycbcr_420_subsampling(noisy)
    return im_bgr.copy()


def _draw_dashed_rect(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2, dash: int = 8) -> None:
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness, cv2.LINE_AA)


def draw_detections(
    vis_bgr: np.ndarray,
    dets: list[dict],
    in_w: int,
    in_h: int,
    is_animal: bool,
    gt_box: list[float] | None = None,
    gt_eyes: list[list[float]] | None = None,
    baseline_pred: dict | None = None,
) -> np.ndarray:
    out = vis_bgr.copy()
    vh, vw = out.shape[:2]
    sx = vw / float(in_w)
    sy = vh / float(in_h)

    if gt_box is not None:
        gx1, gy1, gx2, gy2 = [int(round(v)) for v in (gt_box[0] * sx, gt_box[1] * sy, gt_box[2] * sx, gt_box[3] * sy)]
        _draw_dashed_rect(out, (gx1, gy1), (gx2, gy2), (0, 215, 255), thickness=1, dash=6)
    if gt_eyes is not None:
        for ex, ey in gt_eyes:
            cv2.drawMarker(
                out, (int(round(ex * sx)), int(round(ey * sy))),
                (0, 215, 255), markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2, line_type=cv2.LINE_AA,
            )

    if baseline_pred is not None and baseline_pred.get("box") is not None:
        bx1, by1, bx2, by2 = baseline_pred["box"]
        _draw_dashed_rect(
            out,
            (int(round(bx1 * sx)), int(round(by1 * sy))),
            (int(round(bx2 * sx)), int(round(by2 * sy))),
            (60, 60, 240), thickness=2, dash=7,
        )
        for ex, ey in baseline_pred.get("eyes", []):
            cv2.circle(out, (int(round(ex * sx)), int(round(ey * sy))), 3, (60, 60, 240), -1, cv2.LINE_AA)

    for d in dets:
        x1, y1, x2, y2 = d["box"]
        p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
        p2 = (int(round(x2 * sx)), int(round(y2 * sy)))
        cv2.rectangle(out, p1, p2, (60, 235, 90), 2, cv2.LINE_AA)
        cls_id = int(d.get("cls", 0))
        lbl = ANIMAL_CLASSES[cls_id] if (is_animal and 0 <= cls_id < len(ANIMAL_CLASSES)) else "face"
        tag = f"{lbl} {d['score']:.2f}"
        if "nme_diag_pct" in d:
            tag += f" | NME {d['nme_diag_pct']:.1f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 6, p1[1] - 4)
        cv2.rectangle(out, (p1[0], ty - th - 5), (p1[0] + tw + 6, ty + 2), (24, 34, 24), -1)
        cv2.putText(out, tag, (p1[0] + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 255, 140), 1, cv2.LINE_AA)
        for idx, (ex, ey) in enumerate(d.get("eyes", [])):
            col = (255, 220, 40) if idx == 0 else (255, 140, 40)
            cv2.circle(out, (int(round(ex * sx)), int(round(ey * sy))), 4, col, -1, cv2.LINE_AA)
            cv2.circle(out, (int(round(ex * sx)), int(round(ey * sy))), 4, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def make_panel(img_bgr: np.ndarray, title: str, subtitle: str, panel_w: int, panel_h: int) -> np.ndarray:
    resized = cv2.resize(img_bgr, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC)
    hdr_h = 46
    canvas = np.full((panel_h + hdr_h, panel_w, 3), 24, dtype=np.uint8)
    canvas[hdr_h:, :] = resized
    cv2.putText(canvas, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 210, 255), 1, cv2.LINE_AA)
    return canvas


def load_model_and_verify(mode: str, variant: str, checkpoint: Path | None, in_h: int, in_w: int, export_ftbin: Path | None):
    import torch
    from focustiny.models import (
        FocusFace,
        FocusAnimal,
        count_macs_and_params,
        deploy_and_enable_qat,
        export_fused_int8_c_bundle,
    )

    is_animal = (mode == "animal")
    mdl = FocusAnimal(variant=variant) if is_animal else FocusFace(variant=variant)
    mdl.eval()

    macs, params_raw = count_macs_and_params(mdl, in_h, in_w)
    rep_drift = None

    if checkpoint is not None:
        try:
            sd = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        except TypeError:
            sd = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        is_deployed = any("reparam_conv" in k for k in sd.keys())
        if is_deployed:
            use_lsq = any("lsq_scale" in k for k in sd.keys())
            deploy_and_enable_qat(mdl, enable_qat=False, use_lsq=use_lsq, reg_head_bits=16)
            mdl.load_state_dict(sd, strict=False)
            mdl.eval()
            fused = mdl
        else:
            mdl.load_state_dict(sd, strict=True)
            mdl.eval()
            x_probe = torch.rand(1, 3, in_h, in_w)
            with torch.no_grad():
                y_raw = mdl(x_probe)
            fused = copy.deepcopy(mdl)
            deploy_and_enable_qat(fused, enable_qat=False, use_lsq=False, reg_head_bits=16)
            fused.eval()
            with torch.no_grad():
                y_fused = fused(x_probe)
            rep_drift = max(float((a - b).abs().max().item()) for a, b in zip(y_raw, y_fused))
    else:
        x_probe = torch.rand(1, 3, in_h, in_w)
        with torch.no_grad():
            y_raw = mdl(x_probe)
        fused = copy.deepcopy(mdl)
        deploy_and_enable_qat(fused, enable_qat=False, use_lsq=False, reg_head_bits=16)
        fused.eval()
        with torch.no_grad():
            y_fused = fused(x_probe)
        rep_drift = max(float((a - b).abs().max().item()) for a, b in zip(y_raw, y_fused))

    macs_fused, params_fused = count_macs_and_params(fused, in_h, in_w)
    ftbin_info = None
    if export_ftbin is not None:
        ftbin_info = export_fused_int8_c_bundle(fused, export_ftbin)

    return fused, {
        "macs": macs_fused,
        "macs_raw": macs,
        "params_train": params_raw,
        "params_fused": params_fused,
        "rep_fusion_max_abs_err": rep_drift,
        "ftbin": ftbin_info,
    }


def main():
    ap = argparse.ArgumentParser(description="FocusTiny single-image degradation & pure-integer inference demo.")
    ap.add_argument(
        "--image",
        type=Path,
        default=REPO_ROOT / "results" / "fig5_cases_v5" / "c1_clean.png",
        help="Input image path (defaults to bundled results/fig5_cases_v5/c1_clean.png).",
    )
    ap.add_argument("--mode", choices=("face", "animal"), default="face", help="Model family (face or animal).")
    ap.add_argument("--variant", choices=("S", "M", "L"), default="L", help="Architecture tier (face: S/M/L; animal: M/L).")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional trained PyTorch .pt checkpoint for live detection.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build" / "demo_grid.png", help="Output 3-panel comparison PNG.")
    ap.add_argument("--bokeh-r", type=int, default=5, help="Synthetic disk PSF bokeh radius in model-input pixels (default: 5).")
    ap.add_argument("--lowlight-ev", type=float, default=-2.0, help="Linear exposure shift in EV for low-light panel (default: -2.0).")
    ap.add_argument("--score-thr", type=float, default=0.35, help="Detection score threshold when --checkpoint is given.")
    ap.add_argument("--iou-thr", type=float, default=0.40, help="NMS IoU threshold.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for Poisson-Gaussian sensor noise.")
    ap.add_argument("--export-ftbin", type=Path, default=None, help="Optional path to export fused pure-integer .ftbin bundle.")
    ap.add_argument("--skip-torch", action="store_true", help="Run degradation + archived-eval demo without importing PyTorch.")
    args = ap.parse_args()

    if args.mode == "animal" and args.variant == "S":
        ap.error("FocusAnimal supports variants M and L (use --variant M or --variant L).")

    spec = MODEL_SPECS[(args.mode, args.variant)]
    in_w, in_h = spec["in_w"], spec["in_h"]
    is_animal = (args.mode == "animal")

    img_path = args.image if args.image.is_absolute() else (REPO_ROOT / args.image)
    if not img_path.exists():
        sys.exit(f"[ERROR] Input image not found: {img_path}")
    src_bgr = cv2.imread(str(img_path))
    if src_bgr is None:
        sys.exit(f"[ERROR] Failed to decode image: {img_path}")

    # Exact FocusTiny paper order: INTER_AREA downsampling to network input -> optical/sensor degradation
    inp_clean = cv2.resize(src_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
    inp_bokeh = apply_custom_stress(inp_clean, "bokeh", args.bokeh_r, args.lowlight_ev, args.seed)
    inp_low   = apply_custom_stress(inp_clean, "lowlight", args.bokeh_r, args.lowlight_ev, args.seed)

    # High-resolution display versions (with matched degradation radii scaled for visual clarity when bundled c1_clean is used)
    bundled_c1 = (img_path.resolve() == (REPO_ROOT / "results" / "fig5_cases_v5" / "c1_clean.png").resolve())
    archived_cases = None
    if bundled_c1 and args.checkpoint is None and args.mode == "face":
        meta_p = REPO_ROOT / "results" / "fig5_cases_v5" / "fig5_cases_v5.json"
        if meta_p.exists():
            archived_cases = json.loads(meta_p.read_text(encoding="utf-8"))

    model_info = None
    fused_model = None
    if not args.skip_torch:
        try:
            fused_model, model_info = load_model_and_verify(
                args.mode, args.variant, args.checkpoint, in_h, in_w, args.export_ftbin
            )
        except ImportError:
            if args.checkpoint is not None:
                sys.exit("[ERROR] PyTorch is required when --checkpoint is specified.")
            print("[INFO] PyTorch not installed; running NumPy/OpenCV degradation + archived-eval preview.", flush=True)

    panel_w, panel_h = (384, 288) if not is_animal else (400, 320)
    panels = []
    panel_specs = [
        ("clean",    "1. Clean Input",                                    inp_clean, "case1_success_clean"),
        ("bokeh",    f"2. Synthetic Bokeh Defocus (r={args.bokeh_r} px)", inp_bokeh, "case1_success_bokeh5"),
        ("lowlight", f"3. Low-Light ({args.lowlight_ev:+.1f} EV PG + 4:2:0)", inp_low, "case1_success_lowlight"),
    ]

    for key, title, net_in, arch_key in panel_specs:
        if args.checkpoint is not None and fused_model is not None:
            import torch
            x = torch.from_numpy(net_in.transpose(2, 0, 1)).unsqueeze(0).float() / 255.0
            with torch.no_grad():
                outs = fused_model(x)
            dets_fp  = decode_focustiny_outputs(outs, in_w, in_h, is_animal=is_animal, score_thr=args.score_thr, iou_thr=args.iou_thr)
            dets_int = decode_focustiny_pure_int_lut(outs, in_w, in_h, is_animal=is_animal, score_thr=args.score_thr, iou_thr=args.iou_thr)
            max_sc_diff = 0.0
            if dets_fp and dets_int:
                max_sc_diff = abs(dets_fp[0]["score"] - dets_int[0]["score"])
            vis = cv2.resize(net_in, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
            vis = draw_detections(vis, dets_int, in_w, in_h, is_animal=is_animal)
            sub = f"Pure-Int LUT: {len(dets_int)} det(s) | |dScore|={max_sc_diff:.4f}"
        elif archived_cases is not None and arch_key in archived_cases and (
            (key == "clean")
            or (key == "bokeh" and args.bokeh_r == 5)
            or (key == "lowlight" and abs(args.lowlight_ev + 2.0) < 1e-6)
        ):
            c = archived_cases[arch_key]
            arch_img = REPO_ROOT / "results" / "fig5_cases_v5" / c["file"]
            vis = cv2.imread(str(arch_img)) if arch_img.exists() else cv2.resize(net_in, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC)
            ff_dets = [c["ff_pred"]] if c.get("ff_pred") is not None else []
            vis = draw_detections(
                vis, ff_dets, in_w, in_h, is_animal=False,
                gt_box=c.get("gt_box"), gt_eyes=c.get("gt_eyes"), baseline_pred=c.get("yn_pred"),
            )
            yn_txt = f"YuNet {c['yn_pred']['score']:.2f}" if c.get("yn_pred") is not None else "YuNet MISSED"
            sub = f"[Paper Eval] FocusFace-L {c['ff_pred']['score']:.2f} vs {yn_txt}"
        else:
            vis = cv2.resize(net_in, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC)
            sub = f"Input {in_w}x{in_h} (pass --checkpoint <.pt> for boxes)"

        panels.append(make_panel(vis, title, sub, panel_w, panel_h))

    gap = np.full((panels[0].shape[0], 8, 3), 16, dtype=np.uint8)
    grid = np.concatenate([panels[0], gap, panels[1], gap, panels[2]], axis=1)

    footer_h = 34
    out_canvas = np.full((grid.shape[0] + footer_h, grid.shape[1], 3), 18, dtype=np.uint8)
    out_canvas[:grid.shape[0], :] = grid
    model_tag = f"Focus{'Animal' if is_animal else 'Face'}-{args.variant}"
    if args.checkpoint is not None:
        foot = f"{model_tag} ({in_w}x{in_h}, 1C SRAM={spec['arena_1c_kib']:.1f} KiB, Flash={spec['flash_kib']:.1f} KiB) | Live Pure-Int LUT Inference: {args.checkpoint.name}"
    elif archived_cases is not None:
        foot = f"{model_tag} ({in_w}x{in_h}, 1C SRAM={spec['arena_1c_kib']:.1f} KiB) | Green: FocusFace-L, Red dashed: YuNet-2023, Gold: 300W Human GT [Archived Paper Eval]"
    else:
        foot = f"{model_tag} ({in_w}x{in_h}, 1C SRAM={spec['arena_1c_kib']:.1f} KiB) | Deterministic Stress Preview (pass --checkpoint <.pt> for live detection)"
    cv2.putText(out_canvas, foot, (10, grid.shape[0] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 225, 230), 1, cv2.LINE_AA)

    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out_canvas)

    summary = {
        "model": model_tag,
        "input_resolution": f"{in_w}x{in_h}",
        "peak_activation_sram_kib": spec["act_kib"],
        "accounted_working_arena_1c_kib": spec["arena_1c_kib"],
        "accounted_working_arena_2c_kib": spec["arena_2c_kib"],
        "int8_flash_rom_kib": spec["flash_kib"],
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "output_grid": str(out_path),
    }
    if model_info is not None:
        summary.update({
            "macs_fused": model_info["macs"],
            "params_train": model_info["params_train"],
            "params_fused": model_info["params_fused"],
            "rep_fusion_max_abs_err": model_info["rep_fusion_max_abs_err"],
            "ftbin_export": model_info["ftbin"],
        })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
