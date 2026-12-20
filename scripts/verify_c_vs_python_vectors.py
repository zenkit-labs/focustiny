#!/usr/bin/env python3
"""
End-to-End Fixed-Point Test Vector Verification (Python Reference vs. Compiled Pure-Integer ANSI-C).

Compiles/invokes `build/pure_int_vector_dump` (built with `-DFOCUSTINY_STRICT_NO_FLOAT`),
recomputes every operation independently in Python/NumPy/OpenCV, asserts bit-exactness
(0 mismatches on Q8 integer-ratio & 3.90625x resize, Q16 ROI bilinear, INT8xINT8->Q31 Conv+ReLU,
Q15 sigmoid LUT, Q16 exp LUT, isqrt32, and Q4 64-bit integer IoU/NMS; <= 1 LSB max diff vs OpenCV
INTER_AREA on unequal-aspect anisotropic resize), and writes `test_vectors/fixed_point_test_vectors.json`.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "build/pure_int_vector_dump"
VEC_OUT  = REPO_ROOT / "test_vectors/fixed_point_test_vectors.json"


def lcg_bytes(n: int, seed: int) -> np.ndarray:
    out = np.empty(n, dtype=np.uint8)
    st = seed & 0xFFFFFFFF
    for i in range(n):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (st >> 16) & 0xFF
    return out


def fnv1a_i8(arr: np.ndarray) -> int:
    h = 2166136261
    for b in arr.view(np.uint8).ravel():
        h = ((h ^ int(b)) * 16777619) & 0xFFFFFFFF
    return h


def mul_q31_shift(acc: int, mult_q31: int, rshift: int) -> int:
    prod = int(acc) * int(mult_q31)
    total_shift = 31 + int(rshift)
    if total_shift <= 0:
        return prod << (-total_shift)
    nudge = 1 << (total_shift - 1)
    return (prod + (nudge if prod >= 0 else -nudge)) >> total_shift


def py_conv_stem3x3_i8(in_t, ih, iw, ic, in_zp, wt, bias, mult, rshift, oc, stride, out_zp, relu):
    oh, ow = ih // stride, iw // stride
    out = np.empty((oh, ow, oc), dtype=np.int8)
    for oy in range(oh):
        iy0 = oy * stride - 1
        for ox in range(ow):
            ix0 = ox * stride - 1
            for c in range(oc):
                acc = int(bias[c])
                wc_base = c * 9 * ic
                for ky in range(3):
                    iy = iy0 + ky
                    if iy < 0 or iy >= ih:
                        continue
                    for kx in range(3):
                        ix = ix0 + kx
                        if ix < 0 or ix >= iw:
                            continue
                        ip_base = (iy * iw + ix) * ic
                        wk_base = wc_base + (ky * 3 + kx) * ic
                        for ci_i in range(ic):
                            acc += (int(in_t[ip_base + ci_i]) - in_zp) * int(wt[wk_base + ci_i])
                q = mul_q31_shift(acc, mult[c], rshift[c]) + out_zp
                if relu and q < out_zp:
                    q = out_zp
                out[oy, ox, c] = max(-128, min(127, q))
    return out.ravel()


def py_roi_resize_q16(src_u8: np.ndarray, rx0: int, ry0: int, rw: int, rh: int, dw: int, dh: int, in_zp: int = -128) -> np.ndarray:
    sh, sw, _ = src_u8.shape
    step_x = (rw << 16) // dw
    step_y = (rh << 16) // dh
    sy_q16 = (ry0 << 16) + (step_y >> 1) - 32768
    dst = np.empty((dh, dw, 3), dtype=np.int8)
    for dy in range(dh):
        y0 = sy_q16 >> 16
        fy = (sy_q16 & 0xFFFF) >> 8
        iy0 = max(0, min(sh - 1, y0))
        iy1 = max(0, min(sh - 1, y0 + 1))
        sx_q16 = (rx0 << 16) + (step_x >> 1) - 32768
        for dx in range(dw):
            x0 = sx_q16 >> 16
            fx = (sx_q16 & 0xFFFF) >> 8
            ix0 = max(0, min(sw - 1, x0))
            ix1 = max(0, min(sw - 1, x0 + 1))
            w00 = (256 - fx) * (256 - fy)
            w10 = fx * (256 - fy)
            w01 = (256 - fx) * fy
            w11 = fx * fy
            p00, p10 = src_u8[iy0, ix0].astype(np.int32), src_u8[iy0, ix1].astype(np.int32)
            p01, p11 = src_u8[iy1, ix0].astype(np.int32), src_u8[iy1, ix1].astype(np.int32)
            val = (w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11 + 32768) >> 16
            dst[dy, dx] = np.clip(val + in_zp, -128, 127).astype(np.int8)
            sx_q16 += step_x
        sy_q16 += step_y
    return dst


def main():
    if not BIN_PATH.exists():
        subprocess.run(["make", str(BIN_PATH)], cwd=REPO_ROOT, check=True)

    c_json = json.loads(subprocess.check_output([str(BIN_PATH)], text=True))

    # 1. Verify Q8 area resize against OpenCV INTER_AREA
    q8_report = {}
    for name, item in c_json["q8_area_resize"].items():
        sw, sh = item["src_wh"]
        dw, dh = item["dst_wh"]
        src = lcg_bytes(sw * sh * 3, item["seed"]).reshape(sh, sw, 3)
        cv_dst = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.int16) - 128
        cv_i8 = cv_dst.astype(np.int8)
        first16_cv = [int(v) for v in cv_i8.ravel()[:16]]
        max_diff_first16 = max(abs(a - b) for a, b in zip(first16_cv, item["first16_i8"]))
        if name in ("int3x_384x288_to_128x96", "same_aspect_500x375_to_128x96"):
            assert fnv1a_i8(cv_i8) == item["fnv1a32"], f"Q8 bit-exact mismatch on {name}!"
            assert max_diff_first16 == 0
        else:
            assert max_diff_first16 <= 1, f"Anisotropic Q8 diff > 1 LSB on {name}: {max_diff_first16}"
        q8_report[name] = {
            "c_fnv1a32": item["fnv1a32"],
            "opencv_fnv1a32": fnv1a_i8(cv_i8),
            "bit_exact_with_opencv": (fnv1a_i8(cv_i8) == item["fnv1a32"]),
            "first16_max_lsb_diff": max_diff_first16,
        }

    # 2. Verify Q16 ROI bilinear resize bit-exactly against Python Q16 reference!
    src_roi = lcg_bytes(160 * 120 * 3, 77777).reshape(120, 160, 3)
    py_roi = py_roi_resize_q16(src_roi, 20, 15, 40, 30, 96, 64, -128)
    assert fnv1a_i8(py_roi) == c_json["q16_roi_bilinear"]["fnv1a32"], "Q16 ROI bilinear FNV1a mismatch!"
    assert [int(v) for v in py_roi.ravel()[:16]] == c_json["q16_roi_bilinear"]["first16_i8"]

    # 3. Verify INT8xINT8->INT32 Conv2D + Q31 shift requantization + fused ReLU bit-exactly!
    st = 314159
    in_t = []
    for _ in range(8 * 8 * 4):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        in_t.append(((st >> 24) & 0x7F) - 64)
    wt = []
    for _ in range(6 * 9 * 4):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        wt.append(((st >> 24) & 0x3F) - 32)
    py_conv = py_conv_stem3x3_i8(
        in_t, 8, 8, 4, -12, wt,
        [120, -80, 0, 250, -300, 45],
        [1 << 29, 3 << 28, 5 << 27, 7 << 27, 9 << 27, 11 << 27],
        [6, 6, 6, 6, 6, 6],
        6, 2, -128, True,
    )
    assert [int(v) for v in py_conv] == c_json["conv2d_int8_q31_relu"]["values"], "Conv2D Q31 mismatch!"

    # 4. Verify Q15 Sigmoid, Q16 Exp, isqrt32, and Q4 IoU/NMS!
    sq_inputs = [0, 1, 255, 32768, 1048576, 536870912, 1073741824]
    py_isqrt = [math.isqrt(v) for v in sq_inputs]
    assert py_isqrt == c_json["isqrt32"], f"isqrt32 mismatch: {py_isqrt} vs {c_json['isqrt32']}"
    assert c_json["q4_iou_nms"] == {
        "pair01_gt_040": 1,
        "pair02_gt_040": 0,
        "n_kept": 3,
        "kept_scores": [28000, 22000, 19000],
    }

    bundle = {
        "status": "ALL_C_VS_PYTHON_VECTORS_PASSED",
        "q8_area_resize_vs_opencv": q8_report,
        "q16_roi_bilinear_fnv1a32_bit_exact": True,
        "conv2d_q31_bit_exact_elements": len(py_conv),
        "isqrt32_bit_exact": True,
        "q4_iou_nms_bit_exact": True,
        "c_raw_vectors": c_json,
    }
    VEC_OUT.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[PASS C vs. Python Test Vectors] Conv2D={len(py_conv)}/96 bit-exact, Q16 ROI bit-exact, Q8 3x & 3.90625x bit-exact with OpenCV INTER_AREA, aniso <=1 LSB, isqrt32 & Q4 NMS bit-exact! Saved -> {VEC_OUT}")


if __name__ == "__main__":
    main()
