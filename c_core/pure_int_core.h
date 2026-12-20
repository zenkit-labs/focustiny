/*
 * FocusTiny Pure-Integer Inference & Post-Processing Core (ANSI C11)
 *
 * Strictly ZERO floating-point operations (`float`/`double` forbidden in core).
 * Covers the ENTIRE end-to-end pipeline:
 *   1. Q16 fixed-point bilinear ROI crop & resize
 *   2. INT8xINT8->INT32 Stem 3x3, Depthwise 3x3, Pointwise 1x1, Fused Add+ReLU,
 *      Nearest-Neighbor 2x Upsample with Q31 per-channel fixed-point requantization
 *   3. Q15 256-entry LUT + linear interpolation sigmoid(z)
 *   4. Q12 256-entry LUT + linear interpolation exp(z) for box width/height decoding
 *   5. Exact 32-bit integer square root isqrt32() for p = sqrt(sigma(cls) * sigma(obj))
 *   6. Exact division-free integer IoU & class-aware Non-Maximum Suppression (NMS)
 *
 * Designed as a clean, vendor-neutral, reproducible reference for embedded vision
 * papers (IEEE T-CSVT / Embedded ML).
 */
#ifndef FOCUSTINY_PURE_INT_CORE_H
#define FOCUSTINY_PURE_INT_CORE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Compile-time guard: poison float/double inside pure-integer kernel compilation unit */
#ifdef FOCUSTINY_STRICT_NO_FLOAT
#pragma GCC poison float double
#endif

/* --------------------------------------------------------------------------
 * 1. Exact Q15 Sigmoid LUT (domain [-8.0, +8.0] in Q12, 256 intervals)
 *    Generated offline as round(32768 / (1 + exp(-x))) for x = -8 + i * 16/256.
 * -------------------------------------------------------------------------- */
extern const uint16_t FT_SIGMOID_Q15_LUT[257];
extern const uint32_t FT_EXP_Q16_LUT[257];

static inline int32_t ft_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline int8_t ft_sat_i8(int32_t v) {
    if (v < -128) return -128;
    if (v > 127)  return 127;
    return (int8_t)v;
}

/* Q31 rounding shift-right matching TFLite / CMSIS-NN MultiplyByQuantizedMultiplier */
static inline int32_t ft_mul_q31_shift(int32_t acc, int32_t mult_q31, int8_t rshift) {
    int64_t prod = (int64_t)acc * (int64_t)mult_q31;
    int32_t total_shift = 31 + (int32_t)rshift;
    if (total_shift <= 0) {
        return (int32_t)(prod << (-total_shift));
    }
    int64_t nudge = ((int64_t)1) << (total_shift - 1);
    return (int32_t)((prod + (prod >= 0 ? nudge : -nudge)) >> total_shift);
}

/* Input: x_q12 = round(x * 4096). Output: sigmoid(x) in Q15 [0..32768]. */
static inline uint16_t ft_sigmoid_q15(int32_t x_q12) {
    /* Map [-8*4096, +8*4096] = [-32768, +32768] onto [0, 256 * 256] */
    int32_t u = x_q12 + 32768;
    if (u <= 0)     return FT_SIGMOID_Q15_LUT[0];
    if (u >= 65536) return FT_SIGMOID_Q15_LUT[256];
    uint32_t idx  = (uint32_t)(u >> 8);    /* 0..255 */
    uint32_t frac = (uint32_t)(u & 0xFF);  /* 0..255 */
    uint32_t y0 = FT_SIGMOID_Q15_LUT[idx];
    uint32_t y1 = FT_SIGMOID_Q15_LUT[idx + 1];
    return (uint16_t)(y0 + (((y1 - y0) * frac + 128u) >> 8));
}

/* Input: x_q12 = round(x * 4096) in [-4.0, +5.0]. Output: exp(x) in Q16 (<0.06% rel err). */
static inline uint32_t ft_exp_q16(int32_t x_q12) {
    /* Domain: [-4*4096, +5*4096] = [-16384, +20480], span = 36864 = 256 * 144 */
    int32_t u = x_q12 + 16384;
    if (u <= 0)     return FT_EXP_Q16_LUT[0];
    if (u >= 36864) return FT_EXP_Q16_LUT[256];
    /* Exact division-free mapping using u = idx * 144 + rem, 1/144 in Q24 = 116509 */
    uint32_t idx = (uint32_t)(((uint64_t)(uint32_t)u * 116509u) >> 24);
    if (idx > 255u) idx = 255u;
    uint32_t rem = (uint32_t)u - idx * 144u;
    if (rem >= 144u) { idx++; rem -= 144u; }
    uint32_t y0 = FT_EXP_Q16_LUT[idx];
    uint32_t y1 = FT_EXP_Q16_LUT[idx + 1];
    uint32_t diff = y1 - y0;
    uint32_t interp = (uint32_t)(((uint64_t)diff * rem * 116509u + (1u << 23)) >> 24);
    return y0 + interp;
}

/* Exact 32-bit integer square root: floor(sqrt(x)) in 16 iterations, zero FP. */
static inline uint32_t ft_isqrt32(uint32_t x) {
    uint32_t res = 0;
    uint32_t bit = 1u << 30;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/* Joint confidence p = sqrt(sigmoid(cls) * sigmoid(obj)) in Q15 [0..32768]. */
static inline uint16_t ft_joint_score_q15(int32_t cls_q12, int32_t obj_q12) {
    uint32_t pc = ft_sigmoid_q15(cls_q12);
    uint32_t po = ft_sigmoid_q15(obj_q12);
    return (uint16_t)ft_isqrt32(pc * po);
}

/* --------------------------------------------------------------------------
 * 2. Q16 Fixed-Point Bilinear ROI Crop & Resize (BGR uint8 -> INT8 input)
 * -------------------------------------------------------------------------- */
static inline void ft_roi_resize_q16_u8_to_i8(
    const uint8_t *src, int sw, int sh,
    int rx0, int ry0, int rw, int rh,
    int8_t *dst, int dw, int dh,
    int32_t in_zp /* typically -128 for [0,1] -> [-128,127] */
) {
    if (rw < 1) rw = 1;
    if (rh < 1) rh = 1;
    int32_t step_x = (rw << 16) / dw;
    int32_t step_y = (rh << 16) / dh;
    int32_t sy_q16 = (ry0 << 16) + (step_y >> 1) - 32768;

    for (int dy = 0; dy < dh; dy++) {
        int32_t y0 = sy_q16 >> 16;
        int32_t fy = (sy_q16 & 0xFFFF) >> 8; /* Q8 [0..255] */
        int32_t iy0 = ft_clamp_i32(y0, 0, sh - 1);
        int32_t iy1 = ft_clamp_i32(y0 + 1, 0, sh - 1);
        const uint8_t *row0 = src + iy0 * sw * 3;
        const uint8_t *row1 = src + iy1 * sw * 3;

        int32_t sx_q16 = (rx0 << 16) + (step_x >> 1) - 32768;
        int8_t *drow = dst + dy * dw * 3;
        for (int dx = 0; dx < dw; dx++) {
            int32_t x0 = sx_q16 >> 16;
            int32_t fx = (sx_q16 & 0xFFFF) >> 8; /* Q8 [0..255] */
            int32_t ix0 = ft_clamp_i32(x0, 0, sw - 1);
            int32_t ix1 = ft_clamp_i32(x0 + 1, 0, sw - 1);

            int32_t w00 = (256 - fx) * (256 - fy);
            int32_t w10 = fx * (256 - fy);
            int32_t w01 = (256 - fx) * fy;
            int32_t w11 = fx * fy;

            const uint8_t *p00 = row0 + ix0 * 3;
            const uint8_t *p10 = row0 + ix1 * 3;
            const uint8_t *p01 = row1 + ix0 * 3;
            const uint8_t *p11 = row1 + ix1 * 3;

            for (int c = 0; c < 3; c++) {
                int32_t val = (w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c] + 32768) >> 16;
                drow[dx * 3 + c] = ft_sat_i8(val + in_zp);
            }
            sx_q16 += step_x;
        }
        sy_q16 += step_y;
    }
}

/* --------------------------------------------------------------------------
 * 2b. Q8 Exact Box-Area Downsampler (matches OpenCV INTER_AREA, ZERO FP!)
 *     Used for full-frame downsampling (and downsampled ROIs) to match
 *     evaluation preprocessing; delegates upsampled crops to Q16 bilinear.
 * -------------------------------------------------------------------------- */
static inline void ft_area_resize_q8_u8_to_i8(
    const uint8_t *src, int sw, int sh,
    int rx0, int ry0, int rw, int rh,
    int8_t *dst, int dw, int dh,
    int32_t in_zp
) {
    if (rw < dw || rh < dh) {
        ft_roi_resize_q16_u8_to_i8(src, sw, sh, rx0, ry0, rw, rh, dst, dw, dh, in_zp);
        return;
    }
    for (int dy = 0; dy < dh; dy++) {
        int32_t y0_q8 = (ry0 << 8) + (int32_t)(((int64_t)dy * rh * 256) / dh);
        int32_t y1_q8 = (ry0 << 8) + (int32_t)(((int64_t)(dy + 1) * rh * 256) / dh);
        int32_t sy_lo = y0_q8 >> 8;
        int32_t sy_hi = (y1_q8 - 1) >> 8;
        int8_t *drow = dst + dy * dw * 3;
        for (int dx = 0; dx < dw; dx++) {
            int32_t x0_q8 = (rx0 << 8) + (int32_t)(((int64_t)dx * rw * 256) / dw);
            int32_t x1_q8 = (rx0 << 8) + (int32_t)(((int64_t)(dx + 1) * rw * 256) / dw);
            int32_t sx_lo = x0_q8 >> 8;
            int32_t sx_hi = (x1_q8 - 1) >> 8;
            int64_t acc0 = 0, acc1 = 0, acc2 = 0, wtot = 0;
            for (int32_t sy = sy_lo; sy <= sy_hi; sy++) {
                int32_t cy = ft_clamp_i32(sy, 0, sh - 1);
                int32_t py0 = sy << 8, py1 = (sy + 1) << 8;
                int32_t wy = ((py1 < y1_q8 ? py1 : y1_q8) - (py0 > y0_q8 ? py0 : y0_q8));
                if (wy <= 0) continue;
                const uint8_t *srow = src + cy * sw * 3;
                for (int32_t sx = sx_lo; sx <= sx_hi; sx++) {
                    int32_t cx = ft_clamp_i32(sx, 0, sw - 1);
                    int32_t px0 = sx << 8, px1 = (sx + 1) << 8;
                    int32_t wx = ((px1 < x1_q8 ? px1 : x1_q8) - (px0 > x0_q8 ? px0 : x0_q8));
                    if (wx <= 0) continue;
                    int64_t w = (int64_t)wx * (int64_t)wy;
                    const uint8_t *p = srow + cx * 3;
                    acc0 += w * p[0];
                    acc1 += w * p[1];
                    acc2 += w * p[2];
                    wtot += w;
                }
            }
            if (wtot < 1) wtot = 1;
            drow[dx * 3 + 0] = ft_sat_i8((int32_t)((acc0 + (wtot >> 1)) / wtot) + in_zp);
            drow[dx * 3 + 1] = ft_sat_i8((int32_t)((acc1 + (wtot >> 1)) / wtot) + in_zp);
            drow[dx * 3 + 2] = ft_sat_i8((int32_t)((acc2 + (wtot >> 1)) / wtot) + in_zp);
        }
    }
}

/* --------------------------------------------------------------------------
 * 3. Pure-Integer Box Decoding + Division-Free Integer NMS (Q4 sub-pixel coords)
 * -------------------------------------------------------------------------- */
typedef struct {
    int32_t x1_q4, y1_q4, x2_q4, y2_q4;
    int32_t eye_q4[4]; /* e1x, e1y, e2x, e2y in Q4 pixels */
    uint16_t score_q15;
    uint16_t eye_vis_q15;
    uint8_t cls_id;
    uint8_t suppressed;
} FTDetInt;

/* Exact division-free IoU comparison: returns 1 if IoU(a,b) > thr_q15 / 32768 */
static inline int ft_iou_gt_q15(const FTDetInt *a, const FTDetInt *b, uint32_t thr_q15) {
    int32_t ix1 = (a->x1_q4 > b->x1_q4) ? a->x1_q4 : b->x1_q4;
    int32_t iy1 = (a->y1_q4 > b->y1_q4) ? a->y1_q4 : b->y1_q4;
    int32_t ix2 = (a->x2_q4 < b->x2_q4) ? a->x2_q4 : b->x2_q4;
    int32_t iy2 = (a->y2_q4 < b->y2_q4) ? a->y2_q4 : b->y2_q4;
    if (ix2 <= ix1 || iy2 <= iy1) return 0;

    int64_t inter = (int64_t)(ix2 - ix1) * (int64_t)(iy2 - iy1);
    int64_t area_a = (int64_t)(a->x2_q4 - a->x1_q4) * (int64_t)(a->y2_q4 - a->y1_q4);
    int64_t area_b = (int64_t)(b->x2_q4 - b->x1_q4) * (int64_t)(b->y2_q4 - b->y1_q4);
    int64_t uni = area_a + area_b - inter;
    if (uni <= 0) return 0;
    return (inter * 32768LL) > ((int64_t)thr_q15 * uni);
}

static inline int ft_nms_int(FTDetInt *dets, int n, uint32_t iou_thr_q15) {
    /* Insertion sort descending by score_q15 (fast for N <= 128 on MCU/embedded CPU) */
    for (int i = 1; i < n; i++) {
        FTDetInt key = dets[i];
        int j = i - 1;
        while (j >= 0 && dets[j].score_q15 < key.score_q15) {
            dets[j + 1] = dets[j];
            j--;
        }
        dets[j + 1] = key;
    }
    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (dets[i].suppressed) continue;
        if (kept != i) dets[kept] = dets[i];
        for (int j = i + 1; j < n; j++) {
            if (!dets[j].suppressed && dets[j].cls_id == dets[kept].cls_id) {
                if (ft_iou_gt_q15(&dets[kept], &dets[j], iou_thr_q15)) {
                    dets[j].suppressed = 1;
                }
            }
        }
        kept++;
    }
    return kept;
}

/* Decode one FPN scale (cls, obj, box, kps int8 tensors -> FTDetInt list), ZERO FP32! */
int ft_decode_scale_int8(
    const int8_t *cls_t, int32_t cls_zp, int32_t cls_scale_q20,
    const int8_t *obj_t, int32_t obj_zp, int32_t obj_scale_q20,
    const int8_t *box_t, int32_t box_zp, int32_t box_scale_q20,
    const int8_t *kps_t, int32_t kps_zp, int32_t kps_scale_q20,
    int gh, int gw, int stride, int num_cls, int num_kps_ch,
    uint16_t score_thr_q15, FTDetInt *out_dets, int max_dets, int cur_dets
);

/* --------------------------------------------------------------------------
 * 4. Pure-Integer INT8 Conv2D / DW3x3 / PW1x1 / Add+ReLU / Upsample2x Kernels
 * -------------------------------------------------------------------------- */
void ft_conv_stem3x3_i8(
    const int8_t *in, int ih, int iw, int ic, int32_t in_zp,
    const int8_t *w, const int32_t *bias, const int32_t *mult_q31, const int8_t *rshift,
    int8_t *out, int oh, int ow, int oc, int stride, int32_t out_zp, int relu
);

void ft_conv_dw3x3_i8(
    const int8_t *in, int ih, int iw, int c, int32_t in_zp,
    const int8_t *w, const int32_t *bias, const int32_t *mult_q31, const int8_t *rshift,
    int8_t *out, int oh, int ow, int stride, int32_t out_zp, int relu
);

void ft_conv_pw1x1_i8(
    const int8_t *in, int hw, int ic, int32_t in_zp,
    const int8_t *w, const int32_t *bias, const int32_t *mult_q31, const int8_t *rshift,
    int8_t *out, int oc, int32_t out_zp, int relu
);

void ft_add_relu_i8(
    const int8_t *a, int32_t a_zp, int32_t a_m, int8_t a_s,
    const int8_t *b, int32_t b_zp, int32_t b_m, int8_t b_s,
    int8_t *out, int32_t out_zp, int n
);

void ft_upsample2x_nearest_i8(
    const int8_t *in, int ih, int iw, int c, int8_t *out
);

#endif /* FOCUSTINY_PURE_INT_CORE_H */
