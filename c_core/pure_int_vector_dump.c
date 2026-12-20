/*
 * Deterministic Pure-Integer Fixed-Point Test Vector Generator & Verifier.
 * Compiled strictly with -DFOCUSTINY_STRICT_NO_FLOAT (#pragma GCC poison float double).
 * Emits exact JSON outputs for Python-vs-ANSI-C cross-checking across:
 *   1. Q8 box-area downsampling (384x288->128x96, 500x375->128x96, 640x427->128x96)
 *   2. Q16 bilinear ROI upsampling (40x30->96x64)
 *   3. INT8xINT8->INT32 Conv2D + Q31 shift requantization + fused ReLU
 *   4. Q15 sigmoid LUT, Q16 exp LUT, 16-step exact isqrt32
 *   5. 64-bit integer division-free Q4 IoU & NMS
 */
#define FOCUSTINY_STRICT_NO_FLOAT 1
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "pure_int_core.h"

static uint32_t lcg_next(uint32_t *state) {
    *state = (*state) * 1664525u + 1013904223u;
    return *state;
}

static uint32_t fnv1a_i8(const int8_t *buf, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)buf[i];
        h *= 16777619u;
    }
    return h;
}

static void run_q8_case(const char *label, int sw, int sh, int dw, int dh, uint32_t seed, int print_comma) {
    size_t sn = (size_t)sw * (size_t)sh * 3u;
    size_t dn = (size_t)dw * (size_t)dh * 3u;
    uint8_t *src = (uint8_t *)malloc(sn);
    int8_t *dst = (int8_t *)malloc(dn);
    uint32_t st = seed;
    for (size_t i = 0; i < sn; i++) {
        src[i] = (uint8_t)((lcg_next(&st) >> 16) & 0xFFu);
    }
    ft_area_resize_q8_u8_to_i8(src, sw, sh, 0, 0, sw, sh, dst, dw, dh, -128);
    printf("    \"%s\": {\"src_wh\": [%d, %d], \"dst_wh\": [%d, %d], \"seed\": %u, \"fnv1a32\": %u, \"first16_i8\": [",
           label, sw, sh, dw, dh, seed, fnv1a_i8(dst, dn));
    for (int i = 0; i < 16; i++) {
        printf("%d%s", (int)dst[i], (i + 1 < 16) ? ", " : "");
    }
    printf("]}%s\n", print_comma ? "," : "");
    free(src);
    free(dst);
}

int main(void) {
    printf("{\n");

    /* 1. Q8 Box-Area Downsampler */
    printf("  \"q8_area_resize\": {\n");
    run_q8_case("int3x_384x288_to_128x96", 384, 288, 128, 96, 12345u, 1);
    run_q8_case("same_aspect_500x375_to_128x96", 500, 375, 128, 96, 54321u, 1);
    run_q8_case("aniso_640x427_to_128x96", 640, 427, 128, 96, 99991u, 0);
    printf("  },\n");

    /* 2. Q16 Bilinear ROI Resize (40x30 crop inside 160x120 -> 96x64) */
    {
        int sw = 160, sh = 120, dw = 96, dh = 64;
        uint8_t *src = (uint8_t *)malloc((size_t)sw * (size_t)sh * 3u);
        int8_t *dst = (int8_t *)malloc((size_t)dw * (size_t)dh * 3u);
        uint32_t st = 77777u;
        for (size_t i = 0; i < (size_t)sw * (size_t)sh * 3u; i++) {
            src[i] = (uint8_t)((lcg_next(&st) >> 16) & 0xFFu);
        }
        ft_roi_resize_q16_u8_to_i8(src, sw, sh, 20, 15, 40, 30, dst, dw, dh, -128);
        printf("  \"q16_roi_bilinear\": {\"fnv1a32\": %u, \"first16_i8\": [", fnv1a_i8(dst, (size_t)dw * (size_t)dh * 3u));
        for (int i = 0; i < 16; i++) {
            printf("%d%s", (int)dst[i], (i + 1 < 16) ? ", " : "");
        }
        printf("]},\n");
        free(src);
        free(dst);
    }

    /* 3. INT8xINT8->INT32 Stem/Conv3x3 + Q31 Requantization + ReLU (8x8x4 -> 4x4x6, k=3, s=2) */
    {
        int h = 8, w = 8, ci = 4, co = 6, stride = 2;
        int oh = h / 2, ow = w / 2;
        int8_t in_t[8 * 8 * 4];
        int8_t wt[6 * 9 * 4];
        int32_t bias[6] = {120, -80, 0, 250, -300, 45};
        int32_t mult[6] = {1 << 29, 3 << 28, 5 << 27, 7 << 27, 9 << 27, 11 << 27};
        int8_t rshift[6] = {6, 6, 6, 6, 6, 6};
        int8_t out_t[4 * 4 * 6];
        uint32_t st = 314159u;
        for (int i = 0; i < 8 * 8 * 4; i++) in_t[i] = (int8_t)((int32_t)((lcg_next(&st) >> 24) & 0x7Fu) - 64);
        for (int i = 0; i < 6 * 9 * 4; i++) wt[i] = (int8_t)((int32_t)((lcg_next(&st) >> 24) & 0x3Fu) - 32);
        ft_conv_stem3x3_i8(in_t, h, w, ci, -12, wt, bias, mult, rshift, out_t, oh, ow, co, stride, -128, 1);
        printf("  \"conv2d_int8_q31_relu\": {\"out_len\": %d, \"values\": [", oh * ow * co);
        for (int i = 0; i < oh * ow * co; i++) {
            printf("%d%s", (int)out_t[i], (i + 1 < oh * ow * co) ? ", " : "");
        }
        printf("]},\n");
    }

    /* 4. Nonlinear Fixed-Point Primitives (Q15 Sigmoid, Q16 Exp, isqrt32) */
    {
        int32_t q12_inputs[9] = {-32768, -16384, -6144, -2048, 0, 2048, 6144, 16384, 32768};
        printf("  \"sigmoid_q15\": [");
        for (int i = 0; i < 9; i++) {
            printf("%u%s", (unsigned)ft_sigmoid_q15(q12_inputs[i]), (i + 1 < 9) ? ", " : "");
        }
        printf("],\n");

        int32_t exp_inputs[7] = {-16384, -8192, -4096, 0, 4096, 12288, 20480};
        printf("  \"exp_q16\": [");
        for (int i = 0; i < 7; i++) {
            printf("%u%s", (unsigned)ft_exp_q16(exp_inputs[i]), (i + 1 < 7) ? ", " : "");
        }
        printf("],\n");

        uint32_t sq_inputs[7] = {0u, 1u, 255u, 32768u, 1048576u, 536870912u, 1073741824u};
        printf("  \"isqrt32\": [");
        for (int i = 0; i < 7; i++) {
            printf("%u%s", (unsigned)ft_isqrt32(sq_inputs[i]), (i + 1 < 7) ? ", " : "");
        }
        printf("],\n");
    }

    /* 5. Division-Free 64-bit Q4 Integer IoU & NMS (0.40 * 32768 = 13107 in Q15) */
    {
        FTDetInt dets[4] = {
            {160, 160, 640, 640, {0, 0, 0, 0}, 28000, 0, 0, 0},
            {192, 184, 656, 648, {0, 0, 0, 0}, 24000, 0, 0, 0},
            {800, 200, 1200, 700, {0, 0, 0, 0}, 22000, 0, 0, 0},
            {176, 176, 624, 624, {0, 0, 0, 0}, 19000, 0, 1, 0}
        };
        uint32_t thr_q15 = 13107u; /* 0.40 in Q15 */
        int pair01_gt_040 = ft_iou_gt_q15(&dets[0], &dets[1], thr_q15);
        int pair02_gt_040 = ft_iou_gt_q15(&dets[0], &dets[2], thr_q15);
        int n_kept = ft_nms_int(dets, 4, thr_q15);
        printf("  \"q4_iou_nms\": {\"pair01_gt_040\": %d, \"pair02_gt_040\": %d, \"n_kept\": %d, \"kept_scores\": [",
               pair01_gt_040, pair02_gt_040, n_kept);
        for (int i = 0; i < n_kept; i++) {
            printf("%u%s", (unsigned)dets[i].score_q15, (i + 1 < n_kept) ? ", " : "");
        }
        printf("]}\n");
    }

    printf("}\n");
    return 0;
}
