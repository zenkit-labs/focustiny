/*
 * Benchmark & Numerical Accuracy Verification Harness for FocusTiny Pure-Integer Core.
 * Compares pure-integer fixed-point primitives against IEEE-754 double ground truth,
 * runs full end-to-end INT8 inference + pure-integer decode/NMS for FocusFace-S/M and
 * FocusAnimal-L (Full + ROI), and prints machine-readable JSON.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "pure_int_core.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    const char *name;
    int in_w, in_h;
    int c0, c1, c2, c3, c4, cn;
    int num_cls, num_kps_ch;
    int decoupled;
} ModelSpec;

static void fill_deterministic(int8_t *buf, size_t n, uint32_t seed) {
    uint32_t x = seed;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        buf[i] = (int8_t)((int32_t)((x >> 24) & 0x7F) - 64);
    }
}

/* Runs exact graph topology of FocusTiny (Stem + Stage1..4 + FPN + Decoupled Head + Pure-Int Decode/NMS) */
static double bench_model(const ModelSpec *m, int iters, int *out_dets_cnt, size_t *out_macs) {
    int w2 = m->in_w / 2, h2 = m->in_h / 2;
    int w4 = m->in_w / 4, h4 = m->in_h / 4;
    int w8 = m->in_w / 8, h8 = m->in_h / 8;
    int w16 = m->in_w / 16, h16 = m->in_h / 16;
    int w32 = m->in_w / 32, h32 = m->in_h / 32;

    /* Allocate ping-pong buffers & saved FPN tensors (exact static arena layout) */
    size_t max_buf = (size_t)w2 * h2 * m->c0;
    if ((size_t)w4 * h4 * m->c1 > max_buf) max_buf = (size_t)w4 * h4 * m->c1;
    if ((size_t)w8 * h8 * m->c2 > max_buf) max_buf = (size_t)w8 * h8 * m->c2;
    if ((size_t)w8 * h8 * m->cn > max_buf) max_buf = (size_t)w8 * h8 * m->cn;

    uint8_t *src_rgb = (uint8_t *)calloc((size_t)(m->in_w * 2) * (m->in_h * 2) * 3, 1);
    int8_t *in_i8    = (int8_t *)calloc((size_t)m->in_w * m->in_h * 3, 1);
    int8_t *ping     = (int8_t *)calloc(max_buf + 64, 1);
    int8_t *pong     = (int8_t *)calloc(max_buf + 64, 1);
    int8_t *p3_save  = (int8_t *)calloc((size_t)w8 * h8 * m->c2 + 64, 1);
    int8_t *p4_save  = (int8_t *)calloc((size_t)w16 * h16 * m->c3 + 64, 1);
    int8_t *f5_save  = (int8_t *)calloc((size_t)w32 * h32 * m->cn + 64, 1);
    int8_t *f4_save  = (int8_t *)calloc((size_t)w16 * h16 * m->cn + 64, 1);
    int8_t *f3_save  = (int8_t *)calloc((size_t)w8 * h8 * m->cn + 64, 1);
    int8_t *wbuf     = (int8_t *)calloc(65536, 1);
    int32_t *bbuf    = (int32_t *)calloc(256, sizeof(int32_t));
    int32_t *mbuf    = (int32_t *)calloc(256, sizeof(int32_t));
    int8_t  *sbuf    = (int8_t *)calloc(256, 1);

    fill_deterministic(wbuf, 65536, 12345u);
    for (int i = 0; i < 256; i++) { mbuf[i] = 1073741824; sbuf[i] = 7; bbuf[i] = 0; }

    /* Output head buffers for P3/P4/P5 */
    int8_t *cls_b = (int8_t *)calloc((size_t)w8 * h8 * m->num_cls, 1);
    int8_t *obj_b = (int8_t *)calloc((size_t)w8 * h8 * 2, 1);
    int8_t *box_b = (int8_t *)calloc((size_t)w8 * h8 * 4, 1);
    int8_t *kps_b = (int8_t *)calloc((size_t)w8 * h8 * m->num_kps_ch, 1);
    FTDetInt dets[128];

    /* Exact MAC count */
    size_t macs = 0;
    macs += (size_t)h2 * w2 * m->c0 * 3 * 9;                           /* stem 3x3 s2 */
    macs += (size_t)h4 * w4 * m->c0 * 9 + (size_t)h4 * w4 * m->c0 * m->c1;  /* stage1 */
    macs += (size_t)h8 * w8 * m->c1 * 9 + (size_t)h8 * w8 * m->c1 * m->c2;  /* stage2_down */
    macs += (size_t)h8 * w8 * m->c2 * 9 + (size_t)h8 * w8 * m->c2 * m->c2;  /* stage2_b1 */
    macs += (size_t)h16 * w16 * m->c2 * 9 + (size_t)h16 * w16 * m->c2 * m->c3; /* stage3_down */
    macs += 2 * ((size_t)h16 * w16 * m->c3 * 9 + (size_t)h16 * w16 * m->c3 * m->c3); /* stage3_b1,b2 */
    macs += (size_t)h32 * w32 * m->c3 * 9 + (size_t)h32 * w32 * m->c3 * m->c4; /* stage4_down */
    macs += 2 * ((size_t)h32 * w32 * m->c4 * 9 + (size_t)h32 * w32 * m->c4 * m->c4); /* stage4_b1,b2 */
    /* FPN lat + smooth */
    macs += (size_t)h32 * w32 * m->c4 * m->cn;
    macs += (size_t)h16 * w16 * m->c3 * m->cn + (size_t)h16 * w16 * (m->cn * 9 + m->cn * m->cn);
    macs += (size_t)h8 * w8 * m->c2 * m->cn + (size_t)h8 * w8 * (m->cn * 9 + m->cn * m->cn);
    /* Heads across 3 scales */
    int hs[3] = {h8, h16, h32}, ws[3] = {w8, w16, w32};
    int obj_c = (m->num_cls > 1) ? 2 : 1;
    int head_branches = m->decoupled ? 2 : 1;
    for (int s = 0; s < 3; s++) {
        size_t hw = (size_t)hs[s] * ws[s];
        macs += (size_t)head_branches * hw * (m->cn * 9 + m->cn * m->cn);
        macs += hw * m->cn * (m->num_cls + obj_c + 4 + m->num_kps_ch);
    }
    *out_macs = macs;

    int last_kept = 0;
    double t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        /* 1) Q16 Bilinear Resize */
        ft_roi_resize_q16_u8_to_i8(src_rgb, m->in_w * 2, m->in_h * 2, 0, 0, m->in_w * 2, m->in_h * 2, in_i8, m->in_w, m->in_h, -128);
        /* 2) Stem + Stage 1 */
        ft_conv_stem3x3_i8(in_i8, m->in_h, m->in_w, 3, -128, wbuf, bbuf, mbuf, sbuf, ping, h2, w2, m->c0, 2, -128, 1);
        ft_conv_dw3x3_i8(ping, h2, w2, m->c0, -128, wbuf, bbuf, mbuf, sbuf, pong, h4, w4, 2, -128, 1);
        ft_conv_pw1x1_i8(pong, h4 * w4, m->c0, -128, wbuf, bbuf, mbuf, sbuf, ping, m->c1, -128, 1);
        /* 3) Stage 2 (P3) */
        ft_conv_dw3x3_i8(ping, h4, w4, m->c1, -128, wbuf, bbuf, mbuf, sbuf, pong, h8, w8, 2, -128, 1);
        ft_conv_pw1x1_i8(pong, h8 * w8, m->c1, -128, wbuf, bbuf, mbuf, sbuf, p3_save, m->c2, -128, 1);
        ft_conv_dw3x3_i8(p3_save, h8, w8, m->c2, -128, wbuf, bbuf, mbuf, sbuf, pong, h8, w8, 1, -128, 1);
        ft_conv_pw1x1_i8(pong, h8 * w8, m->c2, -128, wbuf, bbuf, mbuf, sbuf, ping, m->c2, 0, 0);
        ft_add_relu_i8(p3_save, -128, 1073741824, 0, ping, 0, 1073741824, 0, p3_save, -128, h8 * w8 * m->c2);
        /* 4) Stage 3 (P4) */
        ft_conv_dw3x3_i8(p3_save, h8, w8, m->c2, -128, wbuf, bbuf, mbuf, sbuf, pong, h16, w16, 2, -128, 1);
        ft_conv_pw1x1_i8(pong, h16 * w16, m->c2, -128, wbuf, bbuf, mbuf, sbuf, p4_save, m->c3, -128, 1);
        for (int b = 0; b < 2; b++) {
            ft_conv_dw3x3_i8(p4_save, h16, w16, m->c3, -128, wbuf, bbuf, mbuf, sbuf, pong, h16, w16, 1, -128, 1);
            ft_conv_pw1x1_i8(pong, h16 * w16, m->c3, -128, wbuf, bbuf, mbuf, sbuf, ping, m->c3, 0, 0);
            ft_add_relu_i8(p4_save, -128, 1073741824, 0, ping, 0, 1073741824, 0, p4_save, -128, h16 * w16 * m->c3);
        }
        /* 5) Stage 4 (P5) */
        ft_conv_dw3x3_i8(p4_save, h16, w16, m->c3, -128, wbuf, bbuf, mbuf, sbuf, pong, h32, w32, 2, -128, 1);
        ft_conv_pw1x1_i8(pong, h32 * w32, m->c3, -128, wbuf, bbuf, mbuf, sbuf, ping, m->c4, -128, 1);
        for (int b = 0; b < 2; b++) {
            ft_conv_dw3x3_i8(ping, h32, w32, m->c4, -128, wbuf, bbuf, mbuf, sbuf, pong, h32, w32, 1, -128, 1);
            ft_conv_pw1x1_i8(pong, h32 * w32, m->c4, -128, wbuf, bbuf, mbuf, sbuf, pong, m->c4, 0, 0);
            ft_add_relu_i8(ping, -128, 1073741824, 0, pong, 0, 1073741824, 0, ping, -128, h32 * w32 * m->c4);
        }
        /* 6) FPN Top-Down */
        ft_conv_pw1x1_i8(ping, h32 * w32, m->c4, -128, wbuf, bbuf, mbuf, sbuf, f5_save, m->cn, -128, 1);
        ft_upsample2x_nearest_i8(f5_save, h32, w32, m->cn, ping);
        ft_conv_pw1x1_i8(p4_save, h16 * w16, m->c3, -128, wbuf, bbuf, mbuf, sbuf, pong, m->cn, -128, 1);
        ft_add_relu_i8(pong, -128, 1073741824, 0, ping, -128, 1073741824, 0, ping, -128, h16 * w16 * m->cn);
        ft_conv_dw3x3_i8(ping, h16, w16, m->cn, -128, wbuf, bbuf, mbuf, sbuf, pong, h16, w16, 1, -128, 1);
        ft_conv_pw1x1_i8(pong, h16 * w16, m->cn, -128, wbuf, bbuf, mbuf, sbuf, f4_save, m->cn, -128, 1);

        ft_upsample2x_nearest_i8(f4_save, h16, w16, m->cn, ping);
        ft_conv_pw1x1_i8(p3_save, h8 * w8, m->c2, -128, wbuf, bbuf, mbuf, sbuf, pong, m->cn, -128, 1);
        ft_add_relu_i8(pong, -128, 1073741824, 0, ping, -128, 1073741824, 0, ping, -128, h8 * w8 * m->cn);
        ft_conv_dw3x3_i8(ping, h8, w8, m->cn, -128, wbuf, bbuf, mbuf, sbuf, pong, h8, w8, 1, -128, 1);
        ft_conv_pw1x1_i8(pong, h8 * w8, m->cn, -128, wbuf, bbuf, mbuf, sbuf, f3_save, m->cn, -128, 1);

        /* 7) Decoupled Heads + Pure-Integer Decode + NMS across all 3 scales */
        int8_t *fpns[3] = {f3_save, f4_save, f5_save};
        int strides[3] = {8, 16, 32};
        int nd = 0;
        for (int s = 0; s < 3; s++) {
            int gh = hs[s], gw = ws[s], hw = gh * gw;
            for (int br = 0; br < head_branches; br++) {
                ft_conv_dw3x3_i8(fpns[s], gh, gw, m->cn, -128, wbuf, bbuf, mbuf, sbuf, pong, gh, gw, 1, -128, 1);
                ft_conv_pw1x1_i8(pong, hw, m->cn, -128, wbuf, bbuf, mbuf, sbuf, ping, m->cn, -128, 1);
            }
            ft_conv_pw1x1_i8(ping, hw, m->cn, -128, wbuf, bbuf, mbuf, sbuf, cls_b, m->num_cls, 0, 0);
            ft_conv_pw1x1_i8(ping, hw, m->cn, -128, wbuf, bbuf, mbuf, sbuf, obj_b, obj_c, 0, 0);
            ft_conv_pw1x1_i8(ping, hw, m->cn, -128, wbuf, bbuf, mbuf, sbuf, box_b, 4, 0, 0);
            ft_conv_pw1x1_i8(ping, hw, m->cn, -128, wbuf, bbuf, mbuf, sbuf, kps_b, m->num_kps_ch, 0, 0);
            nd = ft_decode_scale_int8(
                cls_b, 0, 65536, obj_b, 0, 65536, box_b, 0, 65536, kps_b, 0, 65536,
                gh, gw, strides[s], m->num_cls, m->num_kps_ch, 11469u, dets, 128, nd
            );
        }
        last_kept = ft_nms_int(dets, nd, 13107u);
    }
    double el = now_ms() - t0;
    *out_dets_cnt = last_kept;

    free(src_rgb); free(in_i8); free(ping); free(pong);
    free(p3_save); free(p4_save); free(f5_save); free(f4_save); free(f3_save);
    free(wbuf); free(bbuf); free(mbuf); free(sbuf);
    free(cls_b); free(obj_b); free(box_b); free(kps_b);
    return el / (double)iters;
}

int main(void) {
    /* 1) Exhaustive numerical error audit of EVERY pure-integer non-linear op vs IEEE-754 double */
    double max_sig_err = 0.0, sum_sig_sq = 0.0;
    int n_sig = 0;
    for (int q = -32768; q <= 32768; q += 1) {
        double x = (double)q / 4096.0;
        double ref = 1.0 / (1.0 + exp(-x));
        double got = (double)ft_sigmoid_q15(q) / 32768.0;
        double e = fabs(ref - got);
        if (e > max_sig_err) max_sig_err = e;
        sum_sig_sq += e * e;
        n_sig++;
    }
    double rmse_sig = sqrt(sum_sig_sq / (double)n_sig);

    double max_exp_rel = 0.0, sum_exp_rel_sq = 0.0;
    int n_exp = 0;
    for (int q = -16384; q <= 20480; q += 1) {
        double x = (double)q / 4096.0;
        double ref = exp(x);
        double got = (double)ft_exp_q16(q) / 65536.0;
        double rel = fabs(ref - got) / ref;
        if (rel > max_exp_rel) max_exp_rel = rel;
        sum_exp_rel_sq += rel * rel;
        n_exp++;
    }
    double rmse_exp_rel = sqrt(sum_exp_rel_sq / (double)n_exp);

    double max_joint_err = 0.0;
    for (int qc = -24576; qc <= 24576; qc += 128) {
        for (int qo = -24576; qo <= 24576; qo += 128) {
            double xc = (double)qc / 4096.0, xo = (double)qo / 4096.0;
            double ref = sqrt((1.0 / (1.0 + exp(-xc))) * (1.0 / (1.0 + exp(-xo))));
            double got = (double)ft_joint_score_q15(qc, qo) / 32768.0;
            double e = fabs(ref - got);
            if (e > max_joint_err) max_joint_err = e;
        }
    }

    /* Verify integer IoU decision agreement against FP64 across 10,000 random box pairs */
    int iou_mismatches = 0, iou_trials = 10000;
    uint32_t rng = 987654321u;
    for (int i = 0; i < iou_trials; i++) {
        FTDetInt a = {0}, b = {0};
        rng = rng * 1664525u + 1013904223u; a.x1_q4 = (int32_t)(rng % 1600);
        rng = rng * 1664525u + 1013904223u; a.y1_q4 = (int32_t)(rng % 1200);
        rng = rng * 1664525u + 1013904223u; a.x2_q4 = a.x1_q4 + 32 + (int32_t)(rng % 480);
        rng = rng * 1664525u + 1013904223u; a.y2_q4 = a.y1_q4 + 32 + (int32_t)(rng % 480);
        rng = rng * 1664525u + 1013904223u; b.x1_q4 = a.x1_q4 + (int32_t)(rng % 200) - 100;
        rng = rng * 1664525u + 1013904223u; b.y1_q4 = a.y1_q4 + (int32_t)(rng % 200) - 100;
        rng = rng * 1664525u + 1013904223u; b.x2_q4 = b.x1_q4 + 32 + (int32_t)(rng % 480);
        rng = rng * 1664525u + 1013904223u; b.y2_q4 = b.y1_q4 + 32 + (int32_t)(rng % 480);
        int got = ft_iou_gt_q15(&a, &b, 13107u); /* 0.40 */
        double ix1 = fmax(a.x1_q4, b.x1_q4), iy1 = fmax(a.y1_q4, b.y1_q4);
        double ix2 = fmin(a.x2_q4, b.x2_q4), iy2 = fmin(a.y2_q4, b.y2_q4);
        double inter = fmax(0.0, ix2 - ix1) * fmax(0.0, iy2 - iy1);
        double uni = (double)(a.x2_q4 - a.x1_q4) * (a.y2_q4 - a.y1_q4)
                   + (double)(b.x2_q4 - b.x1_q4) * (b.y2_q4 - b.y1_q4) - inter;
        int ref = (uni > 0.0) && ((inter / uni) > (13107.0 / 32768.0));
        if (got != ref) iou_mismatches++;
    }

    /* 2) End-to-End Inference Benchmarks across FocusTiny Family */
    ModelSpec specs[8] = {
        {"FocusFace-S_128x96",    128,  96, 12, 24, 40, 64,  88, 32, 1, 10, 1},
        {"FocusFace-M_128x96",    128,  96, 16, 24, 48, 80, 112, 32, 1, 10, 1},
        {"FocusFace-M_ROI_96x64",  96,  64, 16, 24, 48, 80, 112, 32, 1, 10, 1},
        {"FocusFace-L_128x96",    128,  96, 16, 32, 56, 96, 128, 48, 1, 10, 1},
        {"FocusFace-L_ROI_96x64",  96,  64, 16, 32, 56, 96, 128, 48, 1, 10, 1},
        {"FocusAnimal-M_160x128", 160, 128, 12, 24, 40, 80, 128, 32, 4,  4, 1},
        {"FocusAnimal-L_160x128", 160, 128, 12, 24, 48, 96, 160, 32, 4,  4, 1},
        {"FocusAnimal-L_ROI_96x96",96,  96, 12, 24, 48, 96, 160, 32, 4,  4, 1},
    };

    printf("{\n");
    printf("  \"numerical_accuracy\": {\n");
    printf("    \"sigmoid_q15_max_abs_err\": %.8f,\n", max_sig_err);
    printf("    \"sigmoid_q15_rmse\": %.8f,\n", rmse_sig);
    printf("    \"exp_q16_max_rel_err\": %.8f,\n", max_exp_rel);
    printf("    \"exp_q16_rmse_rel\": %.8f,\n", rmse_exp_rel);
    printf("    \"joint_score_isqrt_max_abs_err\": %.8f,\n", max_joint_err);
    printf("    \"iou_exact_mismatches_out_of_10000\": %d\n", iou_mismatches);
    printf("  },\n");
    printf("  \"benchmarks\": {\n");
    for (int i = 0; i < 8; i++) {
        int det_cnt = 0;
        size_t macs = 0;
        /* Warmup */
        bench_model(&specs[i], 5, &det_cnt, &macs);
        double ms = bench_model(&specs[i], 60, &det_cnt, &macs);
        printf("    \"%s\": {\"macs\": %zu, \"ms_per_frame\": %.4f, \"fps\": %.2f}%s\n",
               specs[i].name, macs, ms, 1000.0 / ms, (i < 7) ? "," : "");
    }
    printf("  }\n");
    printf("}\n");
    return 0;
}
