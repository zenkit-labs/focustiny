/*
 * Pure-Integer FocusTiny End-to-End Inference Runner for ESP32-S3 (Xtensa LX7 + 128-bit PIE).
 *
 * Strictly ZERO floating-point tokens allowed (#pragma GCC poison float double active from top of TU!).
 * Executes every FocusTiny model inside ONE single contiguous static ping-pong SRAM buffer of
 * exact size H*W*3 + (H/2)*(W/2)*C0 (72.00 KiB Face-S, 84.00 KiB Face-M/L, 120.00 KiB Animal-M/L)
 * plus 4,096 B NMS detection array + 1,542 B Flash/LUT tables (77.51 / 89.51 / 125.51 KiB Working Arena).
 *
 * Supports:
 *   1. Portable Scalar ANSI-C11 (`use_pie_simd = 0`)
 *   2. Arena-Gated 128-bit PIE INT8 Vector SIMD via ESP-NN (`use_pie_simd = 1`), reusing only the
 *      live free gap inside the static ping-pong arena (0 B extra SRAM allocation!).
 */
#include <esp_nn_defs.h>

/* Declare ONLY the pure-integer ESP32-S3 PIE SIMD entrypoints from esp-nn (zero float prototypes) */
void esp_nn_conv_s8_esp32s3(
    const data_dims_t *input_dims, const int8_t *input_data,
    const data_dims_t *filter_dims, const int8_t *filter_data,
    const int32_t *bias, const data_dims_t *output_dims, int8_t *output_data,
    const conv_params_t *conv_params, const quant_data_t *quant_data
);
int esp_nn_get_conv_scratch_size_esp32s3(
    const data_dims_t *input_dims, const data_dims_t *filter_dims,
    const data_dims_t *output_dims, const conv_params_t *conv_params
);
void esp_nn_set_conv_scratch_buf_esp32s3(const void *buf);

void esp_nn_depthwise_conv_s8_esp32s3(
    const data_dims_t *input_dims, const int8_t *input_data,
    const data_dims_t *filter_dims, const int8_t *filter_data,
    const int32_t *bias, const data_dims_t *output_dims, int8_t *output_data,
    const dw_conv_params_t *conv_params, const quant_data_t *quant_data
);
int esp_nn_get_depthwise_conv_scratch_size_esp32s3(
    const data_dims_t *input_dims, const data_dims_t *filter_dims,
    const data_dims_t *output_dims, const dw_conv_params_t *conv_params
);
void esp_nn_set_depthwise_conv_scratch_buf_esp32s3(const void *buf);

void esp_nn_add_elementwise_s8_esp32s3(
    const int8_t *input1_data, const int8_t *input2_data,
    const int32_t input1_offset, const int32_t input2_offset,
    const int32_t input1_mult, const int32_t input2_mult,
    const int32_t input1_shift, const int32_t input2_shift,
    const int32_t left_shift, int8_t *output,
    const int32_t out_offset, const int32_t out_mult, const int32_t out_shift,
    const int32_t activation_min, const int32_t activation_max, const int32_t size
);

#define FOCUSTINY_STRICT_NO_FLOAT 1
#include "pure_int_core.h"
#include "focustiny_esp32s3_runner.h"
#include "flash_rodata_weights.h"

/* Read-only per-channel quantization metadata in Flash (.rodata), 0 B SRAM */
#define QMETA_INIT16(v) v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v
#define QMETA_INIT256(v) \
    QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v), \
    QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v), \
    QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v), \
    QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v), QMETA_INIT16(v)

static const int32_t FT_FLASH_BIAS_ZERO[256] __attribute__((aligned(16))) = { QMETA_INIT256(0) };
static const int32_t FT_FLASH_MULT_Q31[256]  __attribute__((aligned(16))) = { QMETA_INIT256(1073741824) };
static const int8_t  FT_FLASH_RSHIFT_I8[256] __attribute__((aligned(16))) = { QMETA_INIT256(7) };
static const int32_t FT_FLASH_SHIFT_NEG[256] __attribute__((aligned(16))) = { QMETA_INIT256(-7) };

static union {
    FTDetInt dets[146];
    uint8_t  raw[4096];
} g_dets_scratch __attribute__((aligned(16))); /* Exact 4,096 B (4.00 KiB) accounted NMS detection array */

const FTBenchModelSpec FT_BENCH_MODELS[8] = {
    {"FocusFace-S_128x96",     128,  96, 12, 24, 40, 64,  88, 32, 1, 10, 1,  73728u},
    {"FocusFace-M_128x96",     128,  96, 16, 24, 48, 80, 112, 32, 1, 10, 1,  86016u},
    {"FocusFace-M_ROI_96x64",   96,  64, 16, 24, 48, 80, 112, 32, 1, 10, 1,  43008u},
    {"FocusFace-L_128x96",     128,  96, 16, 32, 56, 96, 128, 48, 1, 10, 1,  86016u},
    {"FocusFace-L_ROI_96x64",   96,  64, 16, 32, 56, 96, 128, 48, 1, 10, 1,  43008u},
    {"FocusAnimal-M_160x128",  160, 128, 12, 24, 40, 80, 128, 32, 4,  4, 1, 122880u},
    {"FocusAnimal-L_160x128",  160, 128, 12, 24, 48, 96, 160, 32, 4,  4, 1, 122880u},
    {"FocusAnimal-L_ROI_96x96", 96,  96, 12, 24, 48, 96, 160, 32, 4,  4, 1,  55296u},
};

static inline size_t align16_up(size_t x) { return (x + 15u) & ~((size_t)15u); }
static inline size_t align16_dn(size_t x) { return x & ~((size_t)15u); }

static uint32_t lcg_next_u32(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

static uint32_t fnv1a_bytes_i8(const int8_t *buf, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)buf[i];
        h *= 16777619u;
    }
    return h;
}

const uint8_t *ft_esp32s3_get_flash_src_rgb(size_t *len_out) {
    if (len_out) *len_out = sizeof(FT_FLASH_SRC_RGB);
    return FT_FLASH_SRC_RGB;
}

static uint32_t run_q8_vec_fnv(uint8_t *work_buf, int sw, int sh, int dw, int dh, uint32_t seed) {
    size_t sn = (size_t)sw * (size_t)sh * 3u;
    size_t dn = (size_t)dw * (size_t)dh * 3u;
    uint8_t *s_u8 = work_buf;
    int8_t *d_i8 = (int8_t *)(work_buf + ((sn + 63u) & ~((size_t)63u)));
    uint32_t st = seed;
    for (size_t i = 0; i < sn; i++) s_u8[i] = (uint8_t)((lcg_next_u32(&st) >> 16) & 0xFFu);
    ft_area_resize_q8_u8_to_i8(s_u8, sw, sh, 0, 0, sw, sh, d_i8, dw, dh, -128);
    return fnv1a_bytes_i8(d_i8, dn);
}

void ft_esp32s3_verify_vectors(FTVectorCheck *out, uint8_t *work_buf_900k) {
    /* Reproduces the exact same test vectors as test_vectors/fixed_point_test_vectors.json on target Xtensa LX7 silicon! */
    int8_t *dst_i8 = (int8_t *)(work_buf_900k + 65536);
    uint32_t st;

    /* 1) All 3 Q8 area-resize vectors (384x288, 500x375, 640x427 -> 128x96) */
    out->q8_3x_fnv1a    = run_q8_vec_fnv(work_buf_900k, 384, 288, 128, 96, 12345u);
    out->q8_39x_fnv1a   = run_q8_vec_fnv(work_buf_900k, 500, 375, 128, 96, 54321u);
    out->q8_aniso_fnv1a = run_q8_vec_fnv(work_buf_900k, 640, 427, 128, 96, 99991u);

    /* 2) Q16 ROI bilinear 160x120 crop(20,15,40,30) -> 96x64 (identical to fixed_point_test_vectors.json!) */
    st = 77777u;
    for (size_t i = 0; i < 160u * 120u * 3u; i++) work_buf_900k[i] = (uint8_t)((lcg_next_u32(&st) >> 16) & 0xFFu);
    ft_roi_resize_q16_u8_to_i8(work_buf_900k, 160, 120, 20, 15, 40, 30, dst_i8, 96, 64, -128);
    out->q16_roi_fnv1a = fnv1a_bytes_i8(dst_i8, 96u * 64u * 3u);

    /* 3) INT8xINT8->INT32 Conv3x3 + Q31 shift + ReLU */
    {
        int8_t in_t[8 * 8 * 4];
        int8_t wt[6 * 9 * 4];
        int32_t bias[6] = {120, -80, 0, 250, -300, 45};
        int32_t mult[6] = {1 << 29, 3 << 28, 5 << 27, 7 << 27, 9 << 27, 11 << 27};
        int8_t rshift[6] = {6, 6, 6, 6, 6, 6};
        int8_t out_t[4 * 4 * 6];
        st = 314159u;
        for (int i = 0; i < 8 * 8 * 4; i++) in_t[i] = (int8_t)((int32_t)((lcg_next_u32(&st) >> 24) & 0x7Fu) - 64);
        for (int i = 0; i < 6 * 9 * 4; i++) wt[i] = (int8_t)((int32_t)((lcg_next_u32(&st) >> 24) & 0x3Fu) - 32);
        ft_conv_stem3x3_i8(in_t, 8, 8, 4, -12, wt, bias, mult, rshift, out_t, 4, 4, 6, 2, -128, 1);
        out->conv3x3_fnv1a = fnv1a_bytes_i8(out_t, 96u);
    }

    /* 4) Q15 sigmoid LUT, Q16 exp LUT, isqrt32 & Q4 64-bit integer NMS */
    {
        int32_t sig_in[9]   = {-32768, -16384, -6144, -2048, 0, 2048, 6144, 16384, 32768};
        uint16_t sig_exp[9] = {11u, 589u, 5978u, 12371u, 16384u, 20397u, 26790u, 32179u, 32757u};
        int32_t exp_in[7]   = {-16384, -8192, -4096, 0, 4096, 12288, 20480};
        uint32_t exp_exp[7] = {1200u, 8870u, 24112u, 65543u, 178165u, 1316407u, 9726405u};
        uint32_t lut_ok = 1u;
        for (int i = 0; i < 9; i++) if (ft_sigmoid_q15(sig_in[i]) != sig_exp[i]) lut_ok = 0u;
        for (int i = 0; i < 7; i++) if (ft_exp_q16(exp_in[i]) != exp_exp[i]) lut_ok = 0u;
        out->sigmoid_exp_check_ok = lut_ok;

        uint32_t sq_in[7]  = {0u, 1u, 255u, 32768u, 1048576u, 536870912u, 1073741824u};
        uint32_t sq_exp[7] = {0u, 1u,  15u,   181u,    1024u,     23170u,      32768u};
        uint32_t ok = 1u;
        for (int i = 0; i < 7; i++) {
            if (ft_isqrt32(sq_in[i]) != sq_exp[i]) ok = 0u;
        }
        out->isqrt_check_ok = ok;

        FTDetInt dets[4] = {
            {160, 160, 640, 640, {0, 0, 0, 0}, 28000, 0, 0, 0},
            {192, 184, 656, 648, {0, 0, 0, 0}, 24000, 0, 0, 0},
            {800, 200, 1200, 700, {0, 0, 0, 0}, 22000, 0, 0, 0},
            {176, 176, 624, 624, {0, 0, 0, 0}, 19000, 0, 1, 0}
        };
        int kept = ft_nms_int(dets, 4, 13107u);
        out->nms_kept = (uint32_t)kept;
        out->nms_s0 = dets[0].score_q15;
        out->nms_s1 = dets[1].score_q15;
        out->nms_s2 = dets[2].score_q15;
    }
}

/* Arena-Gated 3x3 RGB Stem wrapper: reuses the idle 4,096 B accounted NMS detection array during Phase 1 (0 B extra SRAM!) */
static void run_stem3x3_gated(
    const int8_t *in, int ih, int iw, int32_t in_zp,
    const int8_t *w, int8_t *out, int oh, int ow, int oc, int stride, int32_t out_zp, int relu,
    int use_pie, void *scratch_ptr, size_t scratch_cap,
    uint32_t *max_reused, uint32_t *max_naive
) {
    if (use_pie) {
        data_dims_t in_d  = {iw, ih, 3, 1};
        data_dims_t fil_d = {3, 3, 3, oc};
        data_dims_t out_d = {ow, oh, oc, 1};
        conv_params_t cp;
        cp.in_offset = -in_zp;
        cp.out_offset = out_zp;
        cp.stride.width = stride; cp.stride.height = stride;
        cp.padding.width = 1; cp.padding.height = 1;
        cp.dilation.width = 1; cp.dilation.height = 1;
        cp.activation.min = relu ? out_zp : -128;
        cp.activation.max = 127;
        quant_data_t qd = { (int32_t *)FT_FLASH_SHIFT_NEG, (int32_t *)FT_FLASH_MULT_Q31 };

        int req = esp_nn_get_conv_scratch_size_esp32s3(&in_d, &fil_d, &out_d, &cp);
        if (req > 0 && (uint32_t)req > *max_naive) *max_naive = (uint32_t)req;
        if (req >= 0 && (size_t)req + 64u <= scratch_cap) {
            if ((uint32_t)req > *max_reused) *max_reused = (uint32_t)req;
            esp_nn_set_conv_scratch_buf_esp32s3(scratch_ptr);
            esp_nn_conv_s8_esp32s3(&in_d, in, &fil_d, w, FT_FLASH_BIAS_ZERO, &out_d, out, &cp, &qd);
            return;
        }
    }
    ft_conv_stem3x3_i8(in, ih, iw, 3, in_zp, w, FT_FLASH_BIAS_ZERO, FT_FLASH_MULT_Q31, FT_FLASH_RSHIFT_I8, out, oh, ow, oc, stride, out_zp, relu);
}

/* Arena-Gated Depthwise 3x3 wrapper: dispatches ESP-NN 128-bit PIE SIMD iff scratch fits inside [scratch_ptr..scratch_cap] */
static void run_dw3x3_gated(
    const int8_t *in, int ih, int iw, int ch, int32_t in_zp,
    const int8_t *w, int8_t *out, int oh, int ow, int stride, int32_t out_zp, int relu,
    int use_pie, void *scratch_ptr, size_t scratch_cap,
    uint32_t *max_reused, uint32_t *max_naive
) {
    if (use_pie) {
        data_dims_t in_d  = {iw, ih, ch, 1};
        data_dims_t fil_d = {3, 3, 1, ch};
        data_dims_t out_d = {ow, oh, ch, 1};
        dw_conv_params_t cp;
        cp.in_offset = -in_zp;
        cp.out_offset = out_zp;
        cp.ch_mult = 1;
        cp.stride.width = stride; cp.stride.height = stride;
        cp.padding.width = 1; cp.padding.height = 1;
        cp.dilation.width = 1; cp.dilation.height = 1;
        cp.activation.min = relu ? out_zp : -128;
        cp.activation.max = 127;
        quant_data_t qd = { (int32_t *)FT_FLASH_SHIFT_NEG, (int32_t *)FT_FLASH_MULT_Q31 };

        int req = esp_nn_get_depthwise_conv_scratch_size_esp32s3(&in_d, &fil_d, &out_d, &cp);
        if (req > 0 && (uint32_t)req > *max_naive) *max_naive = (uint32_t)req;
        if (req >= 0 && (size_t)req + 64u <= scratch_cap) {
            if ((uint32_t)req > *max_reused) *max_reused = (uint32_t)req;
            esp_nn_set_depthwise_conv_scratch_buf_esp32s3(scratch_ptr);
            esp_nn_depthwise_conv_s8_esp32s3(&in_d, in, &fil_d, w, FT_FLASH_BIAS_ZERO, &out_d, out, &cp, &qd);
            return;
        }
    }
    ft_conv_dw3x3_i8(in, ih, iw, ch, in_zp, w, FT_FLASH_BIAS_ZERO, FT_FLASH_MULT_Q31, FT_FLASH_RSHIFT_I8, out, oh, ow, stride, out_zp, relu);
}

/* Arena-Gated Pointwise 1x1 wrapper: dispatches ESP-NN 128-bit PIE SIMD iff scratch fits inside [scratch_ptr..scratch_cap] */
static void run_pw1x1_gated(
    const int8_t *in, int ih, int iw, int ic, int32_t in_zp,
    const int8_t *w, int8_t *out, int oc, int32_t out_zp, int relu,
    int use_pie, void *scratch_ptr, size_t scratch_cap,
    uint32_t *max_reused, uint32_t *max_naive
) {
    if (use_pie) {
        data_dims_t in_d  = {iw, ih, ic, 1};
        data_dims_t fil_d = {1, 1, ic, oc};
        data_dims_t out_d = {iw, ih, oc, 1};
        conv_params_t cp;
        cp.in_offset = -in_zp;
        cp.out_offset = out_zp;
        cp.stride.width = 1; cp.stride.height = 1;
        cp.padding.width = 0; cp.padding.height = 0;
        cp.dilation.width = 1; cp.dilation.height = 1;
        cp.activation.min = relu ? out_zp : -128;
        cp.activation.max = 127;
        quant_data_t qd = { (int32_t *)FT_FLASH_SHIFT_NEG, (int32_t *)FT_FLASH_MULT_Q31 };

        int req = esp_nn_get_conv_scratch_size_esp32s3(&in_d, &fil_d, &out_d, &cp);
        if (req > 0 && (uint32_t)req > *max_naive) *max_naive = (uint32_t)req;
        if (req >= 0 && (size_t)req + 64u <= scratch_cap) {
            if ((uint32_t)req > *max_reused) *max_reused = (uint32_t)req;
            esp_nn_set_conv_scratch_buf_esp32s3(scratch_ptr);
            esp_nn_conv_s8_esp32s3(&in_d, in, &fil_d, w, FT_FLASH_BIAS_ZERO, &out_d, out, &cp, &qd);
            return;
        }
    }
    ft_conv_pw1x1_i8(in, ih * iw, ic, in_zp, w, FT_FLASH_BIAS_ZERO, FT_FLASH_MULT_Q31, FT_FLASH_RSHIFT_I8, out, oc, out_zp, relu);
}

static void run_add_relu_gated(
    const int8_t *a, int32_t a_zp, const int8_t *b, int32_t b_zp,
    int8_t *out, int32_t out_zp, int n, int use_pie
) {
    if (use_pie) {
        esp_nn_add_elementwise_s8_esp32s3(
            a, b, -a_zp, -b_zp,
            1073741824, 1073741824, 0, 0, 1,
            out, out_zp, 1073741824, 0, out_zp, 127, n
        );
        return;
    }
    ft_add_relu_i8(a, a_zp, 1073741824, 0, b, b_zp, 1073741824, 0, out, out_zp, n);
}

/* Advance Flash weight offset across layers so XIP Flash + DCache stream realistic distinct weights */
static inline const int8_t *next_flash_w(size_t *w_off, size_t bytes) {
    if (*w_off + bytes > sizeof(FT_FLASH_WEIGHTS)) {
        *w_off = 0;
    }
    const int8_t *p = FT_FLASH_WEIGHTS + (*w_off);
    *w_off = align16_up(*w_off + bytes);
    if (*w_off >= sizeof(FT_FLASH_WEIGHTS)) *w_off = 0;
    return p;
}

int ft_esp32s3_bench_model(
    const FTBenchModelSpec *m,
    int8_t *arena,
    size_t arena_size,
    const uint8_t *src_rgb,
    int use_pie_simd,
    int resize_mode,
    int iters,
    uint32_t (*get_cycles_fn)(void),
    uint64_t (*get_time_us_fn)(void),
    FTBenchResult *out
) {
    int w2 = m->in_w / 2, h2 = m->in_h / 2;
    int w4 = m->in_w / 4, h4 = m->in_h / 4;
    int w8 = m->in_w / 8, h8 = m->in_h / 8;
    int w16 = m->in_w / 16, h16 = m->in_h / 16;
    int w32 = m->in_w / 32, h32 = m->in_h / 32;

    size_t sz_in   = (size_t)m->in_w * (size_t)m->in_h * 3u;
    size_t sz_stem = (size_t)w2 * (size_t)h2 * (size_t)m->c0;
    if (sz_in + sz_stem != m->exact_arena_bytes || arena_size < m->exact_arena_bytes) {
        out->layout_ok = 0;
        return -1;
    }

    /* Pin persistent multi-scale tensors from the TOP of the single static arena downward */
    size_t top_p3 = align16_dn(m->exact_arena_bytes - (size_t)w8 * (size_t)h8 * (size_t)m->c2);
    size_t top_p4 = align16_dn(top_p3 - (size_t)w16 * (size_t)h16 * (size_t)m->c3);
    size_t top_f5 = align16_dn(top_p4 - (size_t)w32 * (size_t)h32 * (size_t)m->cn);
    size_t top_f4 = align16_dn(top_f5 - (size_t)w16 * (size_t)h16 * (size_t)m->cn);
    size_t top_f3 = align16_dn(top_f4 - (size_t)w8 * (size_t)h8 * (size_t)m->cn);

    /* Bottom ping-pong & head buffers */
    int max_c_p3 = (m->c2 > m->cn) ? m->c2 : m->cn;
    size_t sz_pp = align16_up((size_t)w8 * (size_t)h8 * (size_t)max_c_p3);
    if ((size_t)w16 * (size_t)h16 * (size_t)m->c3 > sz_pp) sz_pp = align16_up((size_t)w16 * (size_t)h16 * (size_t)m->c3);
    if ((size_t)w32 * (size_t)h32 * (size_t)m->c4 > sz_pp) sz_pp = align16_up((size_t)w32 * (size_t)h32 * (size_t)m->c4);

    int obj_c = (m->num_cls > 1) ? 2 : 1;
    size_t off_ping = 0;
    size_t off_pong = sz_pp;
    size_t off_cls  = off_pong + sz_pp;
    size_t off_obj  = align16_up(off_cls + (size_t)w8 * (size_t)h8 * (size_t)m->num_cls);
    size_t off_box  = align16_up(off_obj + (size_t)w8 * (size_t)h8 * (size_t)obj_c);
    size_t off_kps  = align16_up(off_box + (size_t)w8 * (size_t)h8 * 4u);
    size_t off_scratch_lo = align16_up(off_kps + (size_t)w8 * (size_t)h8 * (size_t)m->num_kps_ch);

    if (off_scratch_lo > top_f3) {
        out->layout_ok = 0;
        return -2;
    }

    /* Compute exact MACs */
    uint32_t macs = 0;
    macs += (uint32_t)(h2 * w2 * m->c0 * 3 * 9);
    macs += (uint32_t)(h4 * w4 * m->c0 * 9 + h4 * w4 * m->c0 * m->c1);
    macs += (uint32_t)(h8 * w8 * m->c1 * 9 + h8 * w8 * m->c1 * m->c2);
    macs += (uint32_t)(h8 * w8 * m->c2 * 9 + h8 * w8 * m->c2 * m->c2);
    macs += (uint32_t)(h16 * w16 * m->c2 * 9 + h16 * w16 * m->c2 * m->c3);
    macs += 2u * (uint32_t)(h16 * w16 * m->c3 * 9 + h16 * w16 * m->c3 * m->c3);
    macs += (uint32_t)(h32 * w32 * m->c3 * 9 + h32 * w32 * m->c3 * m->c4);
    macs += 2u * (uint32_t)(h32 * w32 * m->c4 * 9 + h32 * w32 * m->c4 * m->c4);
    macs += (uint32_t)(h32 * w32 * m->c4 * m->cn);
    macs += (uint32_t)(h16 * w16 * m->c3 * m->cn + h16 * w16 * (m->cn * 9 + m->cn * m->cn));
    macs += (uint32_t)(h8 * w8 * m->c2 * m->cn + h8 * w8 * (m->cn * 9 + m->cn * m->cn));
    int hs[3] = {h8, h16, h32}, ws[3] = {w8, w16, w32};
    int head_branches = m->decoupled ? 2 : 1;
    for (int s = 0; s < 3; s++) {
        uint32_t hw = (uint32_t)(hs[s] * ws[s]);
        macs += (uint32_t)head_branches * hw * (uint32_t)(m->cn * 9 + m->cn * m->cn);
        macs += hw * (uint32_t)m->cn * (uint32_t)(m->num_cls + obj_c + 4 + m->num_kps_ch);
    }

    FTDetInt *dets = g_dets_scratch.dets;
    uint32_t max_reused = 0, max_naive = 0;
    int last_kept = 0;

    uint64_t t0_us = get_time_us_fn();
    uint32_t c0_cy = get_cycles_fn();
    uint64_t total_cycles = 0;

    for (int it = 0; it < iters; it++) {
        uint32_t cy_start = get_cycles_fn();
        size_t w_off = 0;

        /* Phase 1: Input [0..sz_in) + Stem [sz_in..exact_arena_bytes) == 100% Peak Arena! */
        const uint8_t *src_ptr = src_rgb ? src_rgb : FT_FLASH_SRC_RGB;
        int8_t *in_i8    = arena;
        int8_t *stem_out = arena + sz_in;
        if (resize_mode == 1) {
            ft_area_resize_q8_u8_to_i8(src_ptr, m->in_w * 2, m->in_h * 2, 0, 0, m->in_w * 2, m->in_h * 2, in_i8, m->in_w, m->in_h, -128);
        } else if (resize_mode == 2) {
            ft_roi_resize_q16_u8_to_i8(src_ptr, m->in_w * 2, m->in_h * 2, 0, 0, m->in_w * 2, m->in_h * 2, in_i8, m->in_w, m->in_h, -128);
        }
        run_stem3x3_gated(
            in_i8, m->in_h, m->in_w, -128,
            next_flash_w(&w_off, (size_t)m->c0 * 27u),
            stem_out, h2, w2, m->c0, 2, -128, 1,
            use_pie_simd, g_dets_scratch.raw, sizeof(g_dets_scratch.raw),
            &max_reused, &max_naive
        );

        /* Phase 2: Stage 1 (in_i8 [0..sz_in) is now dead!) */
        int8_t *s1_dw = arena;
        size_t sz_s1_dw = align16_up((size_t)h4 * (size_t)w4 * (size_t)m->c0);
        run_dw3x3_gated(
            stem_out, h2, w2, m->c0, -128,
            next_flash_w(&w_off, (size_t)m->c0 * 9u),
            s1_dw, h4, w4, 2, -128, 1,
            use_pie_simd, arena + sz_s1_dw, sz_in - sz_s1_dw,
            &max_reused, &max_naive
        );
        /* stem_out [sz_in..exact_arena_bytes) is now dead! */
        int8_t *s1_pw = arena + sz_s1_dw;
        size_t sz_s1_pw = align16_up((size_t)h4 * (size_t)w4 * (size_t)m->c1);
        run_pw1x1_gated(
            s1_dw, h4, w4, m->c0, -128,
            next_flash_w(&w_off, (size_t)m->c0 * (size_t)m->c1),
            s1_pw, m->c1, -128, 1,
            use_pie_simd, s1_pw + sz_s1_pw, m->exact_arena_bytes - (sz_s1_dw + sz_s1_pw),
            &max_reused, &max_naive
        );

        /* Phase 3: Stage 2 (P3) -> p3_save pinned at top_p3 */
        int8_t *p3_save = arena + top_p3;
        int8_t *p4_save = arena + top_p4;
        int8_t *f5_save = arena + top_f5;
        int8_t *f4_save = arena + top_f4;
        int8_t *f3_save = arena + top_f3;
        int8_t *ping    = arena + off_ping;
        int8_t *pong    = arena + off_pong;
        void   *pie_sc  = arena + off_scratch_lo;
        size_t  pie_cap = top_f3 - off_scratch_lo;

        /* Copy/place s1_pw -> s2_dw without overlapping s1_pw ([sz_s1_dw .. sz_s1_dw + sz_s1_pw)):
         * write s2_dw into p3_save temporarily (size h8*w8*c1 <= h8*w8*c2)! */
        run_dw3x3_gated(
            s1_pw, h4, w4, m->c1, -128,
            next_flash_w(&w_off, (size_t)m->c1 * 9u),
            p3_save, h8, w8, 2, -128, 1,
            use_pie_simd, s1_pw + sz_s1_pw, top_p3 - (sz_s1_dw + sz_s1_pw),
            &max_reused, &max_naive
        );
        /* Now s1_pw is dead! Move s2_dw from p3_save -> pong, then PW1x1 pong -> p3_save */
        memcpy(pong, p3_save, (size_t)h8 * (size_t)w8 * (size_t)m->c1);
        run_pw1x1_gated(
            pong, h8, w8, m->c1, -128,
            next_flash_w(&w_off, (size_t)m->c1 * (size_t)m->c2),
            p3_save, m->c2, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_dw3x3_gated(
            p3_save, h8, w8, m->c2, -128,
            next_flash_w(&w_off, (size_t)m->c2 * 9u),
            pong, h8, w8, 1, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_pw1x1_gated(
            pong, h8, w8, m->c2, -128,
            next_flash_w(&w_off, (size_t)m->c2 * (size_t)m->c2),
            ping, m->c2, 0, 0,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_add_relu_gated(p3_save, -128, ping, 0, p3_save, -128, h8 * w8 * m->c2, use_pie_simd);

        /* Phase 4: Stage 3 (P4) -> p4_save pinned at top_p4 */
        run_dw3x3_gated(
            p3_save, h8, w8, m->c2, -128,
            next_flash_w(&w_off, (size_t)m->c2 * 9u),
            pong, h16, w16, 2, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_pw1x1_gated(
            pong, h16, w16, m->c2, -128,
            next_flash_w(&w_off, (size_t)m->c2 * (size_t)m->c3),
            p4_save, m->c3, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        for (int b = 0; b < 2; b++) {
            run_dw3x3_gated(
                p4_save, h16, w16, m->c3, -128,
                next_flash_w(&w_off, (size_t)m->c3 * 9u),
                pong, h16, w16, 1, -128, 1,
                use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
            );
            run_pw1x1_gated(
                pong, h16, w16, m->c3, -128,
                next_flash_w(&w_off, (size_t)m->c3 * (size_t)m->c3),
                ping, m->c3, 0, 0,
                use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
            );
            run_add_relu_gated(p4_save, -128, ping, 0, p4_save, -128, h16 * w16 * m->c3, use_pie_simd);
        }

        /* Phase 5: Stage 4 (P5) */
        run_dw3x3_gated(
            p4_save, h16, w16, m->c3, -128,
            next_flash_w(&w_off, (size_t)m->c3 * 9u),
            pong, h32, w32, 2, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_pw1x1_gated(
            pong, h32, w32, m->c3, -128,
            next_flash_w(&w_off, (size_t)m->c3 * (size_t)m->c4),
            ping, m->c4, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        for (int b = 0; b < 2; b++) {
            run_dw3x3_gated(
                ping, h32, w32, m->c4, -128,
                next_flash_w(&w_off, (size_t)m->c4 * 9u),
                pong, h32, w32, 1, -128, 1,
                use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
            );
            /* Write PW output into f3_save (unused during Stage 4 and >= h32*w32*c4), disjoint from pong! */
            run_pw1x1_gated(
                pong, h32, w32, m->c4, -128,
                next_flash_w(&w_off, (size_t)m->c4 * (size_t)m->c4),
                f3_save, m->c4, 0, 0,
                use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
            );
            run_add_relu_gated(ping, -128, f3_save, 0, ping, -128, h32 * w32 * m->c4, use_pie_simd);
        }

        /* Phase 6: FPN Top-Down */
        run_pw1x1_gated(
            ping, h32, w32, m->c4, -128,
            next_flash_w(&w_off, (size_t)m->c4 * (size_t)m->cn),
            f5_save, m->cn, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        ft_upsample2x_nearest_i8(f5_save, h32, w32, m->cn, ping);
        run_pw1x1_gated(
            p4_save, h16, w16, m->c3, -128,
            next_flash_w(&w_off, (size_t)m->c3 * (size_t)m->cn),
            pong, m->cn, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_add_relu_gated(pong, -128, ping, -128, ping, -128, h16 * w16 * m->cn, use_pie_simd);
        run_dw3x3_gated(
            ping, h16, w16, m->cn, -128,
            next_flash_w(&w_off, (size_t)m->cn * 9u),
            pong, h16, w16, 1, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_pw1x1_gated(
            pong, h16, w16, m->cn, -128,
            next_flash_w(&w_off, (size_t)m->cn * (size_t)m->cn),
            f4_save, m->cn, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );

        ft_upsample2x_nearest_i8(f4_save, h16, w16, m->cn, ping);
        run_pw1x1_gated(
            p3_save, h8, w8, m->c2, -128,
            next_flash_w(&w_off, (size_t)m->c2 * (size_t)m->cn),
            pong, m->cn, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_add_relu_gated(pong, -128, ping, -128, ping, -128, h8 * w8 * m->cn, use_pie_simd);
        run_dw3x3_gated(
            ping, h8, w8, m->cn, -128,
            next_flash_w(&w_off, (size_t)m->cn * 9u),
            pong, h8, w8, 1, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );
        run_pw1x1_gated(
            pong, h8, w8, m->cn, -128,
            next_flash_w(&w_off, (size_t)m->cn * (size_t)m->cn),
            f3_save, m->cn, -128, 1,
            use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive
        );

        /* Phase 7: Decoupled Heads + Pure-Integer Q15/Q16 LUT Decode + Q4 64-bit NMS */
        int8_t *fpns[3] = {f3_save, f4_save, f5_save};
        int strides[3] = {8, 16, 32};
        int8_t *cls_b = arena + off_cls;
        int8_t *obj_b = arena + off_obj;
        int8_t *box_b = arena + off_box;
        int8_t *kps_b = arena + off_kps;
        int nd = 0;

        for (int s = 0; s < 3; s++) {
            int gh = hs[s], gw = ws[s];
            /* Branch 0: Classification & Objectness */
            run_dw3x3_gated(fpns[s], gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * 9u), pong, gh, gw, 1, -128, 1, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);
            run_pw1x1_gated(pong, gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * (size_t)m->cn), ping, m->cn, -128, 1, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);
            run_pw1x1_gated(ping, gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * (size_t)m->num_cls), cls_b, m->num_cls, 0, 0, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);
            run_pw1x1_gated(ping, gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * (size_t)obj_c),     obj_b, obj_c,     0, 0, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);
            /* Branch 1: Decoupled Box & Eye Regression */
            if (head_branches > 1) {
                run_dw3x3_gated(fpns[s], gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * 9u), pong, gh, gw, 1, -128, 1, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);
                run_pw1x1_gated(pong, gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * (size_t)m->cn), ping, m->cn, -128, 1, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);
            }
            run_pw1x1_gated(ping, gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * 4u),                    box_b, 4,             0, 0, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);
            run_pw1x1_gated(ping, gh, gw, m->cn, -128, next_flash_w(&w_off, (size_t)m->cn * (size_t)m->num_kps_ch), kps_b, m->num_kps_ch, 0, 0, use_pie_simd, pie_sc, pie_cap, &max_reused, &max_naive);

            nd = ft_decode_scale_int8(
                cls_b, 0, 65536, obj_b, 0, 65536, box_b, 0, 65536, kps_b, 0, 65536,
                gh, gw, strides[s], m->num_cls, m->num_kps_ch, 11469u, dets, 128, nd
            );
        }
        last_kept = ft_nms_int(dets, nd, 13107u);
        uint32_t cy_end = get_cycles_fn();
        total_cycles += (uint64_t)(cy_end - cy_start);
    }

    (void)c0_cy;
    uint64_t el_us = get_time_us_fn() - t0_us;
    out->macs = macs;
    out->arena_bytes = (uint32_t)m->exact_arena_bytes;
    out->work_sram_bytes = (uint32_t)(m->exact_arena_bytes + 5638u);
    out->avg_us = (uint32_t)((el_us + (uint64_t)(iters / 2)) / (uint64_t)iters);
    out->avg_cycles = (uint32_t)((total_cycles + (uint64_t)(iters / 2)) / (uint64_t)iters);
    out->max_pie_scratch_reused_bytes = max_reused;
    out->naive_unconstrained_pie_scratch_bytes = max_naive;
    out->dets_kept = last_kept;
    out->layout_ok = 1;
    return 0;
}
