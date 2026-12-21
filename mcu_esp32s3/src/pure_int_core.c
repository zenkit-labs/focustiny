/* Auto-generated pure-integer core: ZERO float/double allowed! */
#define FOCUSTINY_STRICT_NO_FLOAT 1
#include "pure_int_core.h"

const uint16_t FT_SIGMOID_Q15_LUT[257] = {
    11, 12, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22,
    23, 25, 26, 28, 30, 32, 34, 36, 38, 41, 43, 46,
    49, 52, 56, 59, 63, 67, 72, 76, 81, 86, 92, 98,
    104, 111, 118, 125, 133, 142, 151, 161, 171, 182, 194, 206,
    219, 233, 248, 264, 281, 299, 318, 338, 360, 383, 407, 433,
    461, 490, 521, 554, 589, 627, 666, 708, 753, 800, 851, 904,
    961, 1021, 1084, 1152, 1223, 1299, 1379, 1464, 1554, 1649, 1750, 1856,
    1969, 2088, 2213, 2346, 2486, 2633, 2789, 2952, 3124, 3306, 3496, 3696,
    3906, 4126, 4357, 4599, 4851, 5115, 5391, 5678, 5978, 6289, 6613, 6949,
    7297, 7658, 8031, 8416, 8813, 9221, 9641, 10072, 10513, 10964, 11424, 11894,
    12371, 12856, 13348, 13845, 14347, 14852, 15361, 15872, 16384, 16896, 17407, 17916,
    18421, 18923, 19420, 19912, 20397, 20874, 21344, 21804, 22255, 22696, 23127, 23547,
    23955, 24352, 24737, 25110, 25471, 25819, 26155, 26479, 26790, 27090, 27377, 27653,
    27917, 28169, 28411, 28642, 28862, 29072, 29272, 29462, 29644, 29816, 29979, 30135,
    30282, 30422, 30555, 30680, 30799, 30912, 31018, 31119, 31214, 31304, 31389, 31469,
    31545, 31616, 31684, 31747, 31807, 31864, 31917, 31968, 32015, 32060, 32102, 32141,
    32179, 32214, 32247, 32278, 32307, 32335, 32361, 32385, 32408, 32430, 32450, 32469,
    32487, 32504, 32520, 32535, 32549, 32562, 32574, 32586, 32597, 32607, 32617, 32626,
    32635, 32643, 32650, 32657, 32664, 32670, 32676, 32682, 32687, 32692, 32696, 32701,
    32705, 32709, 32712, 32716, 32719, 32722, 32725, 32727, 32730, 32732, 32734, 32736,
    32738, 32740, 32742, 32743, 32745, 32746, 32747, 32749, 32750, 32751, 32752, 32753,
    32754, 32755, 32756, 32756, 32757,
};

const uint32_t FT_EXP_Q16_LUT[257] = {
    1200, 1243, 1288, 1334, 1382, 1431, 1482, 1535, 1590, 1647, 1706, 1767,
    1830, 1896, 1964, 2034, 2107, 2182, 2260, 2341, 2425, 2512, 2601, 2694,
    2791, 2891, 2994, 3101, 3212, 3327, 3446, 3570, 3697, 3830, 3967, 4109,
    4256, 4408, 4566, 4729, 4898, 5073, 5255, 5443, 5638, 5839, 6048, 6265,
    6489, 6721, 6962, 7211, 7469, 7736, 8013, 8299, 8596, 8904, 9223, 9553,
    9894, 10248, 10615, 10995, 11388, 11796, 12218, 12655, 13108, 13577, 14063, 14566,
    15087, 15627, 16186, 16765, 17365, 17987, 18630, 19297, 19987, 20703, 21443, 22211,
    23005, 23828, 24681, 25564, 26479, 27426, 28408, 29424, 30477, 31568, 32697, 33867,
    35079, 36334, 37634, 38981, 40376, 41820, 43317, 44867, 46472, 48135, 49857, 51641,
    53489, 55403, 57385, 59439, 61565, 63768, 66050, 68413, 70861, 73397, 76023, 78743,
    81561, 84479, 87502, 90633, 93876, 97235, 100714, 104318, 108051, 111917, 115921, 120069,
    124365, 128815, 133425, 138199, 143144, 148266, 153571, 159066, 164757, 170653, 176759, 183084,
    189635, 196420, 203448, 210728, 218268, 226078, 234168, 242546, 251225, 260214, 269525, 279169,
    289158, 299505, 310222, 321322, 332819, 344728, 357063, 369839, 383073, 396780, 410977, 425682,
    440914, 456690, 473032, 489957, 507489, 525648, 544456, 563937, 584116, 605017, 626665, 649088,
    672313, 696370, 721287, 747096, 773828, 801517, 830196, 859902, 890671, 922540, 955550, 989741,
    1025156, 1061837, 1099831, 1139185, 1179947, 1222167, 1265898, 1311194, 1358110, 1406706, 1457040, 1509175,
    1563176, 1619108, 1677043, 1737050, 1799204, 1863582, 1930264, 1999332, 2070871, 2144970, 2221720, 2301217,
    2383558, 2468845, 2557184, 2648684, 2743458, 2841624, 2943301, 3048617, 3157701, 3270689, 3387719, 3508937,
    3634492, 3764540, 3899241, 4038761, 4183275, 4332959, 4487998, 4648586, 4814920, 4987205, 5165655, 5350490,
    5541938, 5740237, 5945632, 6158376, 6378732, 6606973, 6843380, 7088247, 7341876, 7604579, 7876683, 8158522,
    8450447, 8752817, 9066006, 9390402, 9726405,
};

int ft_decode_scale_int8(
    const int8_t *cls_t, int32_t cls_zp, int32_t cls_scale_q20,
    const int8_t *obj_t, int32_t obj_zp, int32_t obj_scale_q20,
    const int8_t *box_t, int32_t box_zp, int32_t box_scale_q20,
    const int8_t *kps_t, int32_t kps_zp, int32_t kps_scale_q20,
    int gh, int gw, int stride, int num_cls, int num_kps_ch,
    uint16_t score_thr_q15, FTDetInt *out_dets, int max_dets, int cur_dets
) {
    int hw = gh * gw;
    int dets = cur_dets;
    for (int y = 0; y < gh; y++) {
        for (int x = 0; x < gw; x++) {
            int idx = y * gw + x;
            /* obj logit in Q12 = ((q - zp) * scale_q20) >> 8 */
            int32_t obj_q12 = ((int32_t)obj_t[idx] - obj_zp) * obj_scale_q20 >> 8;
            uint16_t po = ft_sigmoid_q15(obj_q12);
            /* Fast integer lower-bound reject before scanning classes */
            if (po < score_thr_q15 && ((uint32_t)po * 32768u) < ((uint32_t)score_thr_q15 * score_thr_q15))
                continue;
            for (int c = 0; c < num_cls; c++) {
                int32_t cls_q12 = ((int32_t)cls_t[c * hw + idx] - cls_zp) * cls_scale_q20 >> 8;
                uint16_t pc = ft_sigmoid_q15(cls_q12);
                uint16_t sc = (uint16_t)ft_isqrt32((uint32_t)pc * (uint32_t)po);
                if (sc < score_thr_q15 || dets >= max_dets) continue;

                int32_t dx_q12 = ((int32_t)box_t[0 * hw + idx] - box_zp) * box_scale_q20 >> 8;
                int32_t dy_q12 = ((int32_t)box_t[1 * hw + idx] - box_zp) * box_scale_q20 >> 8;
                int32_t dw_q12 = ((int32_t)box_t[2 * hw + idx] - box_zp) * box_scale_q20 >> 8;
                int32_t dh_q12 = ((int32_t)box_t[3 * hw + idx] - box_zp) * box_scale_q20 >> 8;

                int32_t cx_q4 = (((x << 12) + dx_q12) * stride + 128) >> 8;
                int32_t cy_q4 = (((y << 12) + dy_q12) * stride + 128) >> 8;
                int32_t bw_q4 = (int32_t)(((uint64_t)ft_exp_q16(dw_q12) * (uint32_t)stride + 2048u) >> 12);
                int32_t bh_q4 = (int32_t)(((uint64_t)ft_exp_q16(dh_q12) * (uint32_t)stride + 2048u) >> 12);

                FTDetInt d;
                d.x1_q4 = cx_q4 - (bw_q4 >> 1);
                d.y1_q4 = cy_q4 - (bh_q4 >> 1);
                d.x2_q4 = cx_q4 + (bw_q4 >> 1);
                d.y2_q4 = cy_q4 + (bh_q4 >> 1);
                d.score_q15 = sc;
                d.eye_vis_q15 = 32768u;
                d.cls_id = (uint8_t)c;
                d.suppressed = 0;

                if (kps_t && num_kps_ch >= 4) {
                    for (int k = 0; k < 4; k++) {
                        int32_t kd_q12 = ((int32_t)kps_t[k * hw + idx] - kps_zp) * kps_scale_q20 >> 8;
                        int32_t base = (k & 1) ? y : x;
                        d.eye_q4[k] = (((base << 12) + kd_q12) * stride + 128) >> 8;
                    }
                } else {
                    d.eye_q4[0] = d.eye_q4[1] = d.eye_q4[2] = d.eye_q4[3] = 0;
                }
                out_dets[dets++] = d;
            }
        }
    }
    return dets;
}

void ft_conv_stem3x3_i8(
    const int8_t *in, int ih, int iw, int ic, int32_t in_zp,
    const int8_t *w, const int32_t *bias, const int32_t *mult_q31, const int8_t *rshift,
    int8_t *out, int oh, int ow, int oc, int stride, int32_t out_zp, int relu
) {
    /* NHWC layout for compact cache locality */
    for (int oy = 0; oy < oh; oy++) {
        int iy0 = oy * stride - 1;
        for (int ox = 0; ox < ow; ox++) {
            int ix0 = ox * stride - 1;
            int8_t *op = out + (oy * ow + ox) * oc;
            for (int c = 0; c < oc; c++) {
                int32_t acc = bias[c];
                const int8_t *wc = w + c * 9 * ic;
                for (int ky = 0; ky < 3; ky++) {
                    int iy = iy0 + ky;
                    if (iy < 0 || iy >= ih) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int ix = ix0 + kx;
                        if (ix < 0 || ix >= iw) continue;
                        const int8_t *ip = in + (iy * iw + ix) * ic;
                        const int8_t *wk = wc + (ky * 3 + kx) * ic;
                        for (int ci = 0; ci < ic; ci++) {
                            acc += ((int32_t)ip[ci] - in_zp) * (int32_t)wk[ci];
                        }
                    }
                }
                int32_t q = ft_mul_q31_shift(acc, mult_q31[c], rshift[c]) + out_zp;
                if (relu && q < out_zp) q = out_zp;
                op[c] = ft_sat_i8(q);
            }
        }
    }
}

void ft_conv_dw3x3_i8(
    const int8_t *in, int ih, int iw, int c, int32_t in_zp,
    const int8_t *w, const int32_t *bias, const int32_t *mult_q31, const int8_t *rshift,
    int8_t *out, int oh, int ow, int stride, int32_t out_zp, int relu
) {
    for (int oy = 0; oy < oh; oy++) {
        int iy0 = oy * stride - 1;
        for (int ox = 0; ox < ow; ox++) {
            int ix0 = ox * stride - 1;
            int8_t *op = out + (oy * ow + ox) * c;
            for (int ch = 0; ch < c; ch++) {
                int32_t acc = bias[ch];
                const int8_t *wc = w + ch * 9;
                for (int ky = 0; ky < 3; ky++) {
                    int iy = iy0 + ky;
                    if (iy < 0 || iy >= ih) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int ix = ix0 + kx;
                        if (ix < 0 || ix >= iw) continue;
                        int32_t v = (int32_t)in[(iy * iw + ix) * c + ch] - in_zp;
                        acc += v * (int32_t)wc[ky * 3 + kx];
                    }
                }
                int32_t q = ft_mul_q31_shift(acc, mult_q31[ch], rshift[ch]) + out_zp;
                if (relu && q < out_zp) q = out_zp;
                op[ch] = ft_sat_i8(q);
            }
        }
    }
}

void ft_conv_pw1x1_i8(
    const int8_t *in, int hw, int ic, int32_t in_zp,
    const int8_t *w, const int32_t *bias, const int32_t *mult_q31, const int8_t *rshift,
    int8_t *out, int oc, int32_t out_zp, int relu
) {
    for (int p = 0; p < hw; p++) {
        const int8_t *ip = in + p * ic;
        int8_t *op = out + p * oc;
        for (int co = 0; co < oc; co++) {
            int32_t acc = bias[co];
            const int8_t *wc = w + co * ic;
            for (int ci = 0; ci < ic; ci++) {
                acc += ((int32_t)ip[ci] - in_zp) * (int32_t)wc[ci];
            }
            int32_t q = ft_mul_q31_shift(acc, mult_q31[co], rshift[co]) + out_zp;
            if (relu && q < out_zp) q = out_zp;
            op[co] = ft_sat_i8(q);
        }
    }
}

void ft_add_relu_i8(
    const int8_t *a, int32_t a_zp, int32_t a_m, int8_t a_s,
    const int8_t *b, int32_t b_zp, int32_t b_m, int8_t b_s,
    int8_t *out, int32_t out_zp, int n
) {
    for (int i = 0; i < n; i++) {
        int32_t qa = ft_mul_q31_shift((int32_t)a[i] - a_zp, a_m, a_s);
        int32_t qb = ft_mul_q31_shift((int32_t)b[i] - b_zp, b_m, b_s);
        int32_t q = qa + qb + out_zp;
        if (q < out_zp) q = out_zp;
        out[i] = ft_sat_i8(q);
    }
}

void ft_upsample2x_nearest_i8(
    const int8_t *in, int ih, int iw, int c, int8_t *out
) {
    int ow = iw * 2;
    for (int y = 0; y < ih; y++) {
        for (int x = 0; x < iw; x++) {
            const int8_t *sp = in + (y * iw + x) * c;
            memcpy(out + ((2 * y) * ow + (2 * x)) * c, sp, (size_t)c);
            memcpy(out + ((2 * y) * ow + (2 * x + 1)) * c, sp, (size_t)c);
            memcpy(out + ((2 * y + 1) * ow + (2 * x)) * c, sp, (size_t)c);
            memcpy(out + ((2 * y + 1) * ow + (2 * x + 1)) * c, sp, (size_t)c);
        }
    }
}

void ft_area_resize_q8_kernel(
    const uint8_t *src, int sw, int sh,
    int rx0, int ry0, int rw, int rh,
    int8_t *dst, int dw, int dh,
    int32_t in_zp
) {
    ft_area_resize_q8_u8_to_i8(src, sw, sh, rx0, ry0, rw, rh, dst, dw, dh, in_zp);
}
