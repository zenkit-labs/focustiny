#ifndef FOCUSTINY_ESP32S3_RUNNER_H
#define FOCUSTINY_ESP32S3_RUNNER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *name;
    int in_w, in_h;
    int c0, c1, c2, c3, c4, cn;
    int num_cls, num_kps_ch;
    int decoupled;
    size_t exact_arena_bytes;
} FTBenchModelSpec;

typedef struct {
    uint32_t macs;
    uint32_t arena_bytes;
    uint32_t work_sram_bytes;
    uint32_t avg_us;
    uint32_t avg_cycles;
    uint32_t max_pie_scratch_reused_bytes;
    uint32_t naive_unconstrained_pie_scratch_bytes;
    int dets_kept;
    int layout_ok;
} FTBenchResult;

typedef struct {
    uint32_t q8_3x_fnv1a;
    uint32_t q8_39x_fnv1a;
    uint32_t q8_aniso_fnv1a;
    uint32_t q16_roi_fnv1a;
    uint32_t conv3x3_fnv1a;
    uint32_t sigmoid_exp_check_ok;
    uint32_t isqrt_check_ok;
    uint32_t nms_kept;
    uint32_t nms_s0, nms_s1, nms_s2;
} FTVectorCheck;

extern const FTBenchModelSpec FT_BENCH_MODELS[8];

const uint8_t *ft_esp32s3_get_flash_src_rgb(size_t *len_out);

void ft_esp32s3_verify_vectors(FTVectorCheck *out, uint8_t *work_buf_900k);

/*
 * resize_mode:
 *   0 = ISP line-buffer pre-streamed into arena[0..sz_in) (pure model + decode + NMS)
 *   1 = Software Q8 INTER_AREA resize from src_rgb + model + decode + NMS
 *   2 = Software Q16 bilinear ROI resize from src_rgb + model + decode + NMS
 */
int ft_esp32s3_bench_model(
    const FTBenchModelSpec *m,
    int8_t *arena_16b_aligned,
    size_t arena_size,
    const uint8_t *src_rgb,
    int use_pie_simd,
    int resize_mode,
    int iters,
    uint32_t (*get_cycles_fn)(void),
    uint64_t (*get_time_us_fn)(void),
    FTBenchResult *out
);

#ifdef __cplusplus
}
#endif

#endif
