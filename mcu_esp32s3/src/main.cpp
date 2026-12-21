#include <Arduino.h>
#include <string.h>
#include <esp_chip_info.h>
#include <esp_flash.h>
#include <esp_heap_caps.h>
#include <esp_memory_utils.h>
#include <esp_psram.h>
#include <esp_task_wdt.h>
#include <esp_timer.h>
#include <esp_cpu.h>
#include <esp_nn_multicore.h>

#include "focustiny_esp32s3_runner.h"

SET_LOOP_TASK_STACK_SIZE(32768);

static uint32_t read_ccount(void) {
    return (uint32_t)esp_cpu_get_cycle_count();
}

static uint64_t read_time_us(void) {
    return (uint64_t)esp_timer_get_time();
}

static FTVectorCheck g_vec = {0};
static FTBenchResult g_scalar_isp[8];
static FTBenchResult g_pie_1c_isp[8];
static FTBenchResult g_pie_1c_q8[8];
static FTBenchResult g_pie_1c_q16[8];
static FTBenchResult g_pie_2c_isp[8];
static FTBenchResult g_pie_2c_q16[8];
static size_t g_dual_core_extra_internal_bytes[8] = {0};
static size_t g_dual_core_peak_extra_internal_bytes = 0;
static int g_dual_core_active_verified = 0;

static FTBenchResult g_psram_pie_1c_face_l;
static FTBenchResult g_psram_pie_2c_face_l;
static FTBenchResult g_psram_pie_1c_animal_l;
static FTBenchResult g_psram_pie_2c_animal_l;
static FTBenchResult g_psram_scalar_face_l;
static int g_has_psram_spill_test = 0;

static uint32_t g_flash_size_bytes = 0;
static size_t g_psram_size_bytes = 0;
static size_t g_free_internal_before = 0;
static size_t g_largest_internal_block = 0;
static int g_all_internal_verified = 1;

static void print_json_report(void) {
    esp_chip_info_t chip;
    esp_chip_info(&chip);

    Serial.println("\n=== [FOCUSTINY_ESP32S3_REPORT_BEGIN] ===");
    Serial.println("{");
    Serial.printf("  \"target_mcu\": \"ESP32-S3R8 (Xtensa LX7 Dual-Core @ 240 MHz + 128-bit PIE SIMD)\",\n");
    Serial.printf("  \"chip_revision\": %d,\n", (int)chip.revision);
    Serial.printf("  \"cpu_cores\": %d,\n", (int)chip.cores);
    Serial.printf("  \"cpu_freq_mhz\": %u,\n", (unsigned)getCpuFrequencyMhz());
    Serial.printf("  \"flash_size_bytes\": %u,\n", (unsigned)g_flash_size_bytes);
    Serial.printf("  \"psram_enabled_bytes\": %u,\n", (unsigned)g_psram_size_bytes);
    Serial.printf("  \"internal_sram_audit\": {\n");
    Serial.printf("    \"free_internal_8bit_bytes_at_boot\": %u,\n", (unsigned)g_free_internal_before);
    Serial.printf("    \"largest_contiguous_internal_8bit_block_bytes\": %u,\n", (unsigned)g_largest_internal_block);
    Serial.printf("    \"largest_contiguous_internal_8bit_block_kib\": %.2f,\n", (double)g_largest_internal_block / 1024.0);
    Serial.printf("    \"all_arenas_strictly_in_onchip_internal_sram\": %s,\n", g_all_internal_verified ? "true" : "false");
    Serial.printf("    \"dual_core_worker_active_verified\": %s,\n", g_dual_core_active_verified ? "true" : "false");
    Serial.printf("    \"dual_core_peak_extra_internal_sram_bytes\": %u,\n", (unsigned)g_dual_core_peak_extra_internal_bytes);
    Serial.printf("    \"dual_core_peak_extra_internal_sram_kib\": %.2f\n", (double)g_dual_core_peak_extra_internal_bytes / 1024.0);
    Serial.printf("  },\n");
    Serial.printf("  \"target_silicon_test_vectors\": {\n");
    Serial.printf("    \"q8_int3x_384x288_to_128x96_fnv1a32\": %u,\n", (unsigned)g_vec.q8_3x_fnv1a);
    Serial.printf("    \"q8_same_aspect_500x375_to_128x96_fnv1a32\": %u,\n", (unsigned)g_vec.q8_39x_fnv1a);
    Serial.printf("    \"q8_aniso_640x427_to_128x96_fnv1a32\": %u,\n", (unsigned)g_vec.q8_aniso_fnv1a);
    Serial.printf("    \"q16_roi_bilinear_96x64_fnv1a32\": %u,\n", (unsigned)g_vec.q16_roi_fnv1a);
    Serial.printf("    \"conv3x3_q31_relu_fnv1a32\": %u,\n", (unsigned)g_vec.conv3x3_fnv1a);
    Serial.printf("    \"sigmoid_q15_and_exp_q16_exact_match\": %s,\n", g_vec.sigmoid_exp_check_ok ? "true" : "false");
    Serial.printf("    \"isqrt32_exact_match\": %s,\n", g_vec.isqrt_check_ok ? "true" : "false");
    Serial.printf("    \"q4_nms_kept\": %u,\n", (unsigned)g_vec.nms_kept);
    Serial.printf("    \"q4_nms_scores\": [%u, %u, %u]\n", (unsigned)g_vec.nms_s0, (unsigned)g_vec.nms_s1, (unsigned)g_vec.nms_s2);
    Serial.printf("  },\n");
    Serial.printf("  \"benchmarks_onchip_sram\": {\n");
    for (int i = 0; i < 8; i++) {
        const FTBenchResult &sc  = g_scalar_isp[i];
        const FTBenchResult &p1  = g_pie_1c_isp[i];
        const FTBenchResult &p1_8 = g_pie_1c_q8[i];
        const FTBenchResult &p1_q = g_pie_1c_q16[i];
        const FTBenchResult &p2  = g_pie_2c_isp[i];
        const FTBenchResult &p2_q = g_pie_2c_q16[i];
        double sc_ms   = (double)sc.avg_us / 1000.0;
        double p1_ms   = (double)p1.avg_us / 1000.0;
        double p1_8_ms = (double)p1_8.avg_us / 1000.0;
        double p1_q_ms = (double)p1_q.avg_us / 1000.0;
        double p2_ms   = (double)p2.avg_us / 1000.0;
        double p2_q_ms = (double)p2_q.avg_us / 1000.0;
        Serial.printf("    \"%s\": {\n", FT_BENCH_MODELS[i].name);
        Serial.printf("      \"macs\": %u,\n", (unsigned)sc.macs);
        Serial.printf("      \"act_arena_bytes\": %u,\n", (unsigned)sc.arena_bytes);
        Serial.printf("      \"act_arena_kib\": %.2f,\n", (double)sc.arena_bytes / 1024.0);
        Serial.printf("      \"work_sram_1c_kib\": %.2f,\n", (double)sc.work_sram_bytes / 1024.0);
        Serial.printf("      \"dual_core_extra_sram_bytes\": %u,\n", (unsigned)g_dual_core_extra_internal_bytes[i]);
        Serial.printf("      \"work_sram_2c_total_kib\": %.2f,\n", (double)(sc.work_sram_bytes + g_dual_core_extra_internal_bytes[i]) / 1024.0);
        Serial.printf("      \"layout_ok\": %s,\n", (sc.layout_ok && p1.layout_ok && p2.layout_ok) ? "true" : "false");
        Serial.printf("      \"scalar_1c_ansi_c_0fp_ms\": %.2f,\n", sc_ms);
        Serial.printf("      \"scalar_1c_ansi_c_0fp_cycles\": %u,\n", (unsigned)sc.avg_cycles);
        Serial.printf("      \"pie_1c_isp_streamed_0fp_ms\": %.2f,\n", p1_ms);
        Serial.printf("      \"pie_1c_isp_streamed_0fp_fps\": %.2f,\n", p1_ms > 0.0 ? (1000.0 / p1_ms) : 0.0);
        Serial.printf("      \"pie_1c_isp_streamed_0fp_cycles\": %u,\n", (unsigned)p1.avg_cycles);
        Serial.printf("      \"pie_1c_e2e_q8area_0fp_ms\": %.2f,\n", p1_8_ms);
        Serial.printf("      \"pie_1c_e2e_q16roi_0fp_ms\": %.2f,\n", p1_q_ms);
        Serial.printf("      \"pie_1c_e2e_q16roi_0fp_fps\": %.2f,\n", p1_q_ms > 0.0 ? (1000.0 / p1_q_ms) : 0.0);
        Serial.printf("      \"pie_2c_isp_streamed_0fp_ms\": %.2f,\n", p2_ms);
        Serial.printf("      \"pie_2c_isp_streamed_0fp_fps\": %.2f,\n", p2_ms > 0.0 ? (1000.0 / p2_ms) : 0.0);
        Serial.printf("      \"pie_2c_e2e_q16roi_0fp_ms\": %.2f,\n", p2_q_ms);
        Serial.printf("      \"pie_2c_e2e_q16roi_0fp_fps\": %.2f,\n", p2_q_ms > 0.0 ? (1000.0 / p2_q_ms) : 0.0);
        Serial.printf("      \"pie_1c_speedup_over_scalar_x\": %.2f,\n", p1_ms > 0.0 ? (sc_ms / p1_ms) : 0.0);
        Serial.printf("      \"pie_2c_speedup_over_1c_x\": %.2f,\n", p2_ms > 0.0 ? (p1_ms / p2_ms) : 0.0);
        Serial.printf("      \"pie_2c_speedup_over_scalar_x\": %.2f,\n", p2_ms > 0.0 ? (sc_ms / p2_ms) : 0.0);
        Serial.printf("      \"pie_scratch_reused_inside_arena_bytes\": %u,\n", (unsigned)p1.max_pie_scratch_reused_bytes);
        Serial.printf("      \"naive_unconstrained_esp_nn_peak_scratch_bytes\": %u\n", (unsigned)p1.naive_unconstrained_pie_scratch_bytes);
        Serial.printf("    }%s\n", (i < 7) ? "," : "");
    }
    Serial.printf("  }%s\n", g_has_psram_spill_test ? "," : "");
    if (g_has_psram_spill_test) {
        double ps_fl_1c = (double)g_psram_pie_1c_face_l.avg_us / 1000.0;
        double in_fl_1c = (double)g_pie_1c_isp[3].avg_us / 1000.0;
        double ps_fl_2c = (double)g_psram_pie_2c_face_l.avg_us / 1000.0;
        double in_fl_2c = (double)g_pie_2c_isp[3].avg_us / 1000.0;
        double ps_sc    = (double)g_psram_scalar_face_l.avg_us / 1000.0;
        double in_sc    = (double)g_scalar_isp[3].avg_us / 1000.0;
        double ps_al_1c = (double)g_psram_pie_1c_animal_l.avg_us / 1000.0;
        double in_al_1c = (double)g_pie_1c_isp[6].avg_us / 1000.0;
        double ps_al_2c = (double)g_psram_pie_2c_animal_l.avg_us / 1000.0;
        double in_al_2c = (double)g_pie_2c_isp[6].avg_us / 1000.0;
        Serial.printf("  \"external_psram_spill_comparison\": {\n");
        Serial.printf("    \"focusface_l_1c_internal_sram_ms\": %.2f,\n", in_fl_1c);
        Serial.printf("    \"focusface_l_1c_external_psram_ms\": %.2f,\n", ps_fl_1c);
        Serial.printf("    \"focusface_l_1c_psram_slowdown_x\": %.2f,\n", in_fl_1c > 0.0 ? (ps_fl_1c / in_fl_1c) : 0.0);
        Serial.printf("    \"focusface_l_2c_internal_sram_ms\": %.2f,\n", in_fl_2c);
        Serial.printf("    \"focusface_l_2c_external_psram_ms\": %.2f,\n", ps_fl_2c);
        Serial.printf("    \"focusface_l_2c_psram_slowdown_x\": %.2f,\n", in_fl_2c > 0.0 ? (ps_fl_2c / in_fl_2c) : 0.0);
        Serial.printf("    \"focusface_l_scalar_internal_sram_ms\": %.2f,\n", in_sc);
        Serial.printf("    \"focusface_l_scalar_external_psram_ms\": %.2f,\n", ps_sc);
        Serial.printf("    \"focusanimal_l_1c_internal_sram_ms\": %.2f,\n", in_al_1c);
        Serial.printf("    \"focusanimal_l_1c_external_psram_ms\": %.2f,\n", ps_al_1c);
        Serial.printf("    \"focusanimal_l_1c_psram_slowdown_x\": %.2f,\n", in_al_1c > 0.0 ? (ps_al_1c / in_al_1c) : 0.0);
        Serial.printf("    \"focusanimal_l_2c_internal_sram_ms\": %.2f,\n", in_al_2c);
        Serial.printf("    \"focusanimal_l_2c_external_psram_ms\": %.2f,\n", ps_al_2c);
        Serial.printf("    \"focusanimal_l_2c_psram_slowdown_x\": %.2f\n", in_al_2c > 0.0 ? (ps_al_2c / in_al_2c) : 0.0);
        Serial.printf("  }\n");
    }
    Serial.println("}");
    Serial.println("=== [FOCUSTINY_ESP32S3_REPORT_END] ===");
}

static void run_timed_yielding(
    const FTBenchModelSpec *m, int8_t *arena, size_t req, const uint8_t *src_rgb,
    int use_pie, int resize_mode, int warmup_n, int timed_n, FTBenchResult *out
) {
    FTBenchResult tmp = {0};
    if (resize_mode == 0) {
        ft_esp32s3_bench_model(m, arena, req, src_rgb, use_pie, 1, 1, read_ccount, read_time_us, &tmp);
        delay(2);
    }
    for (int w = 0; w < warmup_n; w++) {
        ft_esp32s3_bench_model(m, arena, req, src_rgb, use_pie, resize_mode, 1, read_ccount, read_time_us, &tmp);
        delay(2);
    }
    uint64_t sum_us = 0, sum_cy = 0;
    for (int t = 0; t < timed_n; t++) {
        ft_esp32s3_bench_model(m, arena, req, src_rgb, use_pie, resize_mode, 1, read_ccount, read_time_us, &tmp);
        sum_us += tmp.avg_us;
        sum_cy += tmp.avg_cycles;
        delay(2);
    }
    *out = tmp;
    out->avg_us = (uint32_t)((sum_us + (uint64_t)(timed_n / 2)) / (uint64_t)timed_n);
    out->avg_cycles = (uint32_t)((sum_cy + (uint64_t)(timed_n / 2)) / (uint64_t)timed_n);
}

void setup() {
    setCpuFrequencyMhz(240);
    esp_task_wdt_config_t twdt_cfg = {
        .timeout_ms = 60000,
        .idle_core_mask = (1u << 0) | (1u << 1),
        .trigger_panic = false
    };
    esp_task_wdt_reconfigure(&twdt_cfg);

    Serial.begin(115200);
    delay(1500);

    esp_flash_get_size(NULL, &g_flash_size_bytes);
#ifdef BOARD_HAS_PSRAM
    g_psram_size_bytes = esp_psram_get_size();
#else
    g_psram_size_bytes = 0;
#endif

    g_free_internal_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_largest_internal_block = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    Serial.println("[BOOT] FocusTiny ESP32-S3 1-Core + 2-Core PIE SIMD Silicon Benchmark starting...");

    /* 1) Verify ALL bit-exact fixed-point test vectors on target Xtensa LX7 silicon! */
    {
        uint32_t caps = (g_psram_size_bytes > 0) ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        size_t vbytes = (g_psram_size_bytes > 0) ? 900000u : 100000u;
        uint8_t *vbuf = (uint8_t *)heap_caps_aligned_alloc(16, vbytes, caps);
        if (vbuf) {
            ft_esp32s3_verify_vectors(&g_vec, vbuf);
            heap_caps_free(vbuf);
        }
    }

    size_t src_len = 0;
    const uint8_t *flash_rgb = ft_esp32s3_get_flash_src_rgb(&src_len);
    uint8_t *ext_cam_frame = NULL;
    if (g_psram_size_bytes > 0 && src_len > 0) {
        ext_cam_frame = (uint8_t *)heap_caps_aligned_alloc(16, src_len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (ext_cam_frame) {
            memcpy(ext_cam_frame, flash_rgb, src_len);
        }
    }
    const uint8_t *active_src_rgb = ext_cam_frame ? ext_cam_frame : flash_rgb;

    /* 2) Single-Core (1C) + Dual-Core (2C, Core 0 + Core 1) On-Chip Internal SRAM Benchmarks! */
    for (int i = 0; i < 8; i++) {
        size_t req = FT_BENCH_MODELS[i].exact_arena_bytes;
        int8_t *arena = (int8_t *)heap_caps_aligned_alloc(16, req, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (!arena || !esp_ptr_internal(arena)) {
            g_all_internal_verified = 0;
            Serial.printf("[ERR] Failed internal SRAM alloc for %s (%u B)\n", FT_BENCH_MODELS[i].name, (unsigned)req);
            if (arena) heap_caps_free(arena);
            continue;
        }
        Serial.printf("[BENCH %d/8] %s (arena=%u B in on-chip SRAM @ %p)...\n", i + 1, FT_BENCH_MODELS[i].name, (unsigned)req, (void *)arena);

        /* 1-Core Strict Single-Arena Mode (0 B extra heap!) */
        run_timed_yielding(&FT_BENCH_MODELS[i], arena, req, active_src_rgb, 0, 0, 1, 3,  &g_scalar_isp[i]);
        run_timed_yielding(&FT_BENCH_MODELS[i], arena, req, active_src_rgb, 1, 0, 2, 10, &g_pie_1c_isp[i]);
        run_timed_yielding(&FT_BENCH_MODELS[i], arena, req, active_src_rgb, 1, 1, 1, 6,  &g_pie_1c_q8[i]);
        run_timed_yielding(&FT_BENCH_MODELS[i], arena, req, active_src_rgb, 1, 2, 1, 6,  &g_pie_1c_q16[i]);

        /* 2-Core Parallel Mode (Core 0 + Core 1 PIE SIMD) with exact per-model extra internal SRAM accounting! */
        size_t free_before_2c = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        esp_nn_dual_core_enable();
        if (esp_nn_dual_core_active()) g_dual_core_active_verified = 1;
        run_timed_yielding(&FT_BENCH_MODELS[i], arena, req, active_src_rgb, 1, 0, 2, 10, &g_pie_2c_isp[i]);
        run_timed_yielding(&FT_BENCH_MODELS[i], arena, req, active_src_rgb, 1, 2, 2, 10, &g_pie_2c_q16[i]);
        size_t free_during_2c = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        size_t extra_2c = (free_before_2c > free_during_2c) ? (free_before_2c - free_during_2c) : 0;
        g_dual_core_extra_internal_bytes[i] = extra_2c;
        if (extra_2c > g_dual_core_peak_extra_internal_bytes) g_dual_core_peak_extra_internal_bytes = extra_2c;
        esp_nn_dual_core_disable();

        Serial.printf("[DONE %d/8] %s -> 1C=%.2f ms (%.1f FPS) | 2C=%.2f ms (%.1f FPS, %.2fx, +%u B SRAM)\n",
                      i + 1, FT_BENCH_MODELS[i].name,
                      (double)g_pie_1c_isp[i].avg_us / 1000.0,
                      1000000.0 / (double)g_pie_1c_isp[i].avg_us,
                      (double)g_pie_2c_isp[i].avg_us / 1000.0,
                      1000000.0 / (double)g_pie_2c_isp[i].avg_us,
                      (double)g_pie_1c_isp[i].avg_us / (double)g_pie_2c_isp[i].avg_us,
                      (unsigned)extra_2c);

        heap_caps_free(arena);
    }

    /* 3) External Octal PSRAM Working-Arena Spill Comparison (1-Core & 2-Core)! */
    if (g_psram_size_bytes > 0) {
        size_t req_al = FT_BENCH_MODELS[6].exact_arena_bytes;
        int8_t *ps_arena = (int8_t *)heap_caps_aligned_alloc(16, req_al, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (ps_arena) {
            run_timed_yielding(&FT_BENCH_MODELS[3], ps_arena, FT_BENCH_MODELS[3].exact_arena_bytes, active_src_rgb, 1, 0, 2, 8, &g_psram_pie_1c_face_l);
            run_timed_yielding(&FT_BENCH_MODELS[3], ps_arena, FT_BENCH_MODELS[3].exact_arena_bytes, active_src_rgb, 0, 0, 1, 3, &g_psram_scalar_face_l);
            run_timed_yielding(&FT_BENCH_MODELS[6], ps_arena, req_al,                               active_src_rgb, 1, 0, 2, 8, &g_psram_pie_1c_animal_l);

            esp_nn_dual_core_enable();
            run_timed_yielding(&FT_BENCH_MODELS[3], ps_arena, FT_BENCH_MODELS[3].exact_arena_bytes, active_src_rgb, 1, 0, 2, 8, &g_psram_pie_2c_face_l);
            run_timed_yielding(&FT_BENCH_MODELS[6], ps_arena, req_al,                               active_src_rgb, 1, 0, 2, 8, &g_psram_pie_2c_animal_l);
            esp_nn_dual_core_disable();

            g_has_psram_spill_test = 1;
            heap_caps_free(ps_arena);
        }
    }

    if (ext_cam_frame) heap_caps_free(ext_cam_frame);

    print_json_report();
}

void loop() {
    delay(5000);
    print_json_report();
}
