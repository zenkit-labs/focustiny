# FocusTiny Target-MCU Pure-Integer Benchmark (ESP32-S3R8, 240 MHz Dual-Core Xtensa LX7 + 128-Bit PIE SIMD)

Self-contained PlatformIO firmware reproducing **Section IV-F** and **Table VII** of the FocusTiny IEEE paper on a physical **ESP32-S3R8** target microcontroller (`240 MHz` dual-core Xtensa LX7 + 128-bit PIE vector SIMD, `16 MB` SPI Flash @ `80 MHz` XIP, `8 MB` Octal PSRAM):

- **Strict Zero-FP Verification (`-O3 -DFOCUSTINY_STRICT_NO_FLOAT`):** Compiles `pure_int_core.c` (`8,990 B` `.text+.rodata`, `0 B` `.data/.bss`, `2,832` Xtensa instructions) and `focustiny_esp32s3_runner.c` (`6,066` instructions) with **0 hardware floating-point instructions** and **0 soft-FP helper symbols**, verified via `xtensa-esp32s3-elf-objdump -d` and `xtensa-esp32s3-elf-nm`.
- **Bit-Exact Silicon Test Vectors:** Verifies FNV-1a32 checksum parity on silicon against Python and Apple M4 (`824386159`, `3536636377`, `1816522344` on Q8 box-area resize; `1716012149` on Q16 `96×64` ROI bilinear; `3876315377` on Q31 `3×3` conv; exact Q15 `sigmoid`, Q16 `exp`, `isqrt32`, and 64-bit cross-multiplied Q4 NMS).
- **Arena-Gated 128-Bit PIE Dispatch (`0 B` Extra Heap in 1-Core Mode):** Dispatches `ESP-NN` 128-bit PIE kernels strictly when their scratch requirement fits inside the unused tail of the static on-chip internal SRAM ping-pong arena (`esp_ptr_internal == true`), preventing `108.5–180.5 KiB` unconstrained padding spikes on non-16-aligned widths.
- **1-Core (`1C`) vs. 2-Core (`2C`, `esp_nn_dual_core_enable`) + Internal SRAM vs. External 80 MHz Octal PSRAM Spill:** Benchmarks scalar 0-FP ANSI-C, 1-core PIE SIMD, 2-core PIE SIMD (Core 0 + Core 1 with exact internal SRAM delta accounting), software Q8/Q16 resize E2E latency, and Octal PSRAM spill slowdown, emitting a complete machine-readable JSON block (`../results/esp32s3_silicon_results.json`) over USB-CDC serial.

## Build, Zero-FP Disassembly Audit & Flash

```bash
cd mcu_esp32s3

# 1. Cross-compile with xtensa-esp32s3-elf-gcc -O3:
pio run -e esp32s3

# 2. Audit Xtensa object files for 0 hardware-FP instructions & 0 soft-FP symbols:
~/.platformio/packages/toolchain-xtensa-esp-elf/bin/xtensa-esp-elf-nm -u .pio/build/esp32s3/src/pure_int_core.c.o
~/.platformio/packages/toolchain-xtensa-esp-elf/bin/xtensa-esp-elf-objdump -d .pio/build/esp32s3/src/pure_int_core.c.o | grep -E "\.(s|d)\b|wfr|rfr" || echo "0 FP instructions verified"

# 3. Flash to an ESP32-S3R8 DevKitC-1 board and capture JSON output:
pio run -e esp32s3 -t upload
pio device monitor -b 115200
```
