# TQ2_0 repack for aarch64 (`GGML_CPU_TQ2_REPACK=on`, `GGML_CPU_TQ2_KERNEL=new`)

## What it does

Stock llama.cpp has no repacked layout for TQ2_0, so every TQ2_0 matmul runs the row-by-row `vec_dot`. With `GGML_CPU_TQ2_REPACK=on`, TQ2_0 weights whose row count is a multiple of 8 are repacked at load into 8-row interleaved blocks, and matmuls on them run a GEMV/GEMM pair: an 8x4 kernel on dotprod cores and an 8x8 kernel on i8mm cores, with a two-row path for short groups.

`GGML_CPU_TQ2_KERNEL=new` (needs the repack) replaces the kernel's shift-and-mask unpack of the 2-bit codes with a mask-only unpack (3 AND and 1 USHR per 16 code bytes instead of 3 USHR and 3 AND). Both forms feed the same codes to the same dot products in the same order, so the integer sums are the same.

Files: `ggml/src/ggml-cpu/repack.cpp`, `ggml/src/ggml-cpu/arch/arm/repack.cpp`, `ggml/src/ggml-cpu/tq2-kernel.h`.

## Measured result

Hardware: NVIDIA DGX Spark (GB10), Arm Cortex-X925 cores. BitNet b1.58 2B4T, TQ2_0. `llama-bench`. The numbers are for the whole September runtime of this line against stock: the repack, the expert GEMM ([mmid-expert-gemm.md](mmid-expert-gemm.md)), the Q4_K GEMM ([q4k-asm-gemm.md](q4k-asm-gemm.md)) and some scheduling changes that are in the tree but not listed as features (the reproduction line below sets them).

| | Against stock |
|---|---|
| Prompt, 512 tokens | 2.68x (one run, re-measure pending) |
| 16 parallel sequences | 2.12x (one call) |
| 64 parallel sequences | 2.02x (one call) |
| Decode, one sequence | 1.00x |

The mask-only unpack alone, kernel only, one core, cache-resident: 1.28x on Cortex-X925, 1.19x on Cortex-A725, 1.65x on Apple M1. It has no end-to-end measurement of its own.

Exactness: byte-identical to stock. The repacked GEMM computes the same integer sums and the same per-block float fold as `ggml_vec_dot_tq2_0_q8_K`. `tests/test-repack-tq2_0.cpp` checks the repacked path against the un-repacked one and `tests/test-tq2_0-kernel-switch.cpp` checks the two unpacks against each other.

## Reproduce

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16
cmake --build build -j --target llama-bench test-repack-tq2_0 test-tq2_0-kernel-switch

./build/bin/llama-bench -m bitnet-b1.58-2b4t-tq2_0.gguf -p 512 -n 128
GGML_CPU_TQ2_REPACK=on GGML_CPU_TQ2_KERNEL=new GGML_CPU_MMID_GEMM=safe GGML_CPU_Q4K_GEMM=asm GGML_CPU_F32_NC=on \
GGML_CPU_ROWS_FLATTEN=on GGML_CPU_BCAST_SCALAR=on GGML_CPU_SUMROWS_PAR=on GGML_CPU_BARRIER_RUN=on GGML_CPU_PSCHED=on \
GGML_CPU_MM_PARQUANT=on GGML_CPU_MM_STATIC1=on GGML_CPU_MM_DISPATCH=on \
  ./build/bin/llama-bench -m bitnet-b1.58-2b4t-tq2_0.gguf -p 512 -n 128

GGML_CPU_TQ2_REPACK=on ./build/bin/test-repack-tq2_0
GGML_CPU_TQ2_REPACK=on ./build/bin/test-tq2_0-kernel-switch
```

Upstream pull request 27589 adds a different TQ2_0 path; this one has not been compared against it.
