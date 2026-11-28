# MoE expert GEMM (`GGML_CPU_MMID_GEMM=safe`)

## What it does

Stock runs the repacked MUL_MAT_ID (the MoE expert matmul) as one GEMV per routed row: an expert that receives 40 rows streams its weights 40 times. With `GGML_CPU_MMID_GEMM=safe`, the rows of each expert are packed into 4-row groups and run through the repacked GEMM, so the weights stream once per group. Work is dealt as (expert, row group) items from a shared counter, with padded groups and work stealing.

`safe` batches only where the GEMM is byte-identical to the GEMV it replaces: TQ2_0 experts and Q4_K experts at interleave 8 on aarch64 through `ggml_gemm_q4_K_8x8_q8_K_gemvorder`, a GEMM written to reproduce the GEMV's float fold order. Q5_K, Q6_K and Q2_K experts stay on the GEMV. `GGML_CPU_MMID_GEMM=on` batches every eligible type and is faster but not byte-identical; it is there to measure the cost of exactness.

Files: `ggml/src/ggml-cpu/repack.cpp`, `ggml/src/ggml-cpu/arch/arm/repack.cpp`, `ggml/src/ggml-cpu/mmid-gemm.h`.

## Measured result

Hardware: NVIDIA DGX Spark (GB10), Arm Cortex-X925 cores. `llama-bench` and `llama-batched-bench`, against stock, one call each. As for [tq2_0-repack.md](tq2_0-repack.md), these are numbers for the whole September runtime (the reproduction line is the one in that note).

| Model | Decode, one sequence | Prompt, 512 tokens | 64 parallel sequences |
|---|---|---|---|
| Maple preview (TQ2_0 experts, Q4_K head) | 1.31x | 1.89x | 1.85x |
| Qwen3-30B-A3B Q4_K_M (after the identity fix) | | 1.78x | 1.67x |

Exactness: byte-identical to stock with `safe`. `tests/test-mmid-gemm-switch.cpp`, `tests/test-repack-mul-mat-id.cpp` and `tests/test-repack-q4_K-mmid-order.cpp` check the batched path against the per-row GEMV.

## Reproduce

```sh
GGML_CPU_MMID_GEMM=safe GGML_CPU_TQ2_REPACK=on ./build/bin/llama-bench -m maple-preview-tq2_0.gguf -p 512 -n 128
GGML_CPU_MMID_GEMM=safe ./build/bin/test-mmid-gemm-switch
```
