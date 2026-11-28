# Q4_K asm GEMM (`GGML_CPU_Q4K_GEMM=asm`)

## What it does

The repacked Q4_K 8x8 GEMM (i8mm) is written in intrinsics in stock. With `GGML_CPU_Q4K_GEMM=asm` the dispatched kernel is an inline asm superblock kernel, and whole groups of eight activation rows go through an 8-row tile that loads each weight vector once for both 4-row panels. A trailing 4-row panel keeps the 4-row kernel. Unset, the intrinsics kernel runs, which is stock's code.

Two later values build on it: `t8` adds eight SMMLA chains in flight in the quants pass, and `t8pdtc` adds a precomputed side table for batched decode at 32 to 128 rows. Both are part of the [combined runtime](combined-runtime.md).

The asm path is compiled on aarch64 with i8mm and without SVE (where stock could take its SVE256 branch).

Files: `ggml/src/ggml-cpu/arch/arm/repack.cpp`.

## Measured result

Hardware: NVIDIA DGX Spark (GB10). Kernel alone, one Cortex-A725 core: 1.18x against the intrinsics kernel.

Runtime, Qwen3-8B Q4_K_M, against stock (the whole September runtime, as in [tq2_0-repack.md](tq2_0-repack.md)):

| | Against stock |
|---|---|
| Prompt, 512 tokens | 1.41x |
| 16 parallel sequences | 1.31x (3 repeats) |
| 64 parallel sequences | 1.32x |
| Decode, one sequence | 1.01x |

Exactness: byte-identical. `tests/test-repack-q4_K-head.cpp` checks the asm 4-row kernel and the 8-row tile against the intrinsics kernel, byte for byte, for every row count residue.

## Reproduce

```sh
./build/bin/test-repack-q4_K-head
GGML_CPU_Q4K_GEMM=asm ./build/bin/llama-bench -m qwen3-8b-q4_k_m.gguf -p 512 -n 128
```
