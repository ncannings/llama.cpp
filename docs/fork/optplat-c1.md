# Expert-major MoE prefill (`GGML_CPU_OPTPLAT_C1=on`)

## What it does

Four changes to the repacked MUL_MAT_ID with Q8_K activations (Q4_K and Q6_K experts), on top of the expert GEMM ([mmid-expert-gemm.md](mmid-expert-gemm.md)):

- `group`: expert-major work items. Up to 32 of an expert's rows are packed into contiguous 4-row panels and run through one GEMM call, so the expert's weights stream once for all of them.
- `pf`: 32 KiB L2 software prefetch of the weight stream ahead of every 8-column chunk.
- `kq4`: a rewritten Q4_K kernel in the GEMV's fold order.
- `kq6`: a Q6_K row-pair kernel for grouped Q6_K experts.

`GGML_CPU_OPTPLAT_C1=on` turns on all four; a comma list (`group,pf,kq4,kq6`) turns on the parts named. It does not help DeepSeek V4, whose experts are MXFP4.

Files: `ggml/src/ggml-cpu/repack.cpp`.

## Measured result

Hardware: NVIDIA DGX Spark (GB10), 5 Cortex-X925 cores. Qwen3-30B-A3B Q4_K_M, prompt processing, 24 paired rounds with the switch off and on, same binary, on top of the combined runtime.

| | Switch on against off |
|---|---|
| Prompt, 24 paired rounds | about 1.25x (lower quartile 1.13x) |
| Prompt, 128 tokens (confirmation run) | 1.208x |
| Decode | 1.00x (tie) |

This was measured against the build without C1, not against stock; a measurement against stock is pending.

Exactness: byte-identical to the build without it, for every combination of the four parts. Checked with GCC 13 only.

## Reproduce

```sh
# combined runtime as in combined-runtime.md, then
GGML_CPU_OPTPLAT_C1=off ./build/bin/llama-bench -m qwen3-30b-a3b-q4_k_m.gguf -t 5 -p 128,512 -n 0
GGML_CPU_OPTPLAT_C1=on  ./build/bin/llama-bench -m qwen3-30b-a3b-q4_k_m.gguf -t 5 -p 128,512 -n 0
```
