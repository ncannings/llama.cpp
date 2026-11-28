# DeepSeek V4 long-context prefill (`GGML_CPU_FA_SPARSE=on` and the indexer switches)

> Not yet re-run in this tree: the numbers below come from the tree this was developed in. It is off by default.

## What it does

DeepSeek V4 Flash support is upstream; these change how the CPU backend computes its prefill.

| Switch | Change | Exact |
|---|---|---|
| `GGML_CPU_FA_SINKS=on` | The KV-outer tiled prefill attention ([combined-runtime.md](combined-runtime.md)) also for attention with sinks (DeepSeek V4, gpt-oss) | byte-identical |
| `GGML_CPU_MMID_WSTEAL=on` | The MUL_MAT_ID column steal gives each expert chunks in proportion to its routed rows, heaviest first | byte-identical |
| `GGML_CPU_FA_SPARSE=on` | Prefill attention on the compressed sparse-attention layers walks only the positions the mask leaves live, in (token, head group) items from a counter, latest tokens first | byte-identical |
| `GGML_CPU_IDX_GEMM=on` | The lightning indexer with K converted once per thread and four heads register-blocked, in `ggml_vec_dot_f32`'s order | byte-identical |
| `GGML_CPU_IDX_TILE=on` | The indexer tiled over tokens and key rows (ubatches of 2 tokens or more), same per-output arithmetic | byte-identical |
| `GGML_CPU_IDX_F16=on` | The indexer dots in f16 arithmetic | not byte-identical (see below) |

Files: `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cpu/repack.cpp`.

## Measured result

Hardware: AWS Graviton4 (r8g.metal-24xl, 96 threads). DeepSeek V4 Flash, UD-Q4_K_XL, ubatch 512.

| | Result |
|---|---|
| `GGML_CPU_FA_SPARSE=on`, prompt at 64k context | 154.76 against 30.04 tok/s: 5.15x stock, same machine, same session |
| `GGML_CPU_FA_SPARSE=on`, decode at 64k context | 1.27x |
| Combined runtime plus `FA_SINKS` and `MMID_WSTEAL`, prompt | 2.02x at 512 tokens, 1.95x at 4,096 against stock (separate sessions) |
| `GGML_CPU_IDX_GEMM=on` | 1.03x at 16k, 1.10x at 128k (separate sessions) |
| `GGML_CPU_IDX_TILE=on`, prompt | 1.086x at 128k, 1.059x at 64k over the indexer before it |
| `GGML_CPU_IDX_F16=on`, prompt | 1.139x over `IDX_TILE` at 128k, 1.085x at 64k |

`FA_SPARSE` builds on `FA_SINKS` and `MMID_WSTEAL`; its 5.15x was measured with them and the combined runtime on. The tiled and f16 indexers were measured on a sibling branch of this tree and ported here without a new measurement.

Exactness: byte-identical to stock except `IDX_F16`, which meets a looser bar: KL divergence 0.00706 against stock and the same top token 97.15 per cent of the time.

## Reproduce

```sh
# combined runtime as in combined-runtime.md, then
GGML_CPU_FA_SINKS=on GGML_CPU_MMID_WSTEAL=on GGML_CPU_FA_SPARSE=on GGML_CPU_IDX_GEMM=on GGML_CPU_IDX_TILE=on \
  ./build/bin/llama-bench -m deepseek-v4-flash-ud-q4_k_xl.gguf -t 96 -ub 512 -p 65536 -n 0
```
