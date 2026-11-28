# Exact speculative decoding on DeepSeek V4 (`GGML_CPU_FA_VERIFY=on`)

> Not yet re-run in this tree: the numbers below come from the tree this was developed in. It is off by default.

## What it does

Speculative decoding checks a batch of drafted tokens in one target pass. On the CPU, a batch of 2 to 8 rows takes different kernels from one-token decode (GEMM instead of GEMV, a different attention split), so the verified tokens can differ in the last bits from what plain decode would produce, and greedy text can drift.

With `GGML_CPU_FA_VERIFY=on`, llama-server marks its verify batches and the CPU backend computes every row of a marked batch exactly as one-token decode would: matmuls on the one-row kernel, attention with decode's KV chunk count (whatever the worker count) and each row's own decode view of the DeepSeek V4 compressed caches. After a rejection the KV cache rolls back so the next token lands where one-token decode would place it, also across a sliding-window ring wrap. Batches wider than 8 tokens, or holding more than one slot's draft, are declined and run as stock.

Optional switches make the exact verify cheaper without changing its bytes:

| Switch | Change |
|---|---|
| `GGML_CPU_FA_VERIFY_QPAR=on` | All query rows' attention items at once, [query][head][chunk] partials |
| `GGML_CPU_FA_VERIFY_MROW=on` | Verify items through decode's grouped attention kernel (needs QPAR) |
| `GGML_CPU_Q8_MULTI=on` | Q8_0 weight rows against 2 or 4 verify tokens at once, each in the one-row order |
| `GGML_CPU_J227_FA_VSTEAL=on` | Verify attention items in chunk-major blocks from a counter |
| `GGML_CPU_J227_TEAM_VERIFY=4` | Small row-local runs of a verify computed by a team of 4 threads |
| `GGML_CPU_J227_RUN_VERIFY=bytes=131072,fused` | Larger small-run limits inside a verify |

Speculation itself (llama-server's DSpark draft) is stock. This change adds the exactness and part of the verify speed.

Files: `ggml/src/ggml-cpu/ops.cpp`, `ggml-cpu.c`, `ggml-cpu.cpp`; `src/llama-context.cpp`, `src/llama-kv-cache*.cpp`; `tools/server/server-context.cpp`.

## Measured result

Hardware: AWS Graviton4 (r8g.metal-24xl). DeepSeek V4 Flash, UD-Q4_K_XL, llama-server with a DSpark draft, 3 drafted tokens per step, greedy.

| | Result |
|---|---|
| Speculative with exact verify, against plain decode | 32.8 to 33.3 tok/s: 1.52x to 1.55x |
| Text against plain decode | identical in 20 of 20 requests |
| Verify-speed switches, against exact verify without them | about 1.11x |

Exactness: the target's output for every accepted token is byte-identical to one-token decode.

## Reproduce

```sh
GGML_CPU_FA_VERIFY=on GGML_CPU_FA_VERIFY_QPAR=on GGML_CPU_FA_VERIFY_MROW=on GGML_CPU_J227_FA_VSTEAL=on \
GGML_CPU_J227_TEAM_VERIFY=4 GGML_CPU_J227_RUN_VERIFY=bytes=131072,fused \
  ./build/bin/llama-server -m deepseek-v4-flash-ud-q4_k_xl.gguf -md dspark-draft.gguf --spec-draft-n-max 3 --temp 0
```
