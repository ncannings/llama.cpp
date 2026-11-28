# Combined CPU runtime (about 30 switches)

## What it does

A set of changes to the CPU backend's time outside and inside the matmul kernels, each behind its own switch and each byte-identical to stock on its own. They were developed one at a time and are measured as a bundle.

| Switch | Change |
|---|---|
| `GGML_CPU_MM_GROUP=on` | Consecutive repacked matmuls that read the same input (Q, K and V; gate and up) run as one scheduler slot: the input is quantised once, one barrier, one work-stealing loop. libllama also places Q, K and V next to each other in the graph. |
| `GGML_CPU_MM_GUIDED=on`, `GGML_CPU_MM_GUIDED_COLS=128` | The repacked dense matmul hands out shrinking chunks (guided schedule), so the op's tail is short. |
| `GGML_CPU_GLU_QUANT=on` | SWIGLU and the down projection that reads it run as one slot. |
| `GGML_CPU_ADDNORM=on` | Residual ADD, RMS_NORM and the weight MUL run as one slot, row by row. |
| `GGML_CPU_NORM_ILP=on` | RMS_NORM sums of squares with four rows' chains in flight, each in its own order. |
| `GGML_CPU_MM_QSPLIT=blocks` | Batched activation quantisation shared out by (row group, K block). |
| `GGML_CPU_MM_CHUNK_COLS=16` | Chunk width of the repacked dense matmul at 32 to 128 rows. |
| `GGML_CPU_Q4K_GEMM=t8pdtc` | Q4_K GEMM: the asm kernel ([q4k-asm-gemm.md](q4k-asm-gemm.md)), eight SMMLA chains and a side table for batched decode. |
| `GGML_CPU_Q6K_GEMM=aa` | Q6_K GEMM that decodes each weight superblock once for every 4-row panel (asm panel block). |
| `GGML_CPU_TQ2_GEMM=f` | TQ2_0 decode-once GEMM in one asm loop (needs `GGML_CPU_TQ2_REPACK=on`). |
| `FMT131=mxd,q8t` | MXFP4 MUL_MAT_ID rows through a decode-once multi-row kernel; Q8_0 4x8 GEMM kernel. |
| `GGML_CPU_Q5K_GEMVORDER=1` | Q5_K experts batched through a GEMM in the GEMV's fold order (with `GGML_CPU_MMID_GEMM=safe`). |
| `GGML_CPU_MMID_COLSTEAL=on`, `GGML_CPU_MMID_COLSTEAL_ROWS=on` | MUL_MAT_ID with fewer items than threads deals (expert, column chunk) pairs from a counter. |
| `GGML_CPU_FA_GQA=on` | Decode attention takes the query heads that share a KV head together. |
| `GGML_CPU_FA_ALLHEADS=on` | One-sequence decode attention walks KV in 256-position superblocks with every head group inside. |
| `GGML_CPU_FA_GROUPX=on`, `GGML_CPU_FA_STEAL=on` | The grouped decode kernel for more head sizes and sinks; (chunk, head group) items from a counter. |
| `GGML_CPU_FA_TILE_GEMM=on` | Prefill attention GEMMs with a 4x4 register block (upstream's aarch64 test is never true on GCC, so it ran 2x2). |
| `GGML_CPU_FA_KVOUTER=on`, `GGML_CPU_FA_TILEALIGN=on`, `GGML_CPU_FA_TILEGUIDED=on`, `GGML_CPU_FA_FUSEDROW=on` | Prefill attention with KV tiles outside, whole query tiles per chunk in a guided schedule, and the score row post-processing in one pass. |
| `GGML_CPU_CONCAT_ROWS=on` | CONCAT split by rows across threads. |
| `GGML_CPU_SMALL_RUN=on` | Runs of small row-local nodes computed by one thread without pool barriers (at 40 threads or more by default). |

The fusion alias guard is part of this bundle and is not optional: a fused kernel declines when an output overlaps an input at an offset (the graph allocator may place it there, planning for a barrier the fusion removes). Without it, Qwen3-30B-A3B prefill at 4 experts gave perplexity 132 against 9.11. The guard applies to every fusion of the fork's graph loop. With every switch off, the stock graph loop and its own RMS_NORM + MUL fusion run unchanged.

`GGML_CPU_FA_BF16=on` is in the tree and is not byte-identical (bf16 attention products); it is not part of the bundle.

Files: `ggml/src/ggml-cpu/ggml-cpu.c`, `ops.cpp`, `repack.cpp`, `binary-ops.cpp`, `simd-gemm.h`, `arch/arm/repack.cpp` and the kernel headers in `arch/arm/`; `src/llama-graph.cpp` for the Q, K and V order.

## Measured result

Hardware: NVIDIA DGX Spark (GB10), ten Cortex-X925 cores. `llama-batched-bench` and `llama-bench`, 3 passes, against stock. The numbers were taken on earlier states of the bundle (the parallel-sequence row on the line called comb6, the prompt rows on comb7), each on top of the September runtime ([tq2_0-repack.md](tq2_0-repack.md)).

| | Qwen3-8B Q4_K_M | Qwen3-30B-A3B Q4_K_M |
|---|---|---|
| 64 parallel sequences | 2.08x | 1.96x |
| 4 parallel sequences | | 1.51x |
| Prompt, 4,096 tokens | 1.83x | 2.02x |
| Prompt, 512 tokens | 1.79x | 2.07x |

Some components on their own, against the runtime without them: matmul groups 1.089x; Q6_K `aa` 1.168x (Qwen3-8B, 64 sequences); TQ2_0 decode-once 1.063x (BitNet b1.58 2B4T, 64 sequences); tile alignment and fused rows 4 to 6 per cent at a 4,096-token prompt. The small-run, barrier and split switches were checked to engage but not timed alone.

Exactness: byte-identical to stock, checked with the whole bundle on. `tests/test-cpu-fuse-alias.cpp` checks the fusion guard.

## Reproduce

```sh
export GGML_CPU_MM_GROUP=on GGML_CPU_MM_GUIDED=on GGML_CPU_MM_GUIDED_COLS=128 GGML_CPU_GLU_QUANT=on GGML_CPU_ADDNORM=on \
  GGML_CPU_NORM_ILP=on GGML_CPU_FA_GQA=on GGML_CPU_Q4K_GEMM=t8pdtc GGML_CPU_MM_CHUNK_COLS=16 GGML_CPU_Q6K_GEMM=aa \
  GGML_CPU_TQ2_GEMM=f GGML_CPU_MM_QSPLIT=blocks GGML_CPU_FA_TILE_GEMM=on GGML_CPU_FA_KVOUTER=on GGML_CPU_MMID_COLSTEAL=on \
  FMT131=mxd,q8t GGML_CPU_Q5K_GEMVORDER=1 GGML_CPU_FA_ALLHEADS=on GGML_CPU_MMID_COLSTEAL_ROWS=on GGML_CPU_FA_TILEALIGN=on \
  GGML_CPU_FA_FUSEDROW=on GGML_CPU_FA_TILEGUIDED=on GGML_CPU_CONCAT_ROWS=on GGML_CPU_SMALL_RUN=on GGML_CPU_FA_GROUPX=on \
  GGML_CPU_FA_STEAL=on
# the September runtime underneath (see tq2_0-repack.md)
export GGML_CPU_TQ2_REPACK=on GGML_CPU_TQ2_KERNEL=new GGML_CPU_MMID_GEMM=safe GGML_CPU_F32_NC=on GGML_CPU_EXPF_VEC=on \
  GGML_CPU_ROWS_FLATTEN=on GGML_CPU_BCAST_SCALAR=on GGML_CPU_SUMROWS_PAR=on GGML_CPU_BARRIER_RUN=on GGML_CPU_PSCHED=on \
  GGML_CPU_MM_PARQUANT=on GGML_CPU_MM_STATIC1=on GGML_CPU_MM_DISPATCH=on
./build/bin/llama-batched-bench -m qwen3-8b-q4_k_m.gguf -c 16384 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 64
```

The builds behind these numbers had the September switches on by default; in this fork each must be set.
