# About this fork

This is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). It carries CPU inference changes that we have measured on our own hardware, mostly for Arm (NVIDIA GB10 in the DGX Spark and AWS Graviton4).

- Every change sits behind its own switch, and every switch is off when its environment variable is unset. With all switches off, this fork behaves as the commit it is based on: the CPU backend runs that commit's own graph loop, fusion pass and repacked matmul code, kept verbatim beside the fork's versions.
- Each change has a short note in [docs/fork/](docs/fork/). The note gives the measured result, the hardware, the exactness check and how to reproduce it.
- Base: commit 0d0b53c ("convert: fix the LazyBase func signature in the Maple converter"), the head of the third-party `feat/maple-support` pull request branch (Maple model support), which sits on upstream llama.cpp at about c32d1da (September 2026). It is not upstream master. Speed-ups are against this base unless a note says otherwise. Upstream has moved on since then, and rebasing is a separate job that will be measured again.
- "Stock" in the notes means this base, built with the same flags. "Byte-identical" means the output matches stock byte for byte.

| Switch | What it does | Helps | Note |
|---|---|---|---|
| `GGML_CPU_TQ2_REPACK=on`, `GGML_CPU_TQ2_KERNEL=new` | Repacked TQ2_0 GEMV/GEMM for aarch64 (dotprod and i8mm) and a mask-only unpack | TQ2_0 ternary models (BitNet b1.58 2B4T, Maple) | [tq2_0-repack.md](docs/fork/tq2_0-repack.md) |
| `GGML_CPU_MMID_GEMM=safe` | MoE expert matmuls (MUL_MAT_ID) through the repacked GEMM, work stealing over (expert, row group) items | MoE models with repacked experts | [mmid-expert-gemm.md](docs/fork/mmid-expert-gemm.md) |
| `GGML_CPU_Q4K_GEMM=asm` | Q4_K 8x8 i8mm GEMM in inline asm with an 8-row activation tile | Q4_K models on Arm with i8mm | [q4k-asm-gemm.md](docs/fork/q4k-asm-gemm.md) |
| Combined runtime (about 30 switches, listed in the note) | Matmul grouping and guided chunks, fused add and norm, decode attention by KV-head group, tiled prefill attention, small-op runs, faster Q4_K, Q6_K and TQ2_0 kernels | Dense and MoE models at batch and prefill | [combined-runtime.md](docs/fork/combined-runtime.md) |
| `GGML_CPU_OPTPLAT_C1=on` | Expert-major MUL_MAT_ID work items, L2 prefetch, faster Q4_K and Q6_K expert kernels | Q4_K/Q6_K MoE prefill | [optplat-c1.md](docs/fork/optplat-c1.md) |
| `GGML_CPU_FA_SPARSE=on` (with `GGML_CPU_FA_SINKS=on`, `GGML_CPU_MMID_WSTEAL=on`) | DeepSeek V4 prefill attention over live positions only | DeepSeek V4 Flash long-context prefill | [dsv4-prefill.md](docs/fork/dsv4-prefill.md) (not yet re-run in this tree) |
| `GGML_CPU_IDX_GEMM=on`, `GGML_CPU_IDX_TILE=on`, `GGML_CPU_IDX_F16=on` | DeepSeek V4 lightning indexer as a blocked GEMM, tiled and in f16 (f16 is not byte-identical) | DeepSeek V4 Flash long-context prefill | [dsv4-prefill.md](docs/fork/dsv4-prefill.md) (not yet re-run in this tree) |
| `GGML_CPU_FA_VERIFY=on` | Exact speculative decoding: verify batches reproduce one-token decode byte for byte | DeepSeek V4 Flash with a draft model in llama-server | [dsv4-exact-verify.md](docs/fork/dsv4-exact-verify.md) (not yet re-run in this tree) |
| `LLAMA_BITNET_RELU2=1`, `LLAMA_BITNET_SPARSE=5` | BitNet b1.58 2B4T FFN with relu2 (the activation it was trained with) and an exact activation-sparse decode FFN | BitNet b1.58 2B4T | [bitnet-relu2.md](docs/fork/bitnet-relu2.md) |
| `--cpu-topology` (`LLAMA_ARG_CPU_TOPOLOGY=1`) | Generation threads on the high-capacity cores of a heterogeneous CPU | Arm big.LITTLE CPUs such as GB10; nothing on uniform cores | [cpu-topology.md](docs/fork/cpu-topology.md) |

The DeepSeek V4 rows were measured in the trees they were developed in and carried over here; they are off by default and have not yet been re-run in this tree, because that needs a full DeepSeek V4 model. The lightning-indexer tiling and f16 paths were ported from a separate branch and are in the same state.

The tree also holds code for experiments that did not pay or tied. That code is off by default, is not listed here and is not supported.

AI tools were used to write and test these changes. Bug reports are welcome as issues.
