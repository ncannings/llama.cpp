#pragma once

// FORK NOTE: in this fork every switch below is OFF when its variable is unset (stock's code path).
// Where a setting is marked "(default)" or "the default" below, read "the setting the measurements used";
// it must now be set explicitly. A "kill switch" value is the same as leaving the variable unset.

// MUL_MAT_ID batched expert GEMM selection, over a repacked (CPU_REPACK) weight.
//
//   GGML_CPU_MMID_GEMM=safe   batch the rows of an expert into the 4-row GEMM ONLY where
//                             that GEMM is bit-identical to the per-row GEMV it replaces.
//                             The default.
//   GGML_CPU_MMID_GEMM=on     batch wherever the path is eligible, taking the fastest kernel
//                             for the type. FASTER AND NOT BIT-IDENTICAL on Q4_K, Q5_K, Q6_K
//                             and Q2_K experts: those kernels fold a whole superblock into
//                             float once, the GEMV folds each sub-block half on its own, and
//                             stock llama.cpp runs this op one GEMV per row. Kept so the
//                             cost of identity can be measured in one binary.
//   GGML_CPU_MMID_GEMM=off    the kill switch. No batching at all, one GEMV per row for
//                             every type, which is stock's own dispatch for this op.
//
// Why "safe" is not simply "on". Bit-exactness against the GEMV is a property of the KERNEL
// PAIR, not of the batching, and it holds for:
//   * TQ2_0, whose repack GEMM is exact against the un-repacked reference as well, and
//   * Q4_K at interleave 8 on aarch64+NEON, through ggml_gemm_q4_K_8x8_q8_K_gemvorder, which
//     exists for this path only and reproduces ggml_gemv_q4_K_8x8_q8_K's float fold order.
// Q5_K, Q6_K and Q2_K experts have no such kernel, so "safe" leaves them on the GEMV. A
// Q4_K_M MoE carries Q6_K expert tensors as well as Q4_K ones, so this is not hypothetical.

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_MMID_GEMM_OFF  0
#define GGML_MMID_GEMM_SAFE 1
#define GGML_MMID_GEMM_FAST 2

void ggml_cpu_mmid_gemm_init(void);       // re-read the environment (tests call this between arms)
int  ggml_cpu_mmid_gemm_mode(void);       // one of GGML_MMID_GEMM_*

#ifdef __cplusplus
}
#endif
