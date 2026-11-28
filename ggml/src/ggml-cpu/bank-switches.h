#pragma once

// FORK NOTE: in this fork every switch below is OFF when its variable is unset (stock's code path).
// Where a setting is marked "(default)" or "the default" below, read "the setting the measurements used";
// it must now be set explicitly. A "kill switch" value is the same as leaving the variable unset.

// Job 124 switches, same lazy-cached-environment shape as mmid-gemm.h. Both default ON, and both
// are on by default only because each is bit-identical to what it replaces (the identity gate on
// five models, and the byte-level checks in tests/test-bank-switches.cpp).
//
//   GGML_CPU_Q6K_GEMM=r8    (default) the Q6_K 8x8 i8mm GEMM takes two 4-row q8 panels per
//                           pass and shares every unpacked weight vector between them, so the
//                           6-bit unpacking and the weight loads are paid once per 8 rows, not
//                           once per 4. Each panel's integer accumulation and float fold are
//                           the 4-row kernel's, unchanged, so the output is bit-identical.
//                           Job 122: 1.166x on the ten X925 cores at batch 64.
//   GGML_CPU_Q6K_GEMM=off   the kill switch: the 4-row kernel, as before.
//   GGML_CPU_Q6K_GEMM=dx    job 128: decode-once Q6_K GEMM (column block outside, superblock, then
//                           every 4-row panel inside; each weight superblock unpacked once into
//                           an L1 scratch). Used at 16 rows or more; r8 below that.
//   GGML_CPU_Q6K_GEMM=db    job 128: the same with the superblock loop outside the column blocks.
//   GGML_CPU_Q6K_GEMM=a     job 128: decode-once with summation by parts (no per-sub-block zeroing).
//   GGML_CPU_Q6K_GEMM=aa    job 128: a, with the panel block in hand-written asm.
//   GGML_CPU_Q6K_GEMM=abp   job 128f: aa with a batched fold, a 12-op decode, weight prefetch, and row
//                           groups of at most 64 rows (bounds the activation working set in prefill).
//
//   GGML_CPU_TQ2_GEMM=base  (default) the shipped TQ2_0 8x8 i8mm GEMM.
//   GGML_CPU_TQ2_GEMM=dx    job 128: decode-once TQ2_0 GEMM, panel pairs with 16 accumulators in
//                           a hand-scheduled inner block. Used at 16 rows or more.
//   GGML_CPU_TQ2_GEMM=db    job 128: the same with the superblock loop outside the column blocks.
//   GGML_CPU_TQ2_GEMM=c     job 128: dx with a compiler-scheduled inner loop.
//   GGML_CPU_TQ2_GEMM=dl    job 128: dx with multi-register loads (LD1 of four, LDP).
//   GGML_CPU_TQ2_GEMM=dlb   job 128: dl with the superblock loop outside the column blocks.
//   GGML_CPU_TQ2_GEMM=df    job 128f: c (compiled decode-once) with a batched fold and row groups of at
//                           most 64 rows.
//   GGML_CPU_TQ2_GEMM=f     job 128n: the fused asm TQ2_0 body (panel-pair loop, accumulator initialisation
//                           and fold in one asm loop), row groups of at most 64 rows. Identical.
//   GGML_CPU_TQ2_GEMM=pr    job 128 NON-IDENTICAL TRACK, NOT bit-identical to stock: for TQ2_0 tensors
//                           whose every row has one scale in every block, per-token int8 activations
//                           and one rounding per output (integer sums exact over all of K).
//
//   GGML_CPU_MM_QSPLIT=blocks (default) the batched activation quantisation in the repacked
//                           MUL_MAT is shared out by (4-row group, K block) units, evenly over
//                           the threads, instead of by whole 4-row groups. At 64 rows and ten
//                           threads the old split gave six threads two groups and four threads
//                           one (job 123). Every quantised block is derived only from its own
//                           floats, so any split writes the same bytes.
//   GGML_CPU_MM_QSPLIT=rows the kill switch: whole 4-row groups, round robin, as before.

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void ggml_cpu_bank_switches_init(void);   // re-read the environment (tests call this between arms)
bool ggml_cpu_q6k_gemm_r8(void);
int  ggml_cpu_q6k_gemm_mode(void);      // 0 off, 1 r8, 2 dx, 3 db, 4 a, 5 aa, 6 abp
int  ggml_cpu_tq2_gemm_mode(void);
      // 0 base, 2 dx, 3 db, 4 c, 5 dl, 6 dlb, 7 df, 8 pr
bool ggml_cpu_mm_qsplit_blocks(void);

#ifdef __cplusplus
}
#endif
