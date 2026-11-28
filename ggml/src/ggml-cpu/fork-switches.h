#pragma once

// Fork switches that gate whole code paths. Every switch of this fork is off when its environment
// variable is unset, and with every switch off the CPU backend runs stock's code: the graph loop,
// the fusion pass and the repacked MUL_MAT / MUL_MAT_ID paths are stock's own functions, kept
// verbatim beside the fork's versions.
//
//   ggml_cpu_fork_active()  true when any fork switch of the CPU backend is set (to anything but
//                           "off" or "0"). Then the fork's graph loop and repack paths run, each
//                           feature inside them still behind its own switch.
//   ggml_cpu_tq2_repack()   GGML_CPU_TQ2_REPACK=on: repack TQ2_0 weights for the aarch64 GEMV/GEMM.
//   ggml_cpu_f32_nc()       GGML_CPU_F32_NC=on: F32 x F32 matmul rows through ggml_vec_dot_f32_nc.

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_cpu_fork_active(void);
bool ggml_cpu_tq2_repack(void);
bool ggml_cpu_f32_nc(void);

#ifdef __cplusplus
}
#endif
