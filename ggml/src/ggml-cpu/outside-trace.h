#pragma once
// Job 129 trace build (compiled in only with -DGGML_OUTSIDE_TRACE; the production build has none
// of this). Per thread and per scheduled graph node it records, with the generic timer:
//   wait  - time spent before the node waiting for other threads (psched wait, or the pool
//           barrier that followed the previous node when psched is off), attributed to the
//           PREVIOUS node, which is the one being waited on;
//   ibar  - time spent inside ggml_barrier calls made by the op itself (the matmul's barrier
//           after quantising its activations, flash attention's chunk-counter barrier, ...);
//   comp  - the node's own time less ibar.
// Thread 0 aggregates at the end of every graph and appends one block per graph to the file named
// by GGML_OUTSIDE_TRACE_FILE (nothing is written if it is unset).
#ifdef GGML_OUTSIDE_TRACE
#include <stdint.h>

static inline uint64_t ggml_ot_now(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    return 0;
#endif
}
static inline uint64_t ggml_ot_freq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1;
#endif
}
#endif
