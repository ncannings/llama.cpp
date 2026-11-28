#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "iqp.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"
#include "moe-tail.h"
#include "tq2-kernel.h"
#include "mmid-gemm.h"
#include "bank-switches.h"
#include "outside-trace.h"
#include "outside-switches.h"
#include "fork-switches.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#include "arch/arm/k152q8.h"   // job 152: GGML_CPU_MM_Q8TILE (Q8_0 tile kernel in stock's nrc == 2 vec_dot order)
#include "arch/arm/k197q8.h"   // job 197: GGML_CPU_Q8_MULTI (Q8_0 one weight row against 2 or 4 tokens, one-row order)
// job 197: switch read once in ggml_cpu_init; outputs per group size, counted per worker and added once per chunk call
static int k197_flag = -1;
static atomic_llong k197_n_out[3];   // tokens per weight row: [0] 4, [1] 2, [2] 1
static void k197_init(void) { const char * e = getenv("GGML_CPU_Q8_MULTI"); k197_flag = (e && (!strcmp(e, "on") || !strcmp(e, "1"))) ? 1 : 0; }
void ggml_k197_get(long long * n) { for (int i = 0; i < 3; ++i) n[i] = atomic_load(&k197_n_out[i]); }
#include "k154prefetch.h"      // job 154: GGML_CPU_XL_PREFETCH (cross-layer weight prefetch at decode)

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16,
        .vec_dot_type             = GGML_TYPE_F16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
#define GGML_BAR_TREE_NODES 80   // job 141: 64 + 8 + 1 used, for up to 512 threads
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // mm-invoke: one work-stealing counter per work-buffer region, each alone on a cache
    // line. Slot 0 IS current_chunk above; the extra slots exist only when the cplan cuts
    // the work buffer into regions, so that two matmuls in different regions do not share
    // the counter that would otherwise make them dependent.
    struct { atomic_int GGML_CACHE_ALIGN v; } chunk_slot[GGML_WBUF_SLOTS_MAX];

    // persistent-sched: per-thread progress counter, one per cache line. prog[t] is the
    // number of scheduler slots thread t has completed in the current graph.
    struct { atomic_int GGML_CACHE_ALIGN v; } psched_prog[GGML_MAX_N_THREADS];

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;

    // job 141 (GGML_CPU_BARRIER_TREE): a combining-tree barrier. Arrival counters, each alone on a
    // cache line: [0, 64) the groups of 8 threads, [64, 72) the groups of 8 groups, [72] the root.
    // The thread completing the root bumps bar_epoch, which the others watch.
    struct { atomic_int GGML_CACHE_ALIGN v; } bar_tree_cnt[GGML_BAR_TREE_NODES];
    atomic_int GGML_CACHE_ALIGN bar_epoch;
    // job 139c (kern-fmt): sense-reversing barrier for a SMALL_RUN team (the first K threads); see ggml_small_team_barrier
    atomic_int GGML_CACHE_ALIGN small_team_cnt;
    atomic_int GGML_CACHE_ALIGN small_team_gen;
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

#ifdef GGML_OUTSIDE_TRACE
#define OT_MAXN 65536   // session 3: DSV4 graphs at 64 streams; 48 B x 65536 x 256 = 805 MB BSS, touched only as used
#define OT_MAXT 256     // session 3: was 16, which aborted every Graviton4 run at 32 and 96 threads
typedef struct { uint64_t wait, ibar, comp, t1, t2, pre; } ot_rec_t;
static _Thread_local uint64_t ot_bar;            // ticks this thread has spent inside ggml_barrier
static _Thread_local uint64_t ot_first_bar;      // when this thread first entered a barrier inside the current node (0 = not yet)
static ot_rec_t ot_rec[OT_MAXT][OT_MAXN];
static uint64_t ot_enter[OT_MAXT];
static uint64_t ot_g_begin, ot_g_prev_end, ot_g_seq;
static FILE *   ot_file;
static int      ot_file_init;
#endif

// ---------------------------------------------------------------------------------------------------
// Job 141 (GGML_CPU_BARRIER_TREE, default off; "on" = spin, "wfe" = bounded spin then WFE on aarch64).
// Hypothesis: at 48 to 96 threads the pool barrier and psched's full waits cost 2 to 3 us each because
// every thread hits one counter (the non-OpenMP barrier), libgomp's single barrier word (the OpenMP
// build), or every other thread's progress line (psched: nth x nth line transfers per wait). A
// combining tree of arity 8 bounds contention per line to 8 arrivals and releases everyone through one
// epoch word. It changes when threads proceed, never what they compute: output is bit-identical.
// Ablate: GGML_CPU_BARRIER_TREE=off (the default) restores the stock barrier and psched's scan.
// Memory ordering: every arrival is an acq_rel fetch_add, the release is a release store of the epoch,
// waiters load it with acquire, and each side keeps the stock seq_cst fence at entry and exit, so every
// write before any thread's arrival happens-before every thread's return, as with the stock barriers.
static _Thread_local int ggml_bar_ith = 0;   // this thread's index in the pool (set per graph)
static int ggml_bar_tree_mode = -1;          // 0 off, 1 spin, 2 bounded spin then WFE
static int ggml_cpu_barrier_tree(void) {
    if (ggml_bar_tree_mode < 0) {
        const char * e = getenv("GGML_CPU_BARRIER_TREE");
        ggml_bar_tree_mode = (e && strcmp(e, "on") == 0) ? 1 : (e && strcmp(e, "wfe") == 0) ? 2 : 0;
    }
    return ggml_bar_tree_mode;
}
static void ggml_bar_tree(struct ggml_threadpool * tp, int ith, int n) {
#ifdef GGML_BANK141_TREE_FAULT
    // deliberately broken build: the barrier does not wait at all (no counter is touched, so it cannot
    // hang); every call site the switch controls then races, which the tests must catch
    atomic_thread_fence(memory_order_seq_cst); (void) ith; (void) n; return;
#endif
    const int e = atomic_load_explicit(&tp->bar_epoch, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    // level 0: groups of 8 threads (counters 0..63); level 1: groups of 8 level-0 groups (64..71);
    // level 2: the root (72). A node's expected arrivals are its children: min(8, size below - 8 idx).
    static const int base[3] = { 0, 64, 72 };
    int idx = ith / 8;                 // this thread's node at the current level
    int below = n;                     // number of children units at the level below (threads at level 0)
    int size = (n + 7) / 8;            // number of nodes at the current level
    int done = 0;
    for (int lvl = 0; lvl < 3; lvl++) {
        const int rem = below - 8 * idx;
        const int expect = rem < 8 ? rem : 8;
        atomic_int * c = &tp->bar_tree_cnt[base[lvl] + idx].v;
        if (atomic_fetch_add_explicit(c, 1, memory_order_acq_rel) != expect - 1) { break; }
        atomic_store_explicit(c, 0, memory_order_relaxed);   // last here: reset before anyone can be released
        if (size == 1) { done = 1; break; }                  // this level has one node: it was the root
        below = size; size = (size + 7) / 8; idx = idx / 8;
    }
    if (done) {
        atomic_store_explicit(&tp->bar_epoch, e + 1, memory_order_release);
        atomic_thread_fence(memory_order_seq_cst);
        return;
    }
    const int wfe = ggml_bar_tree_mode == 2;
    int spins = 0;
    while (atomic_load_explicit(&tp->bar_epoch, memory_order_acquire) == e) {
        // bounded spin: after about 1 ms of polling, give the core away (an oversubscribed pool must
        // not spin through whole time slices); the hot path never gets here
        if (++spins > (1 << 20)) { sched_yield(); continue; }
#if defined(__aarch64__)
        if (wfe && spins > 256) {
            int v;
            __asm__ volatile("ldaxr %w0, [%1]" : "=&r"(v) : "r"(&tp->bar_epoch) : "memory");
            if (v == e) { __asm__ volatile("wfe" ::: "memory"); }
            continue;
        }
#endif
        ggml_thread_cpu_relax();
    }
    (void) wfe;
    atomic_thread_fence(memory_order_seq_cst);
}

#ifdef GGML_OUTSIDE_TRACE
static void ggml_barrier_impl(struct ggml_threadpool * tp);
void ggml_barrier(struct ggml_threadpool * tp) {
    const uint64_t t0 = ggml_ot_now();
    if (ot_first_bar == 0) { ot_first_bar = t0; }
    ggml_barrier_impl(tp);
    ot_bar += ggml_ot_now() - t0;
}
static void ggml_barrier_impl(struct ggml_threadpool * tp) {
#else
void ggml_barrier(struct ggml_threadpool * tp) {
#endif
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }
    if (ggml_cpu_barrier_tree()) {   // job 141
        ggml_bar_tree(tp, ggml_bar_ith, n_threads);
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int slot, int value) {
    if (slot <= 0) {
        atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
        return;
    }
    atomic_store_explicit(&tp->chunk_slot[slot & (GGML_WBUF_SLOTS_MAX - 1)].v, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int slot, int value) {
    if (slot <= 0) {
        return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
    }
    return atomic_fetch_add_explicit(&tp->chunk_slot[slot & (GGML_WBUF_SLOTS_MAX - 1)].v, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

#if K152_ON
    // job 152 (GGML_CPU_MM_Q8TILE=on): where stock would run this chunk on the nrc == 2 vec_dot, run it on the tile
    // kernel instead (k152q8.h): same per-output sequence, same column pairing, same addresses.
    if (type == GGML_TYPE_Q8_0 && !params->use_ref) {
        const int f152 = k152_flags();
        if ((f152 & 1) && num_rows_per_vec_dot == 2) {
            const int nb152 = (int) (ne00 / QK8_0);
            for (int64_t ir1 = ir1_start; ir1 < ir1_end; ) {
                // column pair (ir1, ir1 + 1) and, if it reads the same src0 plane, (ir1 + 2, ir1 + 3)
                const char * yp[2]; float * dp[2]; const char * x0p[2]; int cp = 0;
                for (; cp < 2 && ir1 + 2*cp < ir1_end; cp++) {
                    const int64_t c   = ir1 + 2*cp;
                    const int64_t i13 = (c / (ne12 * ne1));
                    const int64_t i12 = (c - i13 * ne12 * ne1) / ne1;
                    const int64_t i11 = (c - i13 * ne12 * ne1 - i12 * ne1);
                    const char * s0 = (const char *) src0->data + ((i12 / r2) * nb02 + (i13 / r3) * nb03);
                    if (cp == 1 && s0 != x0p[0]) { break; }
                    x0p[cp] = s0;
                    yp[cp] = (const char *) wdata + (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                    dp[cp] = (float *) ((char *) dst->data + (i11 * nb1 + i12 * nb2 + i13 * nb3));
                }
                for (int64_t ir0 = ir0_start; ir0 < ir0_end; ) {
                    const int rp = (int) MIN(4, (ir0_end - ir0) / 2);
                    float * dpi[2] = { dp[0] + ir0, cp > 1 ? dp[1] + ir0 : NULL };
                    k152_tile_rc(rp, cp, nb152, x0p[0] + ir0 * nb01, nb01, yp, src1_col_stride, dpi, nb1 / nb0);
                    ir0 += 2*rp;
                }
                ir1 += 2*cp;
            }
            if (f152 & 2) {
                atomic_fetch_add_explicit(&k152_n_fast_chunks, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&k152_n_fast_outputs, (long long) ((ir0_end - ir0_start) * (ir1_end - ir1_start)), memory_order_relaxed);
            }
            return;
        }
        if ((f152 & 3) == 3) { atomic_fetch_add_explicit(&k152_n_nrc1_chunks, 1, memory_order_relaxed); }
    }
#endif

#if K197_ON
    // job 197: in a marked verify batch, a Q8_0 chunk on the one-row vec_dot takes 4 (or 2) tokens that read the same
    // src0 plane per weight row, each token's output by the one-row kernel's own operation sequence (k197q8.h)
    if (type == GGML_TYPE_Q8_0 && num_rows_per_vec_dot == 1 && !params->use_ref && k197_flag == 1 && ggml_cpu_params_spec_verify(params)) {
        long long n197[3] = { 0, 0, 0 };
        for (int64_t ir1 = ir1_start; ir1 < ir1_end; ) {
            const void * yp[4]; float * dp[4]; const char * x0 = NULL; int nt = 0;
            for (; nt < 4 && ir1 + nt < ir1_end; nt++) {
                const int64_t c   = ir1 + nt;
                const int64_t i13 = (c / (ne12 * ne1));
                const int64_t i12 = (c - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (c - i13 * ne12 * ne1 - i12 * ne1);
                const char * s0 = (const char *) src0->data + ((i12 / r2) * nb02 + (i13 / r3) * nb03);
                if (nt > 0 && s0 != x0) { break; }
                x0 = s0;
                yp[nt] = (const char *) wdata + (src1_cont || src1->type != vec_dot_type
                    ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                    : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                dp[nt] = (float *) ((char *) dst->data + (i11 * nb1 + i12 * nb2 + i13 * nb3));
            }
            const int take = nt >= 4 ? 4 : (nt >= 2 ? 2 : 1);
            float o[4];
            for (int64_t ir0 = ir0_start; ir0 < ir0_end; ++ir0) {
                const char * xr = x0 + ir0 * nb01;
                if (take == 4)      { k197_dot_q8_0_4((int) ne00, o, xr, yp); }
                else if (take == 2) { k197_dot_q8_0_2((int) ne00, o, xr, yp); }
                else                { vec_dot(ne00, &o[0], 0, xr, 0, yp[0], 0, 1); }
                for (int t = 0; t < take; ++t) { dp[t][ir0] = o[t]; }
            }
            n197[take == 4 ? 0 : (take == 2 ? 1 : 2)] += (long long) take * (ir0_end - ir0_start);
            ir1 += take;
        }
        for (int i = 0; i < 3; ++i) { if (n197[i]) { atomic_fetch_add_explicit(&k197_n_out[i], n197[i], memory_order_relaxed); } }
        return;
    }
#endif

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                float * dst_col = (float*)((char*)dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3));

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                // F32 against F32 is the one type whose vec_dot takes no quantised panel and
                // whose src0 rows are plain float, so the whole block of output columns can
                // share one pass over the activation instead of re-reading it once per
                // column. ggml_vec_dot_f32_nc keeps each output element's accumulation order
                // over ne00 exactly as ggml_vec_dot_f32 has it, so the result is unchanged
                // bit for bit; use_ref keeps the original loop available as the reference.
                // job 145 (B): BF16 rows, several at once, each row's operation sequence kept
                // (see ggml_vec_dot_bf16_nc). Default off: GGML_CPU_BF16_NC=on.
                if (type == GGML_TYPE_BF16 && num_rows_per_vec_dot == 1 && !params->use_ref && ggml_cpu_bf16_nc()) {
                    const int nc145 = (int) (MIN(iir0 + blck_0, ir0_end) - iir0);
                    ggml_vec_dot_bf16_nc(ne00, nc145, tmp,
                                         (const ggml_bf16_t *) (src0_row + iir0 * nb01), nb01,
                                         (const ggml_bf16_t *) src1_col);
                    if (ggml_cpu_j145_stats()) { ggml_cpu_j145_count_bf16(nc145); }
                } else
                if (type == GGML_TYPE_F32 && num_rows_per_vec_dot == 1 && !params->use_ref && ggml_cpu_f32_nc()) {
                    ggml_vec_dot_f32_nc(ne00, (int) (MIN(iir0 + blck_0, ir0_end) - iir0), tmp,
                                        (const float *) (src0_row + iir0 * nb01), nb01,
                                        (const float *) src1_col);
                } else {
                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += num_rows_per_vec_dot) {
                    vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }
                }

                for (int cn = 0; cn < num_rows_per_vec_dot; ++cn) {
                    memcpy(&dst_col[iir0 + cn * nb1 / nb0], tmp + (cn * 16), (MIN(iir0 + blck_0, ir0_end) - iir0) * sizeof(float));
                }
            }
        }
    }
}

// job 195: the speculative-verify mark is params->spec_verify (ggml_cpu_params_spec_verify), from the cplan

// job 192 part 2: GGML_CPU_FA_VERIFY=on also keeps 2-to-8-row non-repacked matmuls on the one-row vec_dot
// job 194: the flag is read once in ggml_cpu_init (before any worker exists) and only read afterwards; the counter is
// counted per worker in a local and added once per worker per op (one relaxed atomic add), not incremented per chunk
static int ggml_j192_mm_flag = -1;
static atomic_long ggml_j192_mm_forced_total = 0;
long ggml_j192_mm_forced_get(void) { return atomic_load_explicit(&ggml_j192_mm_forced_total, memory_order_relaxed); }
// job 198: dense weights streamed by the chunks kept on the one-row vec_dot (each verify row re-reads its weight rows):
// [0] all types, [1] Q8_0: bytes streamed (rows x weight bytes) and unique bytes (weight bytes once per chunk)
static atomic_llong ggml_j198_mm_streamed[2], ggml_j198_mm_unique[2];
void ggml_j198_mm_get(long long * streamed, long long * unique) {
    for (int i = 0; i < 2; ++i) { streamed[i] = atomic_load(&ggml_j198_mm_streamed[i]); unique[i] = atomic_load(&ggml_j198_mm_unique[i]); }
}
static void ggml_j192_mm_init(void) {
    const char * e = getenv("GGML_CPU_FA_VERIFY");
    ggml_j192_mm_flag = (e && (!strcmp(e, "on") || !strcmp(e, "1"))) ? 1 : 0;
}
static inline int ggml_j192_mm(void) {
    GGML_ASSERT(ggml_j192_mm_flag >= 0 && "ggml_cpu_init must run before compute");
    return ggml_j192_mm_flag;
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type           const vec_dot_type         = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;
    int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        ggml_threadpool_chunk_set(params->threadpool, params->wslot, nth);
    }

    ggml_barrier(params->threadpool);

    // IQ panel gemm (see iqp.h) - must come after the barrier above, it consumes the q8_K rows
    // of src1 from the work buffer
    if (ggml_cpu_iqp_supports_mul_mat(dst) && !params->use_ref) {
        ggml_compute_forward_mul_mat_iqp(params, dst);
        return;
    }

#if GGML_USE_LLAMAFILE
    if (src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    // Job 139 (GGML_CPU_MM_TAIL1 gen, default off): with ne11 odd, the rule below would collapse
    // the op to one static chunk per thread, with no stealing (attn_wo_a's 8 one-row planes and the
    // bf16 router on DSV4). Instead cut about 4 x nth chunks, one src1 row per chunk in dim 1 and
    // src0 rows split to make up the count, taken from the counter as usual. With ne11 odd the
    // one-row vec_dot is always chosen below (num_rows_per_vec_dot = 1), so every output is the same
    // dot product over the whole of ne00 whatever the chunk bounds: only the thread changes.
    const bool t1_gen = ggml_cpu_mm_tail1_gen() && (ne11 % 2) != 0 && nth > 1 && !ggml_is_numa() &&
                        nchunk0 * nchunk1 < nth * 4;
    if (t1_gen) {
        nchunk1 = nr1;
        nchunk0 = MIN(nr0, MAX(1, (nth * 4 + nr1 - 1) / nr1));
        nchunk0 = (nr0 + ((nr0 + nchunk0 - 1) / nchunk0) - 1) / ((nr0 + nchunk0 - 1) / nchunk0);   // no empty chunks
    } else
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;
    long j192_forced = 0;   // job 194: this worker's count for this op
    long long j198_streamed = 0, j198_unique = 0;   // job 198: weight bytes of this worker's forced chunks

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        // job 192: a verify-sized batch computes each output as one-token decode does (the one-row vec_dot)
        if (num_rows_per_vec_dot != 1 && ne11 >= 2 && ne11 <= GGML_J218_VMAX && !params->use_ref && ggml_j192_mm() && ggml_cpu_params_spec_verify(params)
#ifdef GGML_BANK192_VERIFY_FAULT
                && ne11 != 4   // deliberately broken build
#endif
                ) {
            num_rows_per_vec_dot = 1;
            j192_forced++;
            j198_streamed += (long long) (ir0_end - ir0_start) * (long long) src0->nb[1] * (ir1_end - ir1_start);
            {   // distinct src0 matrices the chunk's rows use (batched matmuls: row ir1 -> i12 = ir1 / ne11 -> i02 = i12 / r2)
                const int64_t r2b = src1->ne[2] / src0->ne[2];
                const int64_t s0  = (ir1_start / ne11) / r2b, s1 = ((ir1_end - 1) / ne11) / r2b;
                j198_unique += (long long) (ir0_end - ir0_start) * (long long) src0->nb[1] * (s1 - s0 + 1);
            }
        }
#ifdef GGML_J139_FAULT
        if (!(t1_gen && ir0_end == nr0 && ir1_end == nr1 && ir0_start < ir0_end))   // deliberately broken build: gen drops the chunk holding the last output
#endif
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1);
    }
    if (j192_forced) { atomic_fetch_add_explicit(&ggml_j192_mm_forced_total, j192_forced, memory_order_relaxed); }
    if (j198_streamed) {
        const int q8 = src0->type == GGML_TYPE_Q8_0;
        atomic_fetch_add_explicit(&ggml_j198_mm_streamed[0], j198_streamed, memory_order_relaxed); atomic_fetch_add_explicit(&ggml_j198_mm_unique[0], j198_unique, memory_order_relaxed);
        if (q8) { atomic_fetch_add_explicit(&ggml_j198_mm_streamed[1], j198_streamed, memory_order_relaxed); atomic_fetch_add_explicit(&ggml_j198_mm_unique[1], j198_unique, memory_order_relaxed); }
    }
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t    const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                float * dst_col = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2));

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                memcpy(&dst_col[iir0], tmp, (MIN(iir0 + blck_0, ir0_end) - iir0)*sizeof(float));
            }
        }
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type    = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    // IQ panel gemm (see iqp.h); per expert eligibility is decided below, but the work buffer is
    // reserved for the whole node (ggml_graph_plan sizes it without params, use_ref only skips the dispatch)
    const bool iqp = ggml_cpu_iqp_supports_mul_mat_id(dst) && !params->use_ref;

    char * iqp_panels = NULL;

    if (iqp) {
        iqp_panels = incr_ptr_aligned(&wdata_cur, nth * ggml_cpu_iqp_scratch_size(dst), 64);
    }

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
#endif
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                assert(i02 >= 0 && i02 < n_as);

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        if (iqp && ggml_cpu_iqp_mul_mat_id_min_batch(cne1)) {
            ggml_compute_forward_mul_mat_id_iqp(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0),
                                                iqp_panels);

            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ADD1:
            {
                ggml_compute_forward_add1(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_INF:
            {
                ggml_compute_forward_diag_mask_inf(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
            {
                ggml_compute_forward_diag_mask_zero(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
        case GGML_OP_SET_ROWS:
            {
                // FIXME: get_rows can use additional threads, but the cost of launching additional threads
                // decreases performance with GPU offloading
                //n_tasks = n_threads;
                n_tasks = 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {
    return ggml_graph_plan_spec(cgraph, n_threads, threadpool, false, 0);
}

struct ggml_cplan ggml_graph_plan_spec(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool,
                              bool   spec_verify,
                               int   decode_kv_chunks) {
    if (spec_verify && decode_kv_chunks <= 0) {
        GGML_ABORT("speculative verify plan without a decode KV chunk count (%d)", decode_kv_chunks);
    }
#ifdef GGML_BANK192_SCOPE_FAULT
    // deliberately broken build: the plan is ignored; every compute is planned as marked, with its own thread count as the
    // chunk count (the unscoped behaviour of job 192 v1), so unmarked batches take the verify arithmetic
    if (!spec_verify) {
        spec_verify      = true;
        decode_kv_chunks = n_threads > 0 ? n_threads : (threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS);
    }
#endif

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;
    size_t mm_weight_bytes = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        // mm-invoke: the decode step's weight working set. Summed over every matmul weight
        // the graph reads, which is what decides whether the weights are cache-resident;
        // the size of any ONE matmul does not (the largest single weight is 1.7 MB on the
        // synthetic models and 4.4 MB on BitNet, so a per-matrix test separates nothing).
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0]) {
            mm_weight_bytes += ggml_nbytes(node->src[0]);
        }

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                case GGML_OP_ADD1:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;

                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }

                        // the IQ panel path needs one scratch panel per thread past the q8_K rows
                        if (ggml_cpu_iqp_supports_mul_mat(node)) {
                            cur = GGML_PAD(cur, 64) + n_tasks * ggml_cpu_iqp_scratch_size(node);
                        }
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // the IQ panel path needs one scratch panel per thread on top of that
                        if (ggml_cpu_iqp_supports_mul_mat_id(node)) {
                            cur += n_tasks * ggml_cpu_iqp_scratch_size(node) + 64;
                        }
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if (node->src[0]->type == GGML_TYPE_F16 && node->type != GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                            cur += sizeof(ggml_fp16_t)*ne10*ne11;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;
                        cur += ggml_type_size(node->src[0]->type) * ne10 * ne11 * ne12 * ne13;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        // job 195: exact verify mode (2 to 8 query rows): n_tasks worker temporaries, then the
                        // partials at decode_kv_chunks chunks (checked arithmetic); job 196: [query][head][chunk]
                        // (all query rows at once, for the query-parallel path; the row-serial path uses row 0's)
                        size_t verify = 0;
                        const int64_t nq = node->src[0]->ne[1];
                        if (spec_verify && nq >= 2 && nq <= GGML_J218_VMAX) {
                            size_t np = 0, nw = 0;
                            const size_t per_thread = (size_t) (DK + 2*DV) + CACHE_LINE_SIZE/sizeof(float);
                            if (__builtin_mul_overflow((size_t) nq * (size_t) neq2, (size_t) decode_kv_chunks, &np) ||
                                __builtin_mul_overflow(np, (size_t) (2 + DV), &np) ||
                                __builtin_mul_overflow((size_t) n_tasks, per_thread, &nw) ||
                                __builtin_add_overflow(np, nw, &np) ||
                                __builtin_mul_overflow(np, sizeof(float), &verify)) {
                                GGML_ABORT("flash attention verify scratch size overflows");
                            }
                        }

                        cur += MAX(MAX(prefill, decode), verify);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v = node->src[2]->ne[0];
                        const int64_t K   = ggml_get_op_params_i32(node, 0);
                        const int64_t per_thread = S_v + (K > 1 ? S_v * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    // mm-invoke change 4: ONE WORK-BUFFER REGION PER CONCURRENT NODE.
    //
    // Upstream sizes ONE work buffer to the largest single node's requirement and hands the
    // same bytes to every node in turn. That is the reason the persistent schedule found no
    // slack on a dense decode layer: eleven of its nineteen waits are WBUF waits, and three
    // of those eleven carry no data dependency at all (Vcur, Kcur and cache_v depend only on
    // the norm ahead of them). Two nodes that both stage through the same bytes can never be
    // independent however the graph is shaped.
    //
    // With work_slots > 1 the buffer is cut into work_slots regions of the same size and node
    // n of the graph is given region n % work_slots. The mapping is a pure function of the
    // node index, so the schedule planner computes the same regions the compute loop uses
    // without communicating. It costs (work_slots - 1) extra copies of the single largest
    // node's scratch: at decode that is one quantised activation row, kilobytes.
    const int wslots = ggml_wbuf_slots();
    size_t    wregion = 0;
    if (wslots > 1 && work_size > 0) {
        wregion   = GGML_PAD(work_size, CACHE_LINE_SIZE);
        work_size = wregion * (size_t) wslots;
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;
    cplan.work_region = wregion;
    cplan.work_slots  = (wregion > 0) ? wslots : 1;
    cplan.mm_weight_bytes = mm_weight_bytes;
    cplan.spec_verify      = spec_verify;
    cplan.decode_kv_chunks = spec_verify ? decode_kv_chunks : 0;

    // GGML_CPU_MM_STATS=1 prints the residency decision, once per distinct working set, so
    // that a gate can ASSERT the routing rather than infer it from a timing. Thread 0 only
    // (ggml_graph_plan runs before the pool), and free when the variable is unset.
    {
        static int    mm_stats_f    = -1;
        static size_t mm_stats_last = 0;
        if (mm_stats_f < 0) {
            const char * e = getenv("GGML_CPU_MM_STATS");
            mm_stats_f = (e != NULL && atoi(e) == 1) ? 1 : 0;
        }
        if (mm_stats_f && mm_weight_bytes != mm_stats_last) {
            mm_stats_last = mm_weight_bytes;
            fprintf(stderr, "mm: weight_working_set=%.2f MB threshold=%.2f MB static1_resident=%s\n",
                    mm_weight_bytes / 1048576.0,
                    ggml_mm_static_max_bytes() == (size_t) -1 ? -1.0 : ggml_mm_static_max_bytes() / 1048576.0,
                    ggml_mm_static_resident(mm_weight_bytes) ? "yes" : "no");
        }
    }

    return cplan;
}


// ---------------- moe-tail switches ----------------
// Each of these is read once and then read-only. The getters are lazy so that a
// caller that reaches ggml-cpu before ggml_cpu_init() still sees the env value,
// and the lazy init is idempotent: every thread computes the same answer from
// the same environment, so the race is benign.
static int ggml_tail_f_rows_flatten = -1;
static int ggml_tail_f_bcast_scalar = -1;
static int ggml_tail_f_sumrows_par  = -1;
static int ggml_tail_f_barrier_run  = -1;
static int ggml_tail_f_psched      = -1;
static int ggml_tail_f_mm_chunks    = -1;
static int ggml_mm_f_parquant       = -1;
static int ggml_mm_f_static1        = -1;
static int ggml_mm_f_dispatch       = -1;
static int ggml_mm_f_wbuf_slots     = -1;
static long ggml_mm_f_static_max_mb = -1;

// Fork switch: on only when the variable is set to "on" or "1" (unset is off: stock's code path).
static int ggml_fork_env_on(const char * name) {
    const char * e = getenv(name);
    return (e != NULL && (strcmp(e, "on") == 0 || strcmp(e, "1") == 0)) ? 1 : 0;
}

// ---------------- fork master switch (see fork-switches.h) ----------------
// The CPU backend's fork switches. A tuning parameter (a chunk count, a size limit) is not listed:
// it only matters once the switch it tunes is on.
static const char * const ggml_fork_switch_names[] = {
    // kernels
    "GGML_CPU_TQ2_REPACK", "GGML_CPU_TQ2_KERNEL", "GGML_CPU_TQ2_GEMM", "GGML_CPU_Q4K_GEMM", "GGML_CPU_Q6K_GEMM",
    "GGML_CPU_Q5K_GEMVORDER", "GGML_CPU_MM_Q8TILE", "GGML_CPU_Q8_MULTI", "FMT131", "GGML_CPU_F32_NC",
    "GGML_CPU_F16CVT_NEON", "GGML_CPU_BF16_NC", "GGML_CPU_EXPF_VEC",
    // matmul scheduling
    "GGML_CPU_MMID_GEMM", "GGML_CPU_MMID_COLSTEAL", "GGML_CPU_MMID_COLSTEAL_ROWS", "GGML_CPU_MMID_WSTEAL",
    "GGML_CPU_MM_GROUP", "GGML_CPU_MM_GROUP_N1", "GGML_CPU_MM_GUIDED", "GGML_CPU_GLU_QUANT", "GGML_CPU_MM_QSPLIT",
    "GGML_CPU_MM_CHUNK_COLS", "GGML_CPU_MM_TAIL1", "GGML_CPU_MM_SPLIT1", "GGML_CPU_OPTPLAT_C1",
    // graph loop, fusion and small ops
    "GGML_CPU_ADDNORM", "GGML_CPU_NORM_ILP", "GGML_CPU_EW_COLSPLIT", "GGML_CPU_CONCAT_ROWS", "GGML_CPU_SMALL_RUN",
    "GGML_CPU_BARRIER_TREE", "GGML_CPU_ROWS_FLATTEN", "GGML_CPU_BCAST_SCALAR", "GGML_CPU_SUMROWS_PAR",
    "GGML_CPU_BARRIER_RUN", "GGML_CPU_PSCHED", "GGML_CPU_MM_PARQUANT", "GGML_CPU_MM_STATIC1", "GGML_CPU_MM_DISPATCH",
    "GGML_CPU_WBUF_SLOTS", "GGML_CPU_XL_PREFETCH",
    // attention
    "GGML_CPU_FA_GQA", "GGML_CPU_FA_TILE_GEMM", "GGML_CPU_FA_KVOUTER", "GGML_CPU_FA_ALLHEADS", "GGML_CPU_FA_TILEALIGN",
    "GGML_CPU_FA_TILEGUIDED", "GGML_CPU_FA_FUSEDROW", "GGML_CPU_FA_BF16", "GGML_CPU_FA_GROUPX", "GGML_CPU_FA_STEAL",
    "GGML_CPU_FA_COLRED", "GGML_CPU_FA_SINKS", "GGML_CPU_FA_SPARSE", "GGML_CPU_IDX_GEMM", "GGML_CPU_IDX_TILE",
    "GGML_CPU_IDX_F16", "GGML_CPU_IDX_MK",
    // exact speculative verify
    "GGML_CPU_FA_VERIFY", "GGML_CPU_FA_VERIFY_QPAR", "GGML_CPU_FA_VERIFY_MROW", "GGML_CPU_J227_FA_VSTEAL",
    "GGML_CPU_J227_RUN_VERIFY", "GGML_CPU_J227_TEAM_VERIFY",
};

static int ggml_fork_f_active = -1;

bool ggml_cpu_fork_active(void) {
    if (ggml_fork_f_active < 0) {
        int v = 0;
        for (size_t i = 0; i < sizeof(ggml_fork_switch_names)/sizeof(ggml_fork_switch_names[0]); i++) {
            const char * e = getenv(ggml_fork_switch_names[i]);
            if (e != NULL && e[0] != '\0' && strcmp(e, "off") != 0 && strcmp(e, "0") != 0) { v = 1; break; }
        }
        ggml_fork_f_active = v;
    }
    return ggml_fork_f_active != 0;
}

bool ggml_cpu_tq2_repack(void) {
    static int v = -1;
    if (v < 0) { v = ggml_fork_env_on("GGML_CPU_TQ2_REPACK"); }
    return v != 0;
}

bool ggml_cpu_f32_nc(void) {
    static int v = -1;
    if (v < 0) { v = ggml_fork_env_on("GGML_CPU_F32_NC"); }
    return v != 0;
}

void ggml_tail_init(void) {
    ggml_fork_f_active = -1;   // fork: tests re-read the environment between arms
    ggml_tail_f_rows_flatten = ggml_fork_env_on("GGML_CPU_ROWS_FLATTEN");
    ggml_tail_f_bcast_scalar = ggml_fork_env_on("GGML_CPU_BCAST_SCALAR");
    ggml_tail_f_sumrows_par  = ggml_fork_env_on("GGML_CPU_SUMROWS_PAR");
    ggml_tail_f_barrier_run  = ggml_fork_env_on("GGML_CPU_BARRIER_RUN");
    ggml_tail_f_psched       = ggml_fork_env_on("GGML_CPU_PSCHED");
    {
        const char * e = getenv("GGML_CPU_MM_CHUNKS");
        int v = e ? atoi(e) : 4;
        if (v < 1)   v = 1;
        if (v > 256) v = 256;
        ggml_tail_f_mm_chunks = v;
    }
    ggml_mm_f_parquant = ggml_fork_env_on("GGML_CPU_MM_PARQUANT");
    ggml_mm_f_static1  = ggml_fork_env_on("GGML_CPU_MM_STATIC1");
    ggml_mm_f_dispatch = ggml_fork_env_on("GGML_CPU_MM_DISPATCH");
    {
        const char * e = getenv("GGML_CPU_MM_STATIC_MAX_MB");
        long v = e ? atol(e) : 16;
        if (v < 0) v = 16;
        ggml_mm_f_static_max_mb = v;
    }
    {
        const char * e = getenv("GGML_CPU_WBUF_SLOTS");
        int v = e ? atoi(e) : 1;
        if (v < 1)               v = 1;
        if (v > GGML_WBUF_SLOTS_MAX) v = GGML_WBUF_SLOTS_MAX;
        ggml_mm_f_wbuf_slots = v;
    }
}

// TQ2_0 kernel selection, same lazy-cached-env shape as the switches above. "old" selects
// the shift-and-mask unpack, anything else (including unset) selects the mask-only unpack.
// Both produce identical integer sums; see ggml/src/ggml-cpu/tq2-kernel.h.
static int ggml_tq2_f_new = -1;

void ggml_tq2_kernel_init(void) {
    ggml_fork_f_active = -1;   // fork: tests re-read the environment between arms
    const char * e = getenv("GGML_CPU_TQ2_KERNEL");
    ggml_tq2_f_new = (e != NULL && strcmp(e, "new") == 0) ? 1 : 0;   // fork: "new" opts in; unset keeps the shift-and-mask unpack
}

bool ggml_tq2_kernel_new(void) { if (ggml_tq2_f_new < 0) ggml_tq2_kernel_init(); return ggml_tq2_f_new != 0; }

// MUL_MAT_ID batched expert GEMM selection, same lazy-cached-env shape as the switches
// above. See ggml/src/ggml-cpu/mmid-gemm.h for what the three settings mean and why the
// default is not simply "batch wherever the path is eligible".
static int ggml_mmid_f_gemm = -1;

void ggml_cpu_mmid_gemm_init(void) {
    ggml_fork_f_active = -1;   // fork: tests re-read the environment between arms
    const char * e = getenv("GGML_CPU_MMID_GEMM");
    int v = GGML_MMID_GEMM_OFF;   // fork: off unless set
    if (e != NULL) {
        if      (strcmp(e, "off")  == 0) v = GGML_MMID_GEMM_OFF;
        else if (strcmp(e, "on")   == 0) v = GGML_MMID_GEMM_FAST;
        else if (strcmp(e, "safe") == 0) v = GGML_MMID_GEMM_SAFE;
    }
    ggml_mmid_f_gemm = v;
}

int ggml_cpu_mmid_gemm_mode(void) { if (ggml_mmid_f_gemm < 0) ggml_cpu_mmid_gemm_init(); return ggml_mmid_f_gemm; }

// Job 124 switches. See ggml/src/ggml-cpu/bank-switches.h.
static int ggml_bank_f_q6k_r8 = -1;
static int ggml_bank_f_qsplit = -1;
static int ggml_j128_f_tq2 = -1;

void ggml_cpu_bank_switches_init(void) {
    ggml_fork_f_active = -1;   // fork: tests re-read the environment between arms
    const char * e = getenv("GGML_CPU_Q6K_GEMM");
    // job 128: the value is a mode, 0 off, 1 r8 (default), 2 dx, 3 db, 4 a, 5 aa, 6 abp
    ggml_bank_f_q6k_r8 = (e == NULL) ? 0 : strcmp(e, "off") == 0 ? 0 : strcmp(e, "dx") == 0 ? 2 : strcmp(e, "db") == 0 ? 3 :
                         strcmp(e, "a") == 0 ? 4 : strcmp(e, "aa") == 0 ? 5 : strcmp(e, "abp") == 0 ? 6 : strcmp(e, "r8") == 0 ? 1 : 0;
    e = getenv("GGML_CPU_TQ2_GEMM");   // 0 base (default), 2 dx, 3 db, 4 c, 5 dl, 6 dlb, 7 df
    ggml_j128_f_tq2 = (e == NULL) ? 0 : strcmp(e, "dx") == 0 ? 2 : strcmp(e, "db") == 0 ? 3 : strcmp(e, "c") == 0 ? 4 :
                      strcmp(e, "dl") == 0 ? 5 : strcmp(e, "dlb") == 0 ? 6 : strcmp(e, "df") == 0 ? 7 : strcmp(e, "f") == 0 ? 9 : 0;   // f (9): job 128n; the pr track (8) is not in this build
    e = getenv("GGML_CPU_MM_QSPLIT");
    ggml_bank_f_qsplit = (e != NULL && strcmp(e, "blocks") == 0) ? 1 : 0;   // fork: "blocks" opts in
}

// Job 129 switches. See ggml/src/ggml-cpu/outside-switches.h.
static int ggml_out_f_group   = -1;
static int ggml_out_f_addnorm = -1;
static int ggml_out_f_fagqa   = -1;
static int ggml_out_f_normilp = -1;
static int ggml_out_f_guided  = -1;
static int ggml_out_f_gluq    = -1;
static int ggml_out_f_fatile  = -1;
static int ggml_out_f_kvouter = -1;
static int ggml_out_f_ewcol   = -1;
static int ggml_out_f_mmidcs  = -1;
static int ggml_out_f_mmidcsr = -1;   // job 134: GGML_CPU_MMID_COLSTEAL_ROWS
static int ggml_out_f_grpn1   = -1;
static int ggml_out_f_fabf16  = -1;
static int ggml_out_f_allh    = -1;
static int ggml_out_f_talign  = -1;
static int ggml_out_f_fusedrow = -1;
static int ggml_out_f_tguided = -1;
static int ggml_out_f_gmin    = 32;
static int ggml_out_f_gdiv    = 2;
static int ggml_out_f_gcols   = 0;   // job 138e: GGML_CPU_MM_GUIDED_COLS (0 = no threshold)
static int ggml_out_f_tail1   = -1;  // job 139: GGML_CPU_MM_TAIL1 bits (1 = nobar, 2 = gen); default 0 (off)
static int ggml_out_f_tail1k  = 8192; // job 139: GGML_CPU_MM_TAIL1_KMAX

static int ggml_out_env_on(const char * name) {   // fork: on only when set to "on" (unset is off)
    const char * e = getenv(name);
    return (e != NULL && strcmp(e, "on") == 0) ? 1 : 0;
}
void ggml_cpu_outside_switches_init(void) {
    ggml_fork_f_active = -1;   // fork: tests re-read the environment between arms
    ggml_out_f_group   = ggml_out_env_on("GGML_CPU_MM_GROUP");
    ggml_out_f_addnorm = ggml_out_env_on("GGML_CPU_ADDNORM");
    ggml_out_f_fagqa   = ggml_out_env_on("GGML_CPU_FA_GQA");
    ggml_out_f_normilp = ggml_out_env_on("GGML_CPU_NORM_ILP");
    ggml_out_f_guided  = ggml_out_env_on("GGML_CPU_MM_GUIDED");
    ggml_out_f_gluq    = ggml_out_env_on("GGML_CPU_GLU_QUANT");
    ggml_out_f_fatile  = ggml_out_env_on("GGML_CPU_FA_TILE_GEMM");
    ggml_out_f_kvouter = ggml_out_env_on("GGML_CPU_FA_KVOUTER");
    // job 131a: within run-to-run variation at 1 and 4 users -> default OFF, "on" enables
    { const char * e = getenv("GGML_CPU_EW_COLSPLIT"); ggml_out_f_ewcol = (e != NULL && strcmp(e, "on") == 0) ? 1 : 0; }
    ggml_out_f_mmidcs  = ggml_out_env_on("GGML_CPU_MMID_COLSTEAL");
    { const char * e = getenv("GGML_CPU_MM_GROUP_N1"); ggml_out_f_grpn1 = (e != NULL && strcmp(e, "on") == 0) ? 1 : 0; }   // job 131a: default OFF
    ggml_out_f_allh    = ggml_out_env_on("GGML_CPU_FA_ALLHEADS");
    ggml_out_f_talign  = ggml_out_env_on("GGML_CPU_FA_TILEALIGN");
    ggml_out_f_fusedrow = ggml_out_env_on("GGML_CPU_FA_FUSEDROW");
    ggml_out_f_tguided = ggml_out_env_on("GGML_CPU_FA_TILEGUIDED");
    { const char * e = getenv("GGML_CPU_FA_BF16"); ggml_out_f_fabf16 = (e != NULL && strcmp(e, "on") == 0) ? 1 : 0; }   // NOT IDENTICAL: default OFF
    { const char * e = getenv("GGML_CPU_MMID_COLSTEAL_ROWS"); ggml_out_f_mmidcsr = (e != NULL && strcmp(e, "on") == 0) ? 1 : 0; }   // job 134, default OFF
    { const char * e = getenv("GGML_CPU_MM_GUIDED_MIN"); int v = e ? atoi(e) : 32; ggml_out_f_gmin = v < 1 ? 1 : v; }
    { const char * e = getenv("GGML_CPU_MM_GUIDED_DIV"); int v = e ? atoi(e) : 2;  ggml_out_f_gdiv = v < 1 ? 1 : (v > 64 ? 64 : v); }
    { const char * e = getenv("GGML_CPU_MM_GUIDED_COLS"); int v = e ? atoi(e) : 0; ggml_out_f_gcols = v < 0 ? 0 : v; }
    { // job 139: GGML_CPU_MM_TAIL1 = off (default) | on | a comma list of nobar, gen
        const char * e = getenv("GGML_CPU_MM_TAIL1"); int v = 0;
        if (e != NULL) {
            if (strcmp(e, "on") == 0) { v = 3; }
            else { if (strstr(e, "nobar") != NULL) { v |= 1; } if (strstr(e, "gen") != NULL) { v |= 2; } }
        }
        ggml_out_f_tail1 = v;
    }
    { const char * e = getenv("GGML_CPU_MM_TAIL1_KMAX"); int v = e ? atoi(e) : 8192; ggml_out_f_tail1k = v < 0 ? 0 : v; }
}
bool ggml_cpu_fa_tileguided(void) { if (ggml_out_f_tguided < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_tguided != 0; }
bool ggml_cpu_fa_fusedrow(void)   { if (ggml_out_f_fusedrow < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_fusedrow != 0; }
// Job 144 (GGML_CPU_MM_SPLIT1 = off (default) | mxfp4 | q8_0 | all, or a comma list): at one row, a
// static contiguous per-thread column split for the named weight types, whatever the weight working set
// (the mm-invoke static split applies only to resident weights), and for MUL_MAT_ID at fewer items than
// threads the static per-expert column slice instead of COLSTEAL's counter. ik_llama.cpp's decode split.
// GGML_CPU_MM_SPLIT1_STATS=1 prints, at exit, how many dense and MUL_MAT_ID one-row calls took it.
static int ggml_out_f_split1 = -1;   // bit 0: mxfp4, bit 1: q8_0
atomic_long ggml_split1_n_dense = 0, ggml_split1_n_mmid = 0;
static void ggml_split1_stats_print(void) {
    fprintf(stderr, "MM_SPLIT1 stats: dense one-row calls %ld, MUL_MAT_ID calls %ld\n",
            (long) atomic_load(&ggml_split1_n_dense), (long) atomic_load(&ggml_split1_n_mmid));
}
static void ggml_split1_init(void) {
    const char * e = getenv("GGML_CPU_MM_SPLIT1"); int v = 0;
    if (e) {
        if (strstr(e, "all"))   { v = 3; }
        if (strstr(e, "mxfp4")) { v |= 1; }
        if (strstr(e, "q8_0"))  { v |= 2; }
    }
    ggml_out_f_split1 = v;
    const char * st = getenv("GGML_CPU_MM_SPLIT1_STATS");
    if (st && atoi(st) != 0) { atexit(ggml_split1_stats_print); }
}
bool ggml_cpu_mm_split1(enum ggml_type t) {
    if (ggml_out_f_split1 < 0) { ggml_split1_init(); }
    return (t == GGML_TYPE_MXFP4 && (ggml_out_f_split1 & 1)) || (t == GGML_TYPE_Q8_0 && (ggml_out_f_split1 & 2));
}
void ggml_cpu_mm_split1_count(int mmid) {
    if (mmid) { atomic_fetch_add(&ggml_split1_n_mmid, 1); } else { atomic_fetch_add(&ggml_split1_n_dense, 1); }
}

// job 145: two exact (byte-identical) aarch64 paths, each default off.
//   GGML_CPU_F16CVT_NEON=on : ggml_cpu_fp32_to_fp16 via NEON FCVTN plus a NaN blend (A)
//   GGML_CPU_BF16_NC=on     : BF16 x BF16 mul_mat rows through ggml_vec_dot_bf16_nc (B)
//   GGML_CPU_J145_STATS=1   : print the engagement counters at exit (registered once)
static int ggml_out_f_j145 = -1;   // bit 0: A, bit 1: B, bit 2: stats
atomic_long ggml_j145_n_cvt = 0, ggml_j145_n_cvt_vals = 0, ggml_j145_n_bf16 = 0;
static void ggml_j145_stats_print(void) {
    fprintf(stderr, "job145 stats: f16cvt_neon calls %ld values %ld; bf16_nc rows %ld\n",
            (long) atomic_load(&ggml_j145_n_cvt), (long) atomic_load(&ggml_j145_n_cvt_vals),
            (long) atomic_load(&ggml_j145_n_bf16));
}
static void ggml_j145_init(void) {
    static atomic_int once = 0;
    int v = 0;
    const char * a = getenv("GGML_CPU_F16CVT_NEON"); if (a && (!strcmp(a, "on") || !strcmp(a, "1"))) { v |= 1; }
    const char * b = getenv("GGML_CPU_BF16_NC");     if (b && (!strcmp(b, "on") || !strcmp(b, "1"))) { v |= 2; }
    const char * st = getenv("GGML_CPU_J145_STATS"); if (st && atoi(st) != 0) { v |= 4; }
    int expected = 0;
    if ((v & 4) && atomic_compare_exchange_strong(&once, &expected, 1)) { atexit(ggml_j145_stats_print); }
    ggml_out_f_j145 = v;
}
bool ggml_cpu_f16cvt_neon(void) { if (ggml_out_f_j145 < 0) { ggml_j145_init(); } return (ggml_out_f_j145 & 1) != 0; }
bool ggml_cpu_bf16_nc(void)     { if (ggml_out_f_j145 < 0) { ggml_j145_init(); } return (ggml_out_f_j145 & 2) != 0; }
bool ggml_cpu_j145_stats(void)  { if (ggml_out_f_j145 < 0) { ggml_j145_init(); } return (ggml_out_f_j145 & 4) != 0; }
void ggml_cpu_j145_count_bf16(long rows) { atomic_fetch_add(&ggml_j145_n_bf16, rows); }
bool ggml_cpu_fa_tilealign(void)  { if (ggml_out_f_talign < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_talign != 0; }
bool ggml_cpu_fa_allheads(void)   { if (ggml_out_f_allh < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_allh != 0; }
bool ggml_cpu_fa_bf16(void)       { if (ggml_out_f_fabf16 < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_fabf16 != 0; }
bool ggml_cpu_mm_group_n1(void)   { if (ggml_out_f_grpn1 < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_grpn1 != 0; }
bool ggml_cpu_mmid_colsteal(void) { if (ggml_out_f_mmidcs < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_mmidcs != 0; }
bool ggml_cpu_mm_tail1_nobar(void) { if (ggml_out_f_tail1 < 0) ggml_cpu_outside_switches_init(); return (ggml_out_f_tail1 & 1) != 0; }
bool ggml_cpu_mm_tail1_gen(void)   { if (ggml_out_f_tail1 < 0) ggml_cpu_outside_switches_init(); return (ggml_out_f_tail1 & 2) != 0; }
int  ggml_cpu_mm_tail1_kmax(void)  { if (ggml_out_f_tail1 < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_tail1k; }
bool ggml_cpu_mmid_colsteal_rows(void) { if (ggml_out_f_mmidcs < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_mmidcsr > 0; }
bool ggml_cpu_ew_colsplit(void)   { if (ggml_out_f_ewcol < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_ewcol != 0; }
bool ggml_cpu_fa_kvouter(void)    { if (ggml_out_f_kvouter < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_kvouter != 0; }
bool ggml_cpu_fa_tile_gemm(void)  { if (ggml_out_f_fatile < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_fatile != 0; }
bool ggml_cpu_glu_quant(void)     { if (ggml_out_f_gluq < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_gluq != 0; }
bool ggml_cpu_mm_guided(void)     { if (ggml_out_f_guided < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_guided != 0; }
int  ggml_cpu_mm_guided_min(void) { if (ggml_out_f_guided < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_gmin; }
int  ggml_cpu_mm_guided_div(void) { if (ggml_out_f_guided < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_gdiv; }
// job 138e: the guided schedule only when each thread has at least GGML_CPU_MM_GUIDED_COLS columns
bool ggml_cpu_mm_guided_for(long long ncols, int nth) { if (ggml_out_f_guided < 0) ggml_cpu_outside_switches_init();
    return ggml_out_f_guided != 0 && nth > 1 && (ggml_out_f_gcols == 0 || ncols >= (long long) ggml_out_f_gcols * nth); }
bool ggml_cpu_norm_ilp(void) { if (ggml_out_f_normilp < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_normilp != 0; }
bool ggml_cpu_mm_group(void) { if (ggml_out_f_group   < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_group   != 0; }
bool ggml_cpu_addnorm(void)  { if (ggml_out_f_addnorm < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_addnorm != 0; }
bool ggml_cpu_fa_gqa(void)   { if (ggml_out_f_fagqa   < 0) ggml_cpu_outside_switches_init(); return ggml_out_f_fagqa   != 0; }

bool ggml_cpu_q6k_gemm_r8(void)      { if (ggml_bank_f_q6k_r8 < 0) ggml_cpu_bank_switches_init(); return ggml_bank_f_q6k_r8 != 0; }
int  ggml_cpu_q6k_gemm_mode(void)    { if (ggml_bank_f_q6k_r8 < 0) ggml_cpu_bank_switches_init(); return ggml_bank_f_q6k_r8; }
int  ggml_cpu_tq2_gemm_mode(void)    { if (ggml_bank_f_q6k_r8 < 0) ggml_cpu_bank_switches_init(); return ggml_j128_f_tq2; }
bool ggml_cpu_mm_qsplit_blocks(void) { if (ggml_bank_f_qsplit < 0) ggml_cpu_bank_switches_init(); return ggml_bank_f_qsplit != 0; }

bool ggml_tail_rows_flatten(void) { if (ggml_tail_f_rows_flatten < 0) ggml_tail_init(); return ggml_tail_f_rows_flatten != 0; }
bool ggml_tail_bcast_scalar(void) { if (ggml_tail_f_bcast_scalar < 0) ggml_tail_init(); return ggml_tail_f_bcast_scalar != 0; }
bool ggml_tail_sumrows_par (void) { if (ggml_tail_f_sumrows_par  < 0) ggml_tail_init(); return ggml_tail_f_sumrows_par  != 0; }
bool ggml_tail_barrier_run (void) { if (ggml_tail_f_barrier_run  < 0) ggml_tail_init(); return ggml_tail_f_barrier_run  != 0; }
bool ggml_psched_enabled   (void) { if (ggml_tail_f_psched       < 0) ggml_tail_init(); return ggml_tail_f_psched       != 0; }
int  ggml_tail_mm_chunks   (void) { if (ggml_tail_f_mm_chunks    < 0) ggml_tail_init(); return ggml_tail_f_mm_chunks;        }
bool ggml_mm_parquant      (void) { if (ggml_mm_f_parquant       < 0) ggml_tail_init(); return ggml_mm_f_parquant       != 0; }
bool ggml_mm_static1       (void) { if (ggml_mm_f_static1        < 0) ggml_tail_init(); return ggml_mm_f_static1        != 0; }
bool ggml_mm_dispatch      (void) { if (ggml_mm_f_dispatch       < 0) ggml_tail_init(); return ggml_mm_f_dispatch       != 0; }
int  ggml_wbuf_slots       (void) { if (ggml_mm_f_wbuf_slots     < 0) ggml_tail_init(); return ggml_mm_f_wbuf_slots;          }
size_t ggml_mm_static_max_bytes(void) {
    if (ggml_mm_f_static_max_mb < 0) ggml_tail_init();
    return ggml_mm_f_static_max_mb == 0 ? (size_t) -1 : (size_t) ggml_mm_f_static_max_mb * 1024 * 1024;
}

bool ggml_mm_static_resident(size_t mm_weight_bytes) {
    return mm_weight_bytes > 0 && mm_weight_bytes <= ggml_mm_static_max_bytes();
}

// ---------------- moe-tail: pool-wide barrier elision for row-local runs ----------------
//
// The graph loop takes one pool-wide barrier after every computed node. A barrier
// is only needed when a node reads bytes that a DIFFERENT thread wrote in the node
// before it. For a run of consecutive elementwise nodes that all partition the same
// number of rows with the same ceil-div block split, and whose only in-run sources
// are whole earlier in-run outputs of identical shape and stride, thread t reads in
// node k+1 exactly the rows it wrote in node k, so the barrier between them orders
// nothing and can be dropped.
//
// The predicate is a pure function of the graph, the tensor addresses and nth, so
// every thread computes the same run boundaries without communicating. It is
// deliberately narrow:
//
//   - every node in the run is ADD, SUB, MUL or DIV on f32. RMS_NORM is DELIBERATELY
//     excluded even though its flattened partition matches, because the CPU backend
//     fuses RMS_NORM with the MUL after it: the node that actually gets written is
//     then the MUL's destination and the weight it reads is the MUL's source, neither
//     of which appears in the RMS_NORM node this scan can see. Admitting it would mean
//     duplicating the fusion predicate here to know which tensors are really touched.
//     ADD, SUB, MUL and DIV never fuse, so the run is exactly what the scan inspects.
//   - every destination in the run is contiguous f32 with the same ne and nb, so
//     row r of one is row r of another at the same byte offset and therefore the
//     same thread.
//   - every source of every node in the run is either one of those destinations
//     (same tensor, same shape) or a tensor whose byte span is disjoint from all of
//     them, so nothing a thread reads can be being written by another thread.
//   - disabled entirely when an abort callback is installed, because abort is polled
//     per node by thread 0 alone and a run lets threads sit on different nodes.
//
// On with GGML_CPU_BARRIER_RUN=on (off when unset). No arithmetic changes in either setting.

#define GGML_TAIL_RUN_MAX 32

static bool ggml_tail_node_live(const struct ggml_tensor * n) {
    return !ggml_op_is_empty(n->op) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

static bool ggml_tail_elem_op(const struct ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return true;
        default:
            return false;
    }
}

static bool ggml_tail_disjoint(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (a->data == NULL || b->data == NULL) {
        return false;
    }
    const char * alo = (const char *) a->data;
    const char * ahi = alo + ggml_nbytes(a);
    const char * blo = (const char *) b->data;
    const char * bhi = blo + ggml_nbytes(b);
    return ahi <= blo || bhi <= alo;
}

// dst-shape compatibility: same type, contiguous, identical ne and nb
static bool ggml_tail_same_layout(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (a->type != b->type) return false;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (a->ne[i] != b->ne[i] || a->nb[i] != b->nb[i]) return false;
    }
    return true;
}

// Index one past the last node of the elision run that starts at node_n.
// The barrier after node k may be skipped for node_n <= k < end-1.
static int ggml_tail_run_end(const struct ggml_cgraph * cgraph, int node_n, int nth) {
    const struct ggml_tensor * first = cgraph->nodes[node_n];

    // job 131: with fewer rows than threads a column-split elementwise op does not own rows, so it
    // cannot be part of a row-aligned run
    if (ggml_cpu_ew_colsplit() && ggml_nrows(first) < nth) {
        return node_n + 1;
    }

    if (!ggml_tail_elem_op(first) || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return node_n + 1;
    }

    // destinations written inside the run, and the sources it reads from outside it
    const struct ggml_tensor * dsts[GGML_TAIL_RUN_MAX];
    const struct ggml_tensor * srcs[GGML_TAIL_RUN_MAX*GGML_MAX_SRC];
    int n_dst = 0;
    int n_src = 0;

    dsts[n_dst++] = first;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (first->src[i] != NULL) {
            srcs[n_src++] = first->src[i];
        }
    }

    // `scan` walks forward, `run_end` is one past the last node ADMITTED to the run.
    // They are different because views and NOPs are stepped over: the graph loop reaches
    // them without taking a barrier, so the scan must look through them to find the next
    // real node, but looking through them must NOT on its own extend the run. Returning
    // the scan cursor instead of the admitted end was a live defect: a single-node run
    // followed by views then a node of a different shape would have had its barrier
    // skipped, and the node after the views would read rows another thread had not
    // written yet. test-moe-tail-identity catches it at one token with two threads.
    int scan    = node_n + 1;
    int run_end = node_n + 1;

    while (scan < cgraph->n_nodes && n_dst < GGML_TAIL_RUN_MAX) {
        const struct ggml_tensor * c = cgraph->nodes[scan];

        if (!ggml_tail_node_live(c)) {
            scan++;
            continue;
        }

        if (!ggml_tail_elem_op(c) ||
            c->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(c) ||
            !ggml_tail_same_layout(c, first)) {
            break;
        }

        bool ok = true;

        // 1. every source of c is either a destination the run already wrote, which has
        //    the same layout and is therefore row-aligned with c, or a tensor the run
        //    never writes.
        for (int i = 0; i < GGML_MAX_SRC && ok; i++) {
            const struct ggml_tensor * sc = c->src[i];
            if (sc == NULL) {
                continue;
            }
            bool is_run_dst = false;
            for (int d = 0; d < n_dst; d++) {
                if (sc == dsts[d]) { is_run_dst = true; break; }
            }
            if (is_run_dst) {
                continue;
            }
            for (int d = 0; d < n_dst; d++) {
                if (!ggml_tail_disjoint(sc, dsts[d])) { ok = false; break; }
            }
            // c must not write over a source it does not own: an in-place node whose
            // source is the same tensor would have been caught as a run destination
            if (ok && !ggml_tail_disjoint(sc, c)) {
                ok = false;
            }
            if (!ok) {
                break;
            }
        }

        // 2. c's destination must not land on bytes an EARLIER node of the run still
        //    reads. The graph allocator is free to hand c the buffer of a tensor whose
        //    last use was that earlier node, and without the barrier a thread that has
        //    moved on to c would overwrite it under a thread still inside that node.
        for (int i = 0; i < n_src && ok; i++) {
            bool is_run_dst = false;
            for (int d = 0; d < n_dst; d++) {
                if (srcs[i] == dsts[d]) { is_run_dst = true; break; }
            }
            if (is_run_dst) {
                continue;
            }
            if (!ggml_tail_disjoint(srcs[i], c)) {
                ok = false;
            }
        }

        // 3. two destinations in the run are the same tensor, an exact alias of each
        //    other, or disjoint. The exact-alias case is the common one: the graph
        //    allocator writes an ADD chain in place, so node k+1's destination is node
        //    k's buffer. Both have the layout of first, so the same base pointer means
        //    row r is the same bytes in both and therefore the same thread. A PARTIAL
        //    overlap would not have that property and ends the run.
        for (int d = 0; d < n_dst && ok; d++) {
            if (c == dsts[d] || c->data == dsts[d]->data) {
                continue;
            }
            if (!ggml_tail_disjoint(c, dsts[d])) { ok = false; }
        }

        if (!ok) {
            break;
        }

        dsts[n_dst++] = c;
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (c->src[i] != NULL && n_src < (int)(sizeof(srcs)/sizeof(srcs[0]))) {
                srcs[n_src++] = c->src[i];
            }
        }
        scan++;
        run_end = scan;
    }

    return run_end;
}

// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

// The fusion PREDICATE, with no side effects: the number of EXTRA graph nodes the
// fusion at node_n would consume, or 0 for no fusion. Split out of the executor below
// so the persistent schedule can predict the node stream the graph loop will walk
// without duplicating the conditions. Both callers go through this one function.
int  ggml_repack_mm_group_key(const struct ggml_tensor * op);
void ggml_repack_mm_group_forward(struct ggml_compute_params * params, struct ggml_tensor ** ops, int n);
void ggml_repack_mm_glu_forward(struct ggml_compute_params * params, struct ggml_tensor * glu, struct ggml_tensor * mm);

// A fused kernel writes its output rows while other threads may still be reading their own rows
// of the fused group's inputs, with no barrier between. Unfused, the graph allocator is free to
// place an output over an input that died at the previous node, at ANY offset (it plans for a
// barrier there). So a fusion is admitted only when every output either shares no bytes with
// every input, or is that input exactly (same address, type, ne and nb: in place, row r over row
// r, written by the thread that read it). Found as the k = 4 Qwen3-30B-A3B prefill fault: in the
// last layer the RMS_NORM/MUL output was placed 65.5 rows into the freed second source of the ADD,
// and the ADD + RMS_NORM + MUL fusion overwrote rows other threads had not yet read.
// GGML_CPU_FUSE_ALIAS_STATS=1 prints, at exit, how many times a fusion was declined for this
// reason (counted per predicate evaluation, so once per thread and per planner that asks; zero
// means the guard changed nothing in that process).
static atomic_int ggml_fuse_alias_declined = 0;
static void ggml_fuse_alias_stats_print(void) {
    fprintf(stderr, "ggml_cpu: fusions declined for output/input overlap: %d\n", atomic_load(&ggml_fuse_alias_declined));
}
static bool ggml_cpu_fuse_alias_declined(void) {
    atomic_fetch_add(&ggml_fuse_alias_declined, 1);
    return false;
}

static bool ggml_cpu_fuse_alias_ok(const struct ggml_tensor * out, const struct ggml_tensor * in) {
    if (out->data == NULL || in->data == NULL) {
        return ggml_cpu_fuse_alias_declined();
    }
    const char * o0 = (const char *) out->data, * o1 = o0 + ggml_nbytes(out);
    const char * i0 = (const char *) in->data,  * i1 = i0 + ggml_nbytes(in);
    if (o1 <= i0 || i1 <= o0) {
        return true;
    }
    if (out->data != in->data || out->type != in->type) {
        return ggml_cpu_fuse_alias_declined();
    }
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        if (out->ne[d] != in->ne[d] || out->nb[d] != in->nb[d]) {
            return ggml_cpu_fuse_alias_declined();
        }
    }
    return true;
}

// RMS_NORM at node_n followed by a MUL that the RMS_NORM + MUL fusion accepts
static bool ggml_cpu_rms_mul_fusable(const struct ggml_cgraph * cgraph, int node_n) {
    struct ggml_tensor * node = cgraph->nodes[node_n];
    const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
    if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
        struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
        const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
            ? mul_node->src[1] : mul_node->src[0];
        if (node->src[0]->type  == GGML_TYPE_F32 &&
            mul_node->type      == GGML_TYPE_F32 &&
            mul_w->type         == GGML_TYPE_F32 &&
            mul_w->ne[0]        == node->ne[0]   &&
            mul_w->nb[0]        == sizeof(float) &&
            ggml_cpu_fuse_alias_ok(mul_node, node->src[0]) &&
            ggml_cpu_fuse_alias_ok(mul_node, mul_w)) {
            return true;
        }
    }
    return false;
}

static int ggml_cpu_fuse_len(
        const struct ggml_cgraph * cgraph,
        const struct ggml_cplan  * cplan,
        const int node_n) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_MUL_MAT && ggml_cpu_mm_group()) {
        // job 129: shared-input matmul group (see outside-switches.h)
        const int key = ggml_repack_mm_group_key(node);
        if (key >= 0) {
            // members may be separated by empty ops (views, reshapes), which are consumed with
            // them; the group always ends on a member
            int nf = 0, members = 1;
            for (int j = node_n + 1; j < cgraph->n_nodes && members < 8; j++) {
                const struct ggml_tensor * nx = cgraph->nodes[j];
                if (ggml_op_is_empty(nx->op)) {
                    continue;
                }
                if (nx->op != GGML_OP_MUL_MAT || nx->src[1] != node->src[1] ||
                    (nx->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_repack_mm_group_key(nx) != key) {
                    break;
                }
                nf = j - node_n;
                members++;
            }
            return nf;
        }
        return 0;
    }

    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && ggml_cpu_glu_quant()) {
        // job 129: SWIGLU computed inside the next matmul's activation quantisation
        for (int j = node_n + 1; j < cgraph->n_nodes; j++) {
            const struct ggml_tensor * nx = cgraph->nodes[j];
            if (ggml_op_is_empty(nx->op)) {
                continue;
            }
            if (nx->op == GGML_OP_MUL_MAT && nx->src[1] == node && (nx->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                ggml_repack_mm_group_key(nx) >= 0 &&
                node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                (node->src[1] == NULL || node->src[1]->type == GGML_TYPE_F32) &&
                node->ne[0] % 256 == 0 && node->nb[1] == (size_t) node->ne[0] * sizeof(float) &&
                node->ne[2] == 1 && node->ne[3] == 1 &&
                ggml_is_contiguous_1(node->src[0]) && (node->src[1] == NULL || ggml_is_contiguous_1(node->src[1]))) {
                return j - node_n;
            }
            break;
        }
        return 0;
    }

    if (node->op == GGML_OP_ADD && ggml_cpu_addnorm() && node_n + 2 < cgraph->n_nodes) {
        // job 129: ADD + RMS_NORM(of the ADD) + MUL (see outside-switches.h)
        const struct ggml_tensor * nrm = cgraph->nodes[node_n + 1];
        if (nrm->op == GGML_OP_RMS_NORM && nrm->src[0] == node &&
            node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(node->src[0], node) && ggml_are_same_shape(node->src[1], node) &&
            node->nb[0] == sizeof(float) && node->src[0]->nb[0] == sizeof(float) && node->src[1]->nb[0] == sizeof(float) &&
            (node->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_cpu_rms_mul_fusable(cgraph, node_n + 1)) {
            // the fused kernel writes the ADD and the MUL while reading the ADD's two sources and the
            // MUL weight: no output may overlap an input other than exactly (see ggml_cpu_fuse_alias_ok)
            const struct ggml_tensor * mul_node = cgraph->nodes[node_n + 2];
            const struct ggml_tensor * mul_w    = (mul_node->src[0] == nrm) ? mul_node->src[1] : mul_node->src[0];
            const struct ggml_tensor * ins[3]   = { node->src[0], node->src[1], mul_w };
            for (int i = 0; i < 3; i++) {
                if (!ggml_cpu_fuse_alias_ok(node, ins[i]) || !ggml_cpu_fuse_alias_ok(mul_node, ins[i])) {
                    return 0;
                }
            }
            if (!ggml_cpu_fuse_alias_ok(mul_node, node)) {
                return 0;
            }
            return 2;
        }
        return 0;
    }

    if (node->op == GGML_OP_RMS_NORM && ggml_cpu_rms_mul_fusable(cgraph, node_n)) {
        return 1;
    }

    return 0;
}

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    const int nf = ggml_cpu_fuse_len(cgraph, cplan, node_n);

    if (nf > 0) {
        if (cgraph->nodes[node_n]->op == GGML_OP_MUL_MAT) {
            struct ggml_tensor * ops[8];
            int n = 0;
            for (int j = node_n; j <= node_n + nf; j++) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT) { ops[n++] = cgraph->nodes[j]; }
            }
            ggml_repack_mm_group_forward((struct ggml_compute_params *) params, ops, n);
        } else if (cgraph->nodes[node_n]->op == GGML_OP_GLU) {
            ggml_repack_mm_glu_forward((struct ggml_compute_params *) params, cgraph->nodes[node_n], cgraph->nodes[node_n + nf]);
        } else if (cgraph->nodes[node_n]->op == GGML_OP_ADD) {
            ggml_compute_forward_add_rms_norm_mul_fused(params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1], cgraph->nodes[node_n + 2]);
        } else if (ggml_cpu_norm_ilp() && ggml_tail_rows_flatten()) {
            ggml_compute_forward_rms_norm_mul_ilp(params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1]);
        } else {
            ggml_compute_forward_rms_norm_mul_fused(params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1]);
        }
    }

    return nf;
}

// ---------------------------------------------------------------------------
// persistent-sched: a per-layer decode stage schedule.
//
// The graph loop takes ONE POOL-WIDE BARRIER after every computed node. That is a
// rendezvous: every thread waits for the slowest, at every node, whether or not the
// next node reads anything the slowest thread wrote. On a Maple decode step that is
// about 1000 barriers, and the v6 big-core profile put thread 0's time inside them
// at 19 percent of a 64-sequence step.
//
// This replaces the unconditional barrier with per-node dependency tracking.
//
//   - Every thread publishes a monotone progress counter: prog[t] = the number of
//     scheduler SLOTS thread t has completed in this graph. Threads walk the slots
//     of a graph in the same order, so prog[t] > g means thread t has finished its
//     slice of every slot up to and including g.
//   - Each slot carries ONE integer, wait[s]: the value every thread's counter must
//     reach before this thread may start slot s. wait[s] == 0 means no wait at all.
//     Because the walk is in order and prog is monotone, waiting for the LARGEST
//     producer subsumes every smaller one, so one integer is the whole dependency
//     set. The barrier-per-node baseline is exactly wait[s] = s.
//   - The wait is DIRECTED, not a rendezvous. A thread that is ahead is not dragged
//     back; a thread whose next slot depends on a slot everybody already passed does
//     not stop at all. That is the only mechanism here: no arithmetic, no partition
//     and no reduction order changes.
//
// Bit-identity is by construction. Every thread computes the same slice of the same
// node with the same ith/nth it would have had under the barriers; the only thing
// that changes is WHEN it is allowed to start. The planner's job is to prove that
// "when" never lets a thread read bytes another thread has not finished writing, and
// never lets a thread overwrite bytes another thread is still reading.
//
// The three hazard classes the planner checks between slots j < s (ggml_psched_indep_why):
//
//   RAW  s reads bytes j wrote.   Disjoint byte spans, or an exact row-aligned alias.
//   WAR  s writes bytes j reads.  Same test, in the other direction. This is the one
//        the graph allocator makes necessary: it is free to hand slot s the buffer of
//        a tensor whose last use was slot j.
//   WAW  s and j write the same bytes. Disjoint, or an exact row-aligned alias.
//
// "Row-aligned" means both slots partition the same number of rows with the same
// ceil-div block split and write the same layout, so row r belongs to the same thread
// in both and thread t only ever reads what thread t wrote. That is the condition the
// moe-tail barrier_run change proved on the eight consecutive expert ADDs, and this
// admits exactly the same op set for it.
//
// Plus one hazard that is not in the graph at all:
//
//   WBUF the shared cplan work buffer and the threadpool chunk counter. MUL_MAT
//        quantises src1 into wdata at a fixed offset and every thread reads it for
//        the whole node; MUL_MAT_ID keeps its chunk counters there; the per-thread
//        scratch users (ROPE, SET_ROWS, SOFT_MAX, FLASH_ATTN_EXT, TOP_K) stride
//        wdata by their OWN per-thread size, so two different such nodes running at
//        once would overlap whenever their strides differ. So: two nodes that both
//        touch the work buffer are NEVER independent. This is the 2026-09-14 item 5b
//        lesson (BitNet PPL 51.4 -> 15600) written down as a rule rather than
//        rediscovered: the shared chunk counter cannot be primed across a removed
//        barrier, so no barrier between two work-buffer users is ever removed here.
//        The matmul's internal barrier is not touched.
//
// Anything whose write set is not bounded by its dst, or whose read set is not
// bounded by its srcs, is not analysed: it gets a full wait before it and everything
// after it gets a full wait for it, which is exactly the barrier behaviour. So the
// schedule can never be weaker than the barriers it replaces.
//
// On with GGML_CPU_PSCHED=on (off when unset). When it is on it supersedes barrier_run, which
// it subsumes (an ADD chain is row-aligned at every step, so every intervening wait
// collapses to the stage entry).
// ---------------------------------------------------------------------------

#define GGML_PSCHED_MAX_SLOTS 64

struct ggml_psched_stage {
    int n;
    int gnode[GGML_PSCHED_MAX_SLOTS]; // graph node index executed at this slot
    int fuse [GGML_PSCHED_MAX_SLOTS]; // extra graph nodes consumed by fusion here
    int wait [GGML_PSCHED_MAX_SLOTS]; // progress value every thread must reach, 0 = none
    int why  [GGML_PSCHED_MAX_SLOTS]; // diagnostic: what stopped the backward scan
};

// mm-invoke: which work-buffer region a graph node is given. A pure function of the node
// index, so the compute loop and this planner agree without communicating. Node indices,
// not slot indices: a fused pair consumes two node indices and takes the region of its
// first, which is the node the loop passes to ggml_compute_forward.
int ggml_psched_wslot(int node_n, int wslots) {
    if (wslots <= 1) {
        return 0;
    }
    int r = node_n % wslots;
    return r < 0 ? r + wslots : r;
}

// Does this op touch the shared cplan work buffer or the threadpool chunk counter?
// Derived by reading every `params->wdata` and `current_chunk` use in the CPU backend.
// Unknown ops answer true, which is the safe answer.
static bool ggml_psched_wbuf(const struct ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            // add_q_f32 / add1_q_f32 stage a row through wdata when the destination is
            // quantised; the f32 path does not touch it.
            return !(n->type == GGML_TYPE_F32 &&
                     (n->src[0] == NULL || n->src[0]->type == GGML_TYPE_F32) &&
                     (n->src[1] == NULL || n->src[1]->type == GGML_TYPE_F32));
        case GGML_OP_RMS_NORM:
        case GGML_OP_GLU:
        case GGML_OP_GET_ROWS:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CLAMP:
        case GGML_OP_SCALE:
            return false;
        default:
            return true;
    }
}

// Is this op's whole effect described by its dst and src byte spans?
static bool ggml_psched_analysable(const struct ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_RMS_NORM:
        case GGML_OP_GLU:
        case GGML_OP_GET_ROWS:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CLAMP:
        case GGML_OP_SCALE:
        case GGML_OP_ROPE:
        case GGML_OP_SET_ROWS:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_DUP:
            return true;
        default:
            return false;
    }
}

// Ops that partition their destination rows with the ceil-div contiguous block split
// (get_thread_range). Row r therefore belongs to the same thread in any two of them
// that have the same row count. Deliberately the SAME set barrier_run admits: ADD,
// SUB, MUL and DIV never fuse, and their row reference is src[0], whose shape the op
// asserts equal to dst's.
static bool ggml_psched_rowsplit(const struct ggml_tensor * n, int nth) {
    // job 131: a column-split elementwise op (fewer rows than threads) does not own rows
    if (ggml_cpu_ew_colsplit() && n->src[0] != NULL && ggml_nrows(n->src[0]) < nth) {
        return false;
    }
    switch (n->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return n->type == GGML_TYPE_F32 && ggml_is_contiguous(n) && n->src[0] != NULL;
        default:
            return false;
    }
}

struct ggml_psched_slot {
    const struct ggml_tensor * dst;
    const struct ggml_tensor * src[GGML_MAX_SRC];
    int   nsrc;
    bool  wbuf;
    int   wslot;  // mm-invoke: which work-buffer region this node stages through
    bool  rows;
    int64_t nr;
};

// Two tensors are the same bytes laid out the same way.
static bool ggml_psched_exact_alias(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    return a == b || (a->data != NULL && a->data == b->data && ggml_tail_same_layout(a, b));
}

// Why a slot could not be made independent of its predecessor. Diagnostic only.
enum ggml_psched_why { PSCHED_WHY_NONE = 0, PSCHED_WHY_WBUF, PSCHED_WHY_RAW, PSCHED_WHY_WAR, PSCHED_WHY_WAW, PSCHED_WHY_OPAQUE };
static const char * ggml_psched_why_name(int w) {
    switch (w) {
        case PSCHED_WHY_WBUF:   return "wbuf";
        case PSCHED_WHY_RAW:    return "raw";
        case PSCHED_WHY_WAR:    return "war";
        case PSCHED_WHY_WAW:    return "waw";
        case PSCHED_WHY_OPAQUE: return "opaque";
        default:                return "-";
    }
}

// May slot s start without waiting for every thread to finish slot j (j < s)?
static bool ggml_psched_indep_why(const struct ggml_psched_slot * sl, int j, int s, int * why) {
    const struct ggml_psched_slot * pj = &sl[j];
    const struct ggml_psched_slot * ps = &sl[s];

    // WBUF: the work buffer and the chunk counter.
    //
    // With one shared region (the upstream cplan, GGML_CPU_WBUF_SLOTS=1) any two work-buffer
    // users collide and this is an unconditional refusal. With regions the collision is only
    // between nodes given the SAME region: different regions are different bytes and, since
    // mm-invoke change 4, different chunk counters. Everything else about the rule is
    // unchanged, including that an op the planner does not understand answers wbuf = true.
    if (pj->wbuf && ps->wbuf && pj->wslot == ps->wslot) {
        *why = PSCHED_WHY_WBUF;
        return false;
    }

    // Row-aligned: same row count, same destination layout, both contiguous f32 and
    // both split by the ceil-div block. Then row r is the same thread in both.
    const bool aligned =
        pj->rows && ps->rows &&
        pj->nr == ps->nr &&
        ggml_tail_same_layout(pj->dst, ps->dst);

    // RAW: every source of s is disjoint from j's destination, or is that destination
    // read row-aligned.
    for (int i = 0; i < ps->nsrc; i++) {
        const struct ggml_tensor * sc = ps->src[i];
        if (ggml_psched_exact_alias(sc, pj->dst)) {
            if (!aligned || !ggml_tail_same_layout(sc, ps->dst)) {
                *why = PSCHED_WHY_RAW;
                return false;
            }
            continue;
        }
        if (!ggml_tail_disjoint(sc, pj->dst)) {
            *why = PSCHED_WHY_RAW;
            return false;
        }
    }

    // WAR: s's destination is disjoint from every source j reads, or is an exact
    // row-aligned alias of it.
    for (int i = 0; i < pj->nsrc; i++) {
        const struct ggml_tensor * sc = pj->src[i];
        if (ggml_psched_exact_alias(sc, ps->dst)) {
            if (!aligned || !ggml_tail_same_layout(sc, pj->dst)) {
                *why = PSCHED_WHY_WAR;
                return false;
            }
            continue;
        }
        if (!ggml_tail_disjoint(sc, ps->dst)) {
            *why = PSCHED_WHY_WAR;
            return false;
        }
    }

    // WAW: the two destinations are disjoint or an exact row-aligned alias.
    if (ggml_psched_exact_alias(ps->dst, pj->dst)) {
        if (!aligned) {
            *why = PSCHED_WHY_WAW;
            return false;
        }
    } else if (!ggml_tail_disjoint(ps->dst, pj->dst)) {
        *why = PSCHED_WHY_WAW;
        return false;
    }

    *why = PSCHED_WHY_NONE;
    return true;
}

static void ggml_psched_add_src(struct ggml_psched_slot * p, const struct ggml_tensor * t) {
    if (t == NULL || p->nsrc >= GGML_MAX_SRC) {
        return;
    }
    p->src[p->nsrc++] = t;
}

// Build the stage that starts at graph node `node_n`. `gseq0` is the global progress
// value of its first slot. A pure function of the graph, so every thread computes the
// same stage without communicating.
static void ggml_psched_plan(
        const struct ggml_cgraph * cgraph,
        const struct ggml_cplan  * cplan,
        int node_n,
        int gseq0,
        struct ggml_psched_stage * st) {

    struct ggml_psched_slot sl[GGML_PSCHED_MAX_SLOTS];

    st->n = 0;

    int g = node_n;
    while (g < cgraph->n_nodes && st->n < GGML_PSCHED_MAX_SLOTS) {
        struct ggml_tensor * node = cgraph->nodes[g];

        if (!ggml_tail_node_live(node)) {
            g++;
            continue;
        }

        const int s = st->n;
        const int nf = ggml_cpu_fuse_len(cgraph, cplan, g);

        struct ggml_psched_slot * p = &sl[s];
        p->nsrc  = 0;
        p->rows  = false;
        p->nr    = 0;
        p->wslot = ggml_psched_wslot(g, (cplan->work_region > 0 && cplan->work_slots > 1) ? cplan->work_slots : 1);

        if (nf > 0 && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_ADD || node->op == GGML_OP_GLU)) {
            // job 129 matmul group: several destinations. Not analysed: a full wait before it,
            // and everything after it waits for it, exactly the barrier behaviour.
            p->dst  = NULL;
            p->wbuf = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_GLU;
        } else if (nf > 0) {
            // RMS_NORM + MUL: the tensor actually written is the MUL's destination and
            // the weight read is the MUL's source. Neither appears in the RMS_NORM node.
            struct ggml_tensor * mul = cgraph->nodes[g + 1];
            p->dst  = mul;
            p->wbuf = ggml_psched_wbuf(node) || ggml_psched_wbuf(mul);
            ggml_psched_add_src(p, node->src[0]);
            ggml_psched_add_src(p, node->src[1]);
            ggml_psched_add_src(p, mul->src[0] == node ? mul->src[1] : mul->src[0]);
            if (!ggml_psched_analysable(node) || !ggml_psched_analysable(mul)) {
                p->dst = NULL;
            }
        } else {
            p->dst  = node;
            p->wbuf = ggml_psched_wbuf(node);
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                ggml_psched_add_src(p, node->src[i]);
            }
            if (!ggml_psched_analysable(node)) {
                p->dst = NULL;
            }
            if (ggml_psched_rowsplit(node, cplan->n_threads)) {
                p->rows = true;
                p->nr   = ggml_nrows(node->src[0]);
            }
        }

        st->gnode[s] = g;
        st->fuse [s] = nf;

        st->why[s] = PSCHED_WHY_NONE;

        if (s == 0) {
            // Stage entry drains everything before it, so the planner never has to
            // reason across a stage boundary.
            st->wait[s] = gseq0;
        } else if (p->dst == NULL) {
            // Not analysed: behave exactly like the barrier.
            st->wait[s] = gseq0 + s;
            st->why [s] = PSCHED_WHY_OPAQUE;
        } else {
            // Scan back and stop at the first slot this one is not independent of.
            // Everything earlier is subsumed because prog is monotone per thread.
            int w = 0;
            for (int j = s - 1; j >= 0; j--) {
                int why = PSCHED_WHY_OPAQUE;
                if (sl[j].dst == NULL || !ggml_psched_indep_why(sl, j, s, &why)) {
                    w = gseq0 + j + 1;
                    st->why[s] = why;
                    break;
                }
            }
            st->wait[s] = w;
        }

        GGML_ASSERT(st->wait[s] <= gseq0 + s); // a slot never waits for itself

        st->n++;
        g += 1 + nf;
    }

    GGML_ASSERT(st->n > 0);
}

// GGML_PSCHED_STATS=1 accounts the plan, not the time: how many slots a graph has and
// how many of them still take a wait that is the full barrier the loop would have taken
// anyway. Thread 0 only, so it costs nothing on the other threads and nothing at all
// when the variable is unset.
static int      ggml_psched_f_stats = -1;
static uint64_t ggml_psched_n_graph = 0;
static uint64_t ggml_psched_n_slot  = 0;
static uint64_t ggml_psched_n_full  = 0;  // wait == the immediately preceding slot
static uint64_t ggml_psched_n_free  = 0;  // no wait at all
static uint64_t ggml_psched_n_skip  = 0;  // waits for something earlier than the previous slot

static void ggml_psched_stats_dump(void) {
    fprintf(stderr,
            "psched: graphs=%llu slots=%llu full=%llu skip=%llu free=%llu  (%.1f%% of slots keep a full barrier)\n",
            (unsigned long long) ggml_psched_n_graph,
            (unsigned long long) ggml_psched_n_slot,
            (unsigned long long) ggml_psched_n_full,
            (unsigned long long) ggml_psched_n_skip,
            (unsigned long long) ggml_psched_n_free,
            ggml_psched_n_slot ? 100.0*(double)ggml_psched_n_full/(double)ggml_psched_n_slot : 0.0);
}

// GGML_PSCHED_DUMP=<n>: print the plan of the first n slots of the first graph.
static int ggml_psched_f_dump = -1;
static void ggml_psched_dump(const struct ggml_cgraph * cgraph, const struct ggml_psched_stage * st, int gseq0) {
    if (ggml_psched_f_dump < 0) {
        const char * e = getenv("GGML_PSCHED_DUMP");
        ggml_psched_f_dump = e ? atoi(e) : 0;
    }
    for (int s = 0; s < st->n && ggml_psched_f_dump > 0; s++, ggml_psched_f_dump--) {
        const struct ggml_tensor * n = cgraph->nodes[st->gnode[s]];
        fprintf(stderr, "psched %4d %-16s %-24s wait=%-6d %s%s\n",
                gseq0 + s, ggml_op_name(n->op), n->name, st->wait[s],
                st->wait[s] == gseq0 + s ? "FULL " : (st->wait[s] == 0 ? "FREE " : "SKIP "),
                ggml_psched_why_name(st->why[s]));
    }
}

static void ggml_psched_stats(const struct ggml_psched_stage * st, int gseq0) {
    if (ggml_psched_f_stats < 0) {
        const char * e = getenv("GGML_PSCHED_STATS");
        ggml_psched_f_stats = (e != NULL && atoi(e) == 1) ? 1 : 0;
        if (ggml_psched_f_stats) {
            atexit(ggml_psched_stats_dump);
        }
    }
    if (!ggml_psched_f_stats) {
        return;
    }
    for (int s = 0; s < st->n; s++) {
        ggml_psched_n_slot++;
        if (st->wait[s] == gseq0 + s) {
            ggml_psched_n_full++;
        } else if (st->wait[s] == 0) {
            ggml_psched_n_free++;
        } else {
            ggml_psched_n_skip++;
        }
    }
}

static inline void ggml_psched_publish(struct ggml_threadpool * tp, int ith, int v) {
    atomic_store_explicit(&tp->psched_prog[ith].v, v, memory_order_release);
}

static inline void ggml_psched_wait(struct ggml_threadpool * tp, int w, int nth) {
    if (w <= 0) {
        return;
    }
    for (int u = 0; u < nth; u++) {
        while (atomic_load_explicit(&tp->psched_prog[u].v, memory_order_acquire) < w) {
            ggml_thread_cpu_relax();
        }
    }
}

#ifdef GGML_OUTSIDE_TRACE
// role of a node: its name less a trailing "-<layer>"
static void ggml_ot_role(const struct ggml_tensor * t, char * out, size_t n) {
    snprintf(out, n, "%s", t->name);
    char * d = strrchr(out, '-');
    if (d && d[1] >= '0' && d[1] <= '9') { *d = 0; }
    if (out[0] == 0 || strncmp(out, "node_", 5) == 0 || strchr(out, ' ') != NULL) { snprintf(out, n, "(%s)", ggml_op_desc(t)); }
}
struct ot_agg { char role[64]; char op[24]; char type[16]; int count; double comp, compmax, wall, ibar, waiton, ibarmax, macs, bytes, pre; char cls[24]; };
// job 130: work from the shapes. Multiply-accumulates, and the bytes of weights (matmuls) or of the
// K and V views (attention). Upper bounds where the op skips work it cannot see from shapes (masked
// attention positions; experts no row picked).
static void ggml_ot_work(const struct ggml_tensor * n, double * macs, double * bytes, const char ** type) {
    *macs = 0; *bytes = 0; *type = "-";
    if (n->op == GGML_OP_MUL_MAT) {
        const struct ggml_tensor * a = n->src[0], * b = n->src[1];
        *macs  = (double) a->ne[0] * (double) a->ne[1] * (double) b->ne[1] * (double) b->ne[2] * (double) b->ne[3];
        *bytes = (double) ggml_nbytes(a);
        *type  = ggml_type_name(a->type);
    } else if (n->op == GGML_OP_MUL_MAT_ID) {
        const struct ggml_tensor * a = n->src[0], * ids = n->src[2];
        const double used = (double) ids->ne[0] * (double) ids->ne[1];
        *macs  = (double) a->ne[0] * (double) a->ne[1] * used;
        const double per_expert = (double) ggml_nbytes(a) / (double) a->ne[2];
        *bytes = per_expert * (used < (double) a->ne[2] ? used : (double) a->ne[2]);
        *type  = ggml_type_name(a->type);
    } else if (n->op == GGML_OP_FLASH_ATTN_EXT) {
        const struct ggml_tensor * q = n->src[0], * k = n->src[1], * v = n->src[2];
        *macs  = (double) (k->ne[0] + v->ne[0]) * (double) k->ne[1] * (double) q->ne[1] * (double) q->ne[2] * (double) q->ne[3];
        *bytes = (double) ggml_nbytes(k) + (double) ggml_nbytes(v);
        *type  = ggml_type_name(k->type);
    }
}
static void ggml_ot_open(void) {
    if (!ot_file_init) {
        ot_file_init = 1;
        const char * f = getenv("GGML_OUTSIDE_TRACE_FILE");
        ot_file = f ? fopen(f, "a") : NULL;
    }
}
// job 130: a caller (chainbench) marks where one cell ends and the next begins
static int ot_in_mark;   // job 227: inside a caller's mark (between "M <text>" and "M ... end")
void ggml_ot_mark(const char * text) {
    ggml_ot_open();
    const size_t tl = strlen(text);
    ot_in_mark = !(tl >= 4 && strcmp(text + tl - 4, " end") == 0);
    if (ot_file) { fprintf(ot_file, "M %s\n", text); fflush(ot_file); }
}
static void ggml_ot_dump(const struct ggml_cgraph * cgraph, int nth, uint64_t tend) {
    static int f_written = 0;
    ggml_ot_open();
    if (!ot_file) { return; }
    if (!f_written) { f_written = 1; fprintf(ot_file, "F freq=%llu nth=%d\n", (unsigned long long) ggml_ot_freq(), nth); }
    static struct ot_agg ag[256];
    int ot_overflow = 0;
    int na = 0;
    int64_t ntok = -1;
    int prev = -1;
    uint64_t tmin1 = UINT64_MAX;
    double tailsum = 0;
    for (int n = 0; n < cgraph->n_nodes; n++) {
        const struct ggml_tensor * node = cgraph->nodes[n];
        if (ot_rec[0][n].t1 == 0) { continue; }
        if (ntok < 0 && node->op == GGML_OP_MUL_MAT) { ntok = node->src[1]->ne[1]; }
        char role[64]; ggml_ot_role(node, role, sizeof role);
        int a = 0;
        for (; a < na; a++) { if (strcmp(ag[a].role, role) == 0 && strcmp(ag[a].op, ggml_op_desc(node)) == 0) { break; } }
        if (a == na) {
            if (na == 256) { a = 255; ot_overflow = 1; } else {
                na++; memset(&ag[a], 0, sizeof ag[a]);
                snprintf(ag[a].role, sizeof ag[a].role, "%s", role);
                snprintf(ag[a].op, sizeof ag[a].op, "%s", ggml_op_desc(node));
            }
        }
        uint64_t mn = UINT64_MAX, mx = 0; double cmax = 0, bmax = 0;
        for (int t = 0; t < nth; t++) {
            const ot_rec_t * r = &ot_rec[t][n];
            ag[a].comp += (double) r->comp; ag[a].ibar += (double) r->ibar; ag[a].pre += (double) r->pre;
            if ((double) (r->comp + r->ibar) > cmax) { cmax = (double) (r->comp + r->ibar); }
            if ((double) r->ibar > bmax) { bmax = (double) r->ibar; }
            if (r->t1 < mn) { mn = r->t1; }
            if (r->t2 > mx) { mx = r->t2; }
        }
        if (mn < tmin1) { tmin1 = mn; }
        {
            // work of every node the slot consumed (a fused slot runs several graph nodes); the slot is
            // classed by its member with the most work, or by a norm member if none has work
            double best = -1; const char * bop = ggml_op_desc(node); int has_norm = 0;
            for (int j = n; j < cgraph->n_nodes && (j == n || ot_rec[0][j].t1 == 0); j++) {
                const struct ggml_tensor * mj = cgraph->nodes[j];
                if (ggml_op_is_empty(mj->op) || (mj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { continue; }
                double wm, wb; const char * ty; ggml_ot_work(mj, &wm, &wb, &ty);
                ag[a].macs += wm; ag[a].bytes += wb;
                if (wm > 0 && ag[a].type[0] == 0) { snprintf(ag[a].type, sizeof ag[a].type, "%s", ty); }
                if (wm > best && wm > 0) { best = wm; bop = ggml_op_desc(mj); }
                if (mj->op == GGML_OP_RMS_NORM || mj->op == GGML_OP_NORM) { has_norm = 1; }
            }
            if (best <= 0 && has_norm) { bop = "RMS_NORM"; }
            snprintf(ag[a].cls, sizeof ag[a].cls, "%s", bop);
        }
        ag[a].count++; ag[a].compmax += cmax; ag[a].wall += (double) (mx - mn); ag[a].ibarmax += bmax;
        // the wait before THIS node is attributed to the previous computed node
        if (prev >= 0) {
            for (int t = 0; t < nth; t++) { ag[prev].waiton += (double) ot_rec[t][n].wait; }
        }
        prev = a;
    }
    // tail: every thread waits from its last node's end to the end of the graph
    for (int t = 0; t < nth; t++) {
        uint64_t last = 0;
        for (int n = cgraph->n_nodes - 1; n >= 0; n--) { if (ot_rec[t][n].t2) { last = ot_rec[t][n].t2; break; } }
        if (last && tend > last) { tailsum += (double) (tend - last); }
    }
    if (prev >= 0) { ag[prev].waiton += tailsum; }
    uint64_t emax = 0;
    for (int t = 0; t < nth; t++) { if (ot_enter[t] > emax) { emax = ot_enter[t]; } }
    fprintf(ot_file, "G seq=%llu nodes=%d ntok=%lld overflow=%d wall=%llu gap=%llu enter=%llu first=%llu\n",
            (unsigned long long) ot_g_seq, cgraph->n_nodes, (long long) ntok, ot_overflow,
            (unsigned long long) (tend - ot_g_begin),
            (unsigned long long) (ot_g_prev_end ? ot_g_begin - ot_g_prev_end : 0),
            (unsigned long long) (emax - ot_g_begin),
            (unsigned long long) (tmin1 == UINT64_MAX ? 0 : tmin1 - ot_g_begin));
    // job 227 (trace builds only): GGML_OT_NODES=1 writes, for graphs inside a caller's mark, one line per computed slot:
    // "N node op role | t1min t2max t1_0 t2_0 comp ibar compmax" (ticks; times relative to the graph start; t1_0 and t2_0 are
    // thread 0's; comp and ibar summed over threads). The frontier max(t2max) over slots partitions the graph wall by slot
    // without the overlap of slot walls, which is what the fixed-cost attribution needs.
    {
        static int nd = -1;
        if (nd < 0) { const char * e = getenv("GGML_OT_NODES"); nd = (e && e[0] == '1') ? 1 : 0; }
        if (nd && ot_in_mark) {
            for (int n = 0; n < cgraph->n_nodes; n++) {
                if (ot_rec[0][n].t1 == 0) { continue; }
                char role[64]; ggml_ot_role(cgraph->nodes[n], role, sizeof role);
                uint64_t mn = UINT64_MAX, mx = 0, cs = 0, bs = 0, cm = 0;
                for (int t = 0; t < nth; t++) {
                    const ot_rec_t * r = &ot_rec[t][n];
                    if (r->t1 && r->t1 < mn) { mn = r->t1; }
                    if (r->t2 > mx) { mx = r->t2; }
                    cs += r->comp; bs += r->ibar; if (r->comp > cm) { cm = r->comp; }
                }
                fprintf(ot_file, "N %d %s %s | %lld %lld %lld %lld %llu %llu %llu\n", n, ggml_op_desc(cgraph->nodes[n]), role,
                        (long long) (mn - ot_g_begin), (long long) (mx - ot_g_begin),
                        (long long) (ot_rec[0][n].t1 - ot_g_begin), (long long) (ot_rec[0][n].t2 - ot_g_begin),
                        (unsigned long long) cs, (unsigned long long) bs, (unsigned long long) cm);
            }
        }
    }
    // job 134 (trace builds only): GGML_OT_PERTHREAD=1 also writes one line per computed node with every
    // thread's compute, own-barrier time, start and end relative to the graph start, and its wait before
    // the node: "T node op role | comp ibar t1 t2 wait (x nth)"
    {
        static int pt = -1;
        if (pt < 0) { const char * e = getenv("GGML_OT_PERTHREAD"); pt = (e && e[0] == '1') ? 1 : 0; }
        if (pt) {
            for (int n = 0; n < cgraph->n_nodes; n++) {
                if (ot_rec[0][n].t1 == 0) { continue; }
                char role[64]; ggml_ot_role(cgraph->nodes[n], role, sizeof role);
                fprintf(ot_file, "T %d %s %s |", n, ggml_op_desc(cgraph->nodes[n]), role);
                for (int t = 0; t < nth; t++) {
                    const ot_rec_t * r = &ot_rec[t][n];
                    fprintf(ot_file, " %llu %llu %lld %lld %llu", (unsigned long long) r->comp, (unsigned long long) r->ibar,
                            (long long) (r->t1 - ot_g_begin), (long long) (r->t2 - ot_g_begin), (unsigned long long) r->wait);
                }
                fputc('\n', ot_file);
            }
        }
    }
    for (int a = 0; a < na; a++) {
        fprintf(ot_file, "R %s %s %d %.0f %.0f %.0f %.0f %.0f %.0f\n", ag[a].role, ag[a].op, ag[a].count,
                ag[a].comp, ag[a].compmax, ag[a].wall, ag[a].ibar, ag[a].ibarmax, ag[a].waiton);
        fprintf(ot_file, "W %s %s %s %.0f %.0f %.0f %s\n", ag[a].role, ag[a].op, ag[a].type[0] ? ag[a].type : "-", ag[a].macs, ag[a].bytes, ag[a].pre, ag[a].cls);
    }
}
#endif


// ---------------------------------------------------------------------------
// Job 138f: barrier-light small-node runs (GGML_CPU_SMALL_RUN=on|off|trace, default off).
//
// At one user a decode graph is mostly small nodes (DeepSeek-V4: 4117 of 4972 computed nodes per
// token), and every node ends with a pool-wide barrier whose cost grows with the thread count
// (about 2.3 us at 48 threads on Graviton4, section 19 of the frontier-formats findings). A run is
// a sequence of consecutive live nodes whose op is on the allow-list below and whose output (for
// SET_ROWS: the rows written) is at most GGML_CPU_SMALL_RUN_BYTES (default 32768). Thread 0 computes
// the run's nodes in graph order with a single-thread copy of the params (ith 0, nth 1), the stock
// forward of each node; the other threads skip them; everyone meets at ONE barrier after the run.
//
// Bit-identical by construction: every allow-listed op is row-local (each output row is computed
// by one thread from its inputs in a fixed order, whichever thread and whatever nth), none has an
// internal barrier, and thread 0 executing the nodes in graph order is the single-thread execution
// of the same nodes, so no ordering hazard exists inside a run. The barrier before the run (after
// the previous node) and the one after it are the ones the stock loop takes there.
//
// A run never includes a node that heads a fused slot (ggml_cpu_fuse_len > 0: MUL_MAT groups,
// GLU + MUL_MAT, ADD + RMS_NORM + MUL, RMS_NORM + MUL), so fusions keep running as fused slots, and
// a run never starts inside a moe-tail barrier-elision run. Off under persistent-sched, with an
// abort callback, and at one thread. A run needs at least two nodes (one node saves nothing).
// job 139c: GGML_CPU_SMALL_RUN_EXT=on adds ops read in ops.cpp to be row-local (output rows partitioned by ith/nth,
// each row computed alone, per-thread scratch at wdata + ith, no internal barrier): the DeepSeek-V4 hyper-connection
// ops, the lightning indexer and TOP_K. It also sizes SET_ROWS by the rows it writes (src[1]), not by the whole
// destination cache (src[0]), which kept every KV write out of runs.
static bool ggml_small_run_op_ext(const struct ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_DSV4_HC_PRE: case GGML_OP_DSV4_HC_POST: case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_LIGHTNING_INDEXER: case GGML_OP_TOP_K:
            return true;
        default:
            return false;
    }
}
static bool ggml_small_run_op(const struct ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV:
        case GGML_OP_SCALE: case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_CLAMP: case GGML_OP_FILL:
        case GGML_OP_UNARY: case GGML_OP_GLU:
        case GGML_OP_GET_ROWS: case GGML_OP_SET_ROWS: case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_DUP:
        case GGML_OP_CONCAT: case GGML_OP_REPEAT:
        case GGML_OP_RMS_NORM: case GGML_OP_NORM: case GGML_OP_ROPE:
        case GGML_OP_SUM_ROWS: case GGML_OP_ARGSORT: case GGML_OP_SOFT_MAX:
            return true;
        default:
            return false;
    }
}

struct ggml_small_run_cfg { int mode; size_t bytes; int maxn; int minth; int ext; int fused; int team; const char * plan; };   // mode: 0 off, 1 on, 2 trace
static struct ggml_small_run_cfg ggml_small_run_read(void) {
    struct ggml_small_run_cfg c = { 0, 32768, 64, 40, 0, 0, 1, NULL };
    const char * e = getenv("GGML_CPU_SMALL_RUN");
    if (e) { c.mode = strcmp(e, "trace") == 0 ? 2 : strcmp(e, "on") == 0 ? 1 : 0; }
    const char * b = getenv("GGML_CPU_SMALL_RUN_BYTES"); if (b) { long v = atol(b); c.bytes = v < 0 ? 0 : (size_t) v; }
    const char * m = getenv("GGML_CPU_SMALL_RUN_MAX");   if (m) { int v = atoi(m); c.maxn = v < 2 ? 2 : v; }
    // job 138h: runs only at or above this many threads (default 40). Session 5 (DSV4 on Graviton4): +4.1 percent
    // at 48 threads, +6.7 at 64, neutral at 24 and 32, and about 1.00 at 10 on the Spark.
    const char * t = getenv("GGML_CPU_SMALL_RUN_MIN_THREADS"); if (t) { int v = atoi(t); c.minth = v < 2 ? 2 : v; }
    // job 139c, each default off (so comb10 is unchanged): EXT (the allow-list above), FUSED (ADD + RMS_NORM + MUL and
    // RMS_NORM + MUL fused slots join runs), TEAM=K (the first K threads compute a run, rows split, team barrier),
    // PLAN=<file> (thread 0 writes each graph's run plan and the reason every non-run node was left out)
    const char * x = getenv("GGML_CPU_SMALL_RUN_EXT");   if (x) { c.ext   = strcmp(x, "on") == 0; }
    const char * f = getenv("GGML_CPU_SMALL_RUN_FUSED"); if (f) { c.fused = strcmp(f, "on") == 0; }
    const char * k = getenv("GGML_CPU_SMALL_RUN_TEAM");  if (k) { int v = atoi(k); c.team = v < 1 ? 1 : (v > 16 ? 16 : v); }
    c.plan = getenv("GGML_CPU_SMALL_RUN_PLAN");
    return c;
}
bool ggml_small_run_enabled(void) { return ggml_small_run_read().mode != 0; }

static atomic_llong ggml_small_run_n_runs, ggml_small_run_n_nodes, ggml_small_run_n_graphs;
static atomic_int   ggml_small_run_report_set;
static void ggml_small_run_report(void) {
    fprintf(stderr, "SMALL_RUN trace: graphs %lld runs %lld nodes-in-runs %lld (barriers saved %lld)\n",
            (long long) atomic_load(&ggml_small_run_n_graphs), (long long) atomic_load(&ggml_small_run_n_runs),
            (long long) atomic_load(&ggml_small_run_n_nodes),
            (long long) (atomic_load(&ggml_small_run_n_nodes) - atomic_load(&ggml_small_run_n_runs)));
}

static size_t ggml_small_run_bytes(const struct ggml_tensor * n, const struct ggml_small_run_cfg * cfg) {
    if (n->op == GGML_OP_SET_ROWS) { return cfg->ext ? ggml_nbytes(n->src[1]) : ggml_nbytes(n->src[0]); }
    return ggml_nbytes(n);
}
// job 139c: the number of EXTRA graph nodes node i occupies in a run (0 = a plain node; nf > 0 = a fused slot of
// nf + 1 nodes), or -1 with *why set if node i cannot join a run. why: 1 op, 2 size, 3 fused head (FUSED off or a
// matmul/GLU slot), 4 a fused slot member too large
static int ggml_small_run_node_len(const struct ggml_cgraph * cgraph, const struct ggml_cplan * cplan, int i, const struct ggml_small_run_cfg * cfg, int * why) {
    const struct ggml_tensor * n = cgraph->nodes[i];
    if (!(ggml_small_run_op(n) || (cfg->ext && ggml_small_run_op_ext(n)))) { *why = 1; return -1; }
    const int nf = ggml_cpu_fuse_len(cgraph, cplan, i);
    if (nf > 0) {
        if (!cfg->fused || !(n->op == GGML_OP_ADD || n->op == GGML_OP_RMS_NORM)) { *why = 3; return -1; }
        for (int j = i; j <= i + nf; j++) { if (ggml_small_run_bytes(cgraph->nodes[j], cfg) > cfg->bytes) { *why = 4; return -1; } }
        return nf;
    }
    if (ggml_small_run_bytes(n, cfg) > cfg->bytes) { *why = 2; return -1; }
    return 0;
}
static bool ggml_small_run_node_ok(const struct ggml_cgraph * cgraph, const struct ggml_cplan * cplan, int i, const struct ggml_small_run_cfg * cfg) {
    int why = 0;
    return ggml_small_run_node_len(cgraph, cplan, i, cfg, &why) >= 0;
}

// one past the last node of the run starting at node_n (a live node), or node_n if no run starts here
static int ggml_small_run_end(const struct ggml_cgraph * cgraph, const struct ggml_cplan * cplan, int node_n, const struct ggml_small_run_cfg * cfg) {
    int why = 0;
    const int nf0 = ggml_small_run_node_len(cgraph, cplan, node_n, cfg, &why);
    if (nf0 < 0) { return node_n; }
    int admitted = 1, run_end = node_n + nf0 + 1;
    for (int scan = node_n + nf0 + 1; scan < cgraph->n_nodes && admitted < cfg->maxn; ) {
        const struct ggml_tensor * c = cgraph->nodes[scan];
        if (ggml_op_is_empty(c->op) || (c->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { scan++; continue; }   // views and NOPs: stepped over, never admitted
        const int nf = ggml_small_run_node_len(cgraph, cplan, scan, cfg, &why);
        if (nf < 0) { break; }
        admitted++; run_end = scan + nf + 1; scan = run_end;
    }
    return admitted >= 2 ? run_end : node_n;
}

// job 139c: the team barrier (sense-reversing, first K threads of this pool)
static inline void ggml_small_team_barrier(struct ggml_threadpool * tp, int k) {
    const int g = atomic_load_explicit(&tp->small_team_gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&tp->small_team_cnt, 1, memory_order_acq_rel) == k - 1) {
        atomic_store_explicit(&tp->small_team_cnt, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tp->small_team_gen, 1, memory_order_release);
    } else {
        while (atomic_load_explicit(&tp->small_team_gen, memory_order_acquire) == g) { ggml_thread_cpu_relax(); }
    }
}

// job 139c: GGML_CPU_SMALL_RUN_PLAN=<file>: for up to 64 graphs, one line per computed node (index, op, name, bytes,
// fuse_len, verdict: RUN / SOLO (eligible but no eligible neighbour) / OP / SIZE / FUSEDHEAD / FUSEDSIZE), a G line
// per graph with the number of computed nodes, runs and nodes in runs
static void ggml_small_run_plan_dump(const struct ggml_cgraph * cgraph, const struct ggml_cplan * cplan, const struct ggml_small_run_cfg * cfg, int nth) {
    static atomic_int n_dumped;
    if (atomic_fetch_add(&n_dumped, 1) >= 64) { return; }
    FILE * f = fopen(cfg->plan, "a");
    if (!f) { return; }
    int n_comp = 0, n_runs = 0, n_in = 0;
    const char * vname[5] = { "SOLO", "OP", "SIZE", "FUSEDHEAD", "FUSEDSIZE" };
    for (int i = 0; i < cgraph->n_nodes; ) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { i++; continue; }
        const int e = ggml_small_run_end(cgraph, cplan, i, cfg);
        if (e > i) {
            n_runs++;
            for (int k = i; k < e; k++) {
                const struct ggml_tensor * c = cgraph->nodes[k];
                if (ggml_op_is_empty(c->op) || (c->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { continue; }
                n_comp++; n_in++;
                fprintf(f, "N %d %s %s %zu %d RUN\n", k, ggml_op_desc(c), c->name, ggml_small_run_bytes(c, cfg), ggml_cpu_fuse_len(cgraph, cplan, k));
            }
            i = e;
        } else {
            int why = 0;
            const int nf = ggml_small_run_node_len(cgraph, cplan, i, cfg, &why);
            const int fl = ggml_cpu_fuse_len(cgraph, cplan, i);
            n_comp += 1 + (fl > 0 ? fl : 0);
            fprintf(f, "N %d %s %s %zu %d %s\n", i, ggml_op_desc(n), n->name, ggml_small_run_bytes(n, cfg), fl, nf >= 0 ? vname[0] : vname[why]);
            i += 1 + (fl > 0 ? fl : 0);
        }
    }
    fprintf(f, "G nodes %d computed %d runs %d in_runs %d nth %d bytes %zu ext %d fused %d team %d\n", cgraph->n_nodes, n_comp, n_runs, n_in, nth, cfg->bytes, cfg->ext, cfg->fused, cfg->team);
    fclose(f);
}

// ---------------- stock graph loop ----------------
// Stock's fusion pass and graph loop, verbatim from the base (only renamed). With every fork switch
// off (ggml_cpu_fork_active() false) the pool runs these, so the off path is stock's code.
static int ggml_cpu_try_fuse_ops_stock(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}

static thread_ret_t ggml_graph_compute_thread_stock(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
        // fork fields of ggml_compute_params, zero as stock never sets them
        /*.wslot      =*/ 0,
        /*.mm_weight_bytes =*/ 0,
        /*.spec_verify      =*/ false,
        /*.decode_kv_chunks =*/ 0,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops_stock(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    if (!ggml_cpu_fork_active()) {
        return ggml_graph_compute_thread_stock(data);
    }
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;
    ggml_bar_ith = state->ith;   // job 141: the tree barrier needs the caller's index

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
        /*.wslot      =*/ 0,
        /*.mm_weight_bytes =*/ cplan->mm_weight_bytes,
        /*.spec_verify      =*/ cplan->spec_verify,
        /*.decode_kv_chunks =*/ cplan->decode_kv_chunks,
    };

    // mm-invoke: work-buffer regions. A node's region is a pure function of its index, so
    // every thread hands the same node the same bytes without communicating, and the
    // schedule planner derives the same mapping (ggml_psched_wslot).
    const int    wslots  = (cplan->work_region > 0 && cplan->work_slots > 1) ? cplan->work_slots : 1;
    const size_t wregion = cplan->work_region;

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    // persistent-sched: per-node dependency tracking in place of the pool-wide barrier.
    // Off at one thread (where every barrier is already a no-op) and off when an abort
    // callback is installed, because abort is polled per node by thread 0 alone and a
    // dependency schedule lets threads sit on different nodes. Supersedes barrier_run.
    const bool psched = ggml_psched_enabled() && cplan->abort_callback == NULL && params.nth > 1;

    // moe-tail: barrier elision run. Pure function of the graph and nth, so every
    // thread computes the same boundaries. Off when an abort callback is installed.
    const bool tail_runs = !psched && ggml_tail_barrier_run() && cplan->abort_callback == NULL;
    int tail_run_end = -1;

    // job 138f: barrier-light small-node runs (see ggml_small_run_end)
    struct ggml_small_run_cfg srcfg = ggml_small_run_read();
    // job 227 round 2 (GGML_CPU_J227_RUN_VERIFY = a comma list of bytes=N, ext, fused, or off; read per graph; default
    // "bytes=131072,fused" since session 59c (EXT is harmful: it puts the lightning indexer on the team)): in a
    // marked speculative verify compute only, the small-run limits are raised: the output byte limit to N (a verify's row-local
    // ops on [4096, w] or [16384, w] F32 outputs exceed the 32 KB limit from w = 2 or 3, so they leave the runs and each pays a
    // synchronisation across the whole pool), the EXT allow-list (hyper-connection ops, the lightning indexer, TOP_K) and FUSED
    // slots (ADD + RMS_NORM + MUL, RMS_NORM + MUL) join runs. Hypothesis: most of the 3.6 to 4.3 ms of fixed multi-row cost left in
    // small ops (session 59's nd59) is that synchronisation. Exact: runs compute their nodes in graph order on the team with each
    // row by one thread (job 138f / 139c's argument; EXT and FUSED were gated for runs in job 139c); no node's arithmetic changes.
    // Ablate: GGML_CPU_J227_RUN_VERIFY=off.
    if (cplan->spec_verify) {
        const char * e = getenv("GGML_CPU_J227_RUN_VERIFY");
        // fork: off when unset; the measured setting is GGML_CPU_J227_RUN_VERIFY=bytes=131072,fused
        if (e && e[0] && strcmp(e, "off") != 0) {
            const char * b = strstr(e, "bytes="); if (b) { const long v = atol(b + 6); if (v > 0) { srcfg.bytes = (size_t) v; } }
            if (strstr(e, "ext"))   { srcfg.ext = 1; }
            if (strstr(e, "fused")) { srcfg.fused = 1; }
        }
    }
    // barrier mode (psched off) and dependency-schedule mode (psched on, the fork's default) both take runs.
    // Under psched, thread 0 first waits until every thread has finished every slot before the run (thread 0
    // now reads all rows of the run's inputs, not only its own), the other threads skip the run's slots but keep
    // publishing progress (a waiter still needs thread 0's progress, and thread 0 publishes only after computing),
    // and every thread waits at the end of the run until all have passed it, so no row-aligned wait the schedule
    // omitted can observe a row thread 0 has not yet written.
    const bool sruns = srcfg.mode != 0 && cplan->abort_callback == NULL && params.nth > 1 && params.nth >= srcfg.minth;
    int srun_end = -1, srun_start = -1;
    int steam = srcfg.team < params.nth ? srcfg.team : params.nth;   // job 139c: team size, 1 = thread 0 alone
    // job 227 (GGML_CPU_J227_TEAM_VERIFY=K, read per graph, default 4 since session 59b; 0 or 1 = off): in a marked speculative verify compute, small
    // runs are computed by a team of the first K threads (job 139c's team mode, rows split by ith / nth over the team, team
    // barrier between nodes) instead of thread 0 alone. Hypothesis: at verify widths the run's serial work (the router's
    // argsort, its top-k weights and the other row-local small ops) grows by row, and splitting rows across the team removes
    // that per-row serial cost. Exact: every allow-listed op is row-local (each output row computed by one thread in a fixed
    // order whatever nth), which is what job 139c's team mode relies on. Ablate: unset or 0.
    {
        const char * e = getenv("GGML_CPU_J227_TEAM_VERIFY");
        const int kv = e ? atoi(e) : 0;   // fork: off when unset; the measured setting is 4 (with FA_VSTEAL); 0 or 1 = off
        if (kv > 1 && cplan->spec_verify) { steam = kv < params.nth ? kv : params.nth; if (steam > 16) { steam = 16; } }
    }
    if (sruns && srcfg.plan && state->ith == 0) { ggml_small_run_plan_dump(cgraph, cplan, &srcfg, params.nth); }
    if (srcfg.mode == 2 && state->ith == 0) {   // job 138h: counted and reported whether or not runs apply at this nth
        atomic_fetch_add(&ggml_small_run_n_graphs, 1);
        if (atomic_exchange(&ggml_small_run_report_set, 1) == 0) { atexit(ggml_small_run_report); }
    }

    struct ggml_psched_stage st;
    int psched_slot = 0;
    int psched_seq  = 0;
    st.n = 0;

#ifdef GGML_OUTSIDE_TRACE
    const int ot_ith = state->ith;
    if (ot_ith >= OT_MAXT)              { GGML_ABORT("OUTSIDE_TRACE: thread %d >= OT_MAXT %d", ot_ith, OT_MAXT); }
    if (cgraph->n_nodes > OT_MAXN)      { GGML_ABORT("OUTSIDE_TRACE: graph has %d nodes > OT_MAXN %d", cgraph->n_nodes, OT_MAXN); }
    ot_enter[ot_ith] = ggml_ot_now();
    memset(ot_rec[ot_ith], 0, sizeof(ot_rec_t) * (size_t) cgraph->n_nodes);
    uint64_t ot_b_prev = ot_bar;   // barrier ticks at the end of the previous node
#endif

    if (psched) {
        // Every counter is zero before anyone publishes.
        ggml_psched_publish(tp, state->ith, 0);
        ggml_barrier(state->threadpool);
    }

    struct k154_state k154st;   // job 154
    k154_state_init(&k154st);
    const int k154f = k154_flags();

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (k154f & 1) {   // job 154: prefetch the next matmul's first-chunk weights (hint only)
            k154_hook(cgraph, node_n, state->ith, params.nth, &k154st, k154f);
        }

        if (sruns && !psched && node_n >= srun_end && node_n >= tail_run_end) {
            srun_end = ggml_small_run_end(cgraph, cplan, node_n, &srcfg);
            if (srcfg.mode == 2 && state->ith == 0 && srun_end > node_n) {
                atomic_fetch_add(&ggml_small_run_n_runs, 1);
                for (int k = node_n; k < srun_end; k++) {
                    const struct ggml_tensor * c = cgraph->nodes[k];
                    if (!ggml_op_is_empty(c->op) && (c->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) { atomic_fetch_add(&ggml_small_run_n_nodes, 1); }
                }
            }
        }
        if (sruns && !psched && node_n < srun_end) {
            // job 139c: a fused slot (FUSED on) is one run item of nf + 1 nodes; every thread derives nf the same way
            const int srun_nf = srcfg.fused ? ggml_cpu_fuse_len(cgraph, cplan, node_n) : 0;
#ifdef GGML_OUTSIDE_TRACE
            const uint64_t ot_s0 = ggml_ot_now();
            uint64_t ot_c0 = ot_s0, ot_c1 = ot_s0;   // job 138h: compute window (team threads only); the rest of the node is wait
            const int ot_n0_run = node_n;
#endif
            const bool srun_last = node_n + srun_nf + 1 >= srun_end;
            if (state->ith < steam) {
                struct ggml_compute_params p1 = params;
                if (wslots > 1) {
                    p1.wslot = ggml_psched_wslot(node_n, wslots);
                    p1.wdata = (char *) cplan->work_data + (size_t) p1.wslot * wregion;
                    p1.wsize = wregion;
                }
                p1.ith = state->ith;
                p1.nth = steam;
#ifdef GGML_SMALL_RUN_FAULT
                if (!srun_last)   // deliberately broken build: the last item of every run is not computed
#endif
                {
#ifdef GGML_OUTSIDE_TRACE
                ot_c0 = ggml_ot_now();
#endif
#ifdef GGML_SMALL_RUN_TEAM_FAULT
                if (!(steam > 1 && state->ith == steam - 1 && node->type == GGML_TYPE_F32))   // broken build (team only): the last team member computes no F32 node (job 227: integer outputs such as the router argsort ids are still computed, so the fault shows as wrong bytes, not an out-of-range expert id)
#endif
                if (srun_nf > 0) { ggml_cpu_try_fuse_ops(cgraph, node_n, &p1, cplan); } else { ggml_compute_forward(&p1, node); }
#ifdef GGML_OUTSIDE_TRACE
                ot_c1 = ggml_ot_now();
#endif
                }
                if (steam > 1 && !srun_last) { ggml_small_team_barrier(state->threadpool, steam); }
            }
            node_n += srun_nf;
            if (node_n + 1 >= srun_end && node_n + 1 < cgraph->n_nodes) {
                ggml_barrier(state->threadpool);   // the run's one barrier
            }
#ifdef GGML_OUTSIDE_TRACE
            {   // job 138h: compute is only the team's forward; the skip and the run's barrier are spin (ibar), not compute
                const uint64_t ot_s1 = ggml_ot_now();
                ot_rec_t * r = &ot_rec[ot_ith][ot_n0_run];
                r->pre = 0; r->wait = 0;
                r->comp = ot_c1 - ot_c0;
                r->ibar = (ot_s1 - ot_s0) - r->comp;
                r->t1 = ot_s0; r->t2 = ot_s1;
                ot_b_prev = ot_bar;
            }
#endif
            continue;
        }

        if (tail_runs && node_n >= tail_run_end) {
            tail_run_end = ggml_tail_run_end(cgraph, node_n, params.nth);
        }

#ifdef GGML_OUTSIDE_TRACE
        const uint64_t ot_a0 = ggml_ot_now();
        const int      ot_n0 = node_n;
#endif

        if (psched) {
            if (psched_slot >= st.n) {
                ggml_psched_plan(cgraph, cplan, node_n, psched_seq, &st);
                psched_slot = 0;
                if (state->ith == 0) {
                    if (node_n == 0) { ggml_psched_n_graph++; }
                    ggml_psched_stats(&st, psched_seq);
                    ggml_psched_dump(cgraph, &st, psched_seq);
                }
            }
            GGML_ASSERT(st.gnode[psched_slot] == node_n);
            if (sruns && node_n >= srun_end) {
                srun_end = ggml_small_run_end(cgraph, cplan, node_n, &srcfg);
                srun_start = node_n;
                if (srcfg.mode == 2 && state->ith == 0 && srun_end > node_n) {
                    atomic_fetch_add(&ggml_small_run_n_runs, 1);
                    for (int k = node_n; k < srun_end; k++) {
                        const struct ggml_tensor * c = cgraph->nodes[k];
                        if (!ggml_op_is_empty(c->op) && (c->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) { atomic_fetch_add(&ggml_small_run_n_nodes, 1); }
                    }
                }
            }
            if (sruns && node_n < srun_end) {
                const int srun_nf = srcfg.fused ? ggml_cpu_fuse_len(cgraph, cplan, node_n) : 0;
                GGML_ASSERT(st.fuse[psched_slot] == srun_nf);
#ifdef GGML_OUTSIDE_TRACE
                const uint64_t ot_s0 = ggml_ot_now();
                uint64_t ot_c0 = ot_s0, ot_c1 = ot_s0;   // job 138h: compute window (team threads only)
                const int ot_n0_run = node_n;
#endif
                const bool srun_last = node_n + srun_nf + 1 >= srun_end;
                if (state->ith < steam) {
                    if (node_n == srun_start) {
                        ggml_psched_wait(tp, psched_seq, params.nth);   // everything before the run, on every thread
                    }
                    struct ggml_compute_params p1 = params;
                    if (wslots > 1) {
                        p1.wslot = ggml_psched_wslot(node_n, wslots);
                        p1.wdata = (char *) cplan->work_data + (size_t) p1.wslot * wregion;
                        p1.wsize = wregion;
                    }
                    p1.ith = state->ith;
                    p1.nth = steam;
#ifdef GGML_SMALL_RUN_FAULT
                    if (!srun_last)   // deliberately broken build: the last item of every run is not computed
#endif
                    {
#ifdef GGML_OUTSIDE_TRACE
                    ot_c0 = ggml_ot_now();
#endif
#ifdef GGML_SMALL_RUN_TEAM_FAULT
                    if (!(steam > 1 && state->ith == steam - 1 && node->type == GGML_TYPE_F32))   // broken build (team only): the last team member computes no F32 node (job 227: integer outputs such as the router argsort ids are still computed, so the fault shows as wrong bytes, not an out-of-range expert id)
#endif
                    if (srun_nf > 0) { ggml_cpu_try_fuse_ops(cgraph, node_n, &p1, cplan); } else { ggml_compute_forward(&p1, node); }
#ifdef GGML_OUTSIDE_TRACE
                    ot_c1 = ggml_ot_now();
#endif
                    }
                    if (steam > 1 && !srun_last) { ggml_small_team_barrier(tp, steam); }
                }
                node_n += srun_nf;
                psched_seq++;
                psched_slot++;
                ggml_psched_publish(tp, state->ith, psched_seq);
                if (srun_last) {
                    ggml_psched_wait(tp, psched_seq, params.nth);   // the run's end, on every thread
                }
#ifdef GGML_OUTSIDE_TRACE
                {
                    // job 138h: compute is only the team's forward; the pre-run and end-of-run progress waits are spin (ibar)
                    const uint64_t ot_s1 = ggml_ot_now();
                    ot_rec_t * r = &ot_rec[ot_ith][ot_n0_run];
                    r->pre = 0; r->wait = 0;
                    r->comp = ot_c1 - ot_c0;
                    r->ibar = (ot_s1 - ot_s0) - r->comp;
                    r->t1 = ot_s0; r->t2 = ot_s1;
                    ot_b_prev = ot_bar;
                }
#endif
                continue;
            }
            if (ggml_cpu_barrier_tree() && params.nth > 1 && psched_seq > 0 && st.wait[psched_slot] == psched_seq) {
                // job 141: a full wait (everything before this slot, on every thread; every thread reaches
                // this line for every slot with the same st.wait) is a barrier: the tree instead of the
                // nth-line scan. Every thread has already published psched_seq, so a thread leaving it
                // knows each thread's progress is at least psched_seq, exactly what the scan checks.
                ggml_bar_tree(tp, state->ith, params.nth);
            } else {
                ggml_psched_wait(tp, st.wait[psched_slot], params.nth);
            }
        }

        if (wslots > 1) {
            params.wslot = ggml_psched_wslot(node_n, wslots);
            params.wdata = (char *) cplan->work_data + (size_t) params.wslot * wregion;
            params.wsize = wregion;
        }

#ifdef GGML_OUTSIDE_TRACE
        const uint64_t ot_a1 = ggml_ot_now();
        const uint64_t ot_b1 = ot_bar;
        ot_first_bar = 0;
#endif
        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int tail_node_n0 = node_n;
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }
#ifdef GGML_OUTSIDE_TRACE
        {
            const uint64_t ot_a2 = ggml_ot_now();
            ot_rec_t * r = &ot_rec[ot_ith][ot_n0];
            r->ibar = ot_bar - ot_b1;
            r->wait = (ot_a1 - ot_a0) + (ot_b1 - ot_b_prev);
            r->comp = (ot_a2 - ot_a1) - r->ibar;
            r->t1   = ot_a1;
            r->t2   = ot_a2;
            r->pre  = ot_first_bar ? ot_first_bar - ot_a1 : 0;   // compute before the op's first own barrier (a matmul's quantisation)
            ot_b_prev = ot_bar;
        }
#endif

        if (psched) {
            GGML_ASSERT(st.fuse[psched_slot] == n_fused);
            psched_seq++;
            psched_slot++;
            ggml_psched_publish(tp, state->ith, psched_seq);
            continue;
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes && !(n_fused == 0 && tail_node_n0 + 1 < tail_run_end)) {
            ggml_barrier(state->threadpool);
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

#ifdef GGML_OUTSIDE_TRACE
    if (ot_ith == 0) {
        ggml_ot_dump(cgraph, params.nth, ggml_ot_now());
    }
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        for (int i = 0; i < GGML_BAR_TREE_NODES; i++) { atomic_store_explicit(&threadpool->bar_tree_cnt[i].v, 0, memory_order_relaxed); }   // job 141
        atomic_store_explicit(&threadpool->bar_epoch, 0, memory_order_relaxed);
        threadpool->small_team_cnt   = 0;
        threadpool->small_team_gen   = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();
    ggml_cpu_extra_cache_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

#ifdef GGML_OUTSIDE_TRACE
    ot_g_begin = ggml_ot_now();
#endif
#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();
#ifdef GGML_OUTSIDE_TRACE
    ot_g_prev_end = ggml_ot_now();
    ot_g_seq++;
#endif

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((_Float16 *)&y[i], vy, vl);
    }
#endif
#if defined(__ARM_NEON) && !defined(__F16C__) && !defined(__riscv_zvfh)
    // job 145 (A): the scalar fallback below, eight values at a time. FCVTN rounds to nearest
    // even under the default FPCR exactly as the fallback's bit arithmetic does, for every
    // non-NaN input; the fallback writes sign | 0x7E00 for every NaN, so NaN lanes are blended
    // to that. Checked on all 2^32 inputs against the shipped (GCC-contracted) fallback:
    // a standalone exhaustive test. Default off: GGML_CPU_F16CVT_NEON=on.
    if (n >= 8 && ggml_cpu_f16cvt_neon()) {
        const uint32x4_t nan_lim = vdupq_n_u32(0xFF000000u);
        const uint16x8_t qnan    = vdupq_n_u16(0x7E00);
        const uint16x8_t sgn     = vdupq_n_u16(0x8000);
        for (; i + 7 < n; i += 8) {
            const float32x4_t a = vld1q_f32(x + i);
            const float32x4_t b = vld1q_f32(x + i + 4);
            const uint16x8_t  h = vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(a), b));
            const uint32x4_t wa = vreinterpretq_u32_f32(a);
            const uint32x4_t wb = vreinterpretq_u32_f32(b);
            const uint16x8_t isnan = vcombine_u16(vmovn_u32(vcgtq_u32(vshlq_n_u32(wa, 1), nan_lim)),
                                                  vmovn_u32(vcgtq_u32(vshlq_n_u32(wb, 1), nan_lim)));
            const uint16x8_t nanv = vorrq_u16(vandq_u16(vcombine_u16(vshrn_n_u32(wa, 16), vshrn_n_u32(wb, 16)), sgn), qnan);
            vst1q_u16((uint16_t *) (y + i), vbslq_u16(isnan, nanv, h));
        }
#ifdef GGML_BANK145_F16CVT_FAULT
        // deliberately broken build only: the first value of every converted row is off by one ulp
        y[0] ^= 1;
#endif
        if (ggml_cpu_j145_stats()) { atomic_fetch_add(&ggml_j145_n_cvt, 1); atomic_fetch_add(&ggml_j145_n_cvt_vals, i); }
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const _Float16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v_intrinsic)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v_intrinsic)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
            env = getenv("GGML_CPU_FUSE_ALIAS_STATS");
            if (env != NULL && atoi(env) == 1) { atexit(ggml_fuse_alias_stats_print); }
        }

        ggml_tail_init();

        ggml_j192_mm_init();   // job 194
        k197_init();           // job 197

        is_first_call = false;
    }

    ggml_critical_section_end();
}
