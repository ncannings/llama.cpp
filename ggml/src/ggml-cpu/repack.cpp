#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "moe-tail.h"
#include "mmid-gemm.h"
#include "bank-switches.h"

#include <cstdlib>
// Job 127 switch, read once per process: GGML_CPU_MM_CHUNK_COLS=<columns> (fork default 0, measured 16; 0 = the
// production nth x GGML_CPU_MM_CHUNKS chunking). See forward_mul_mat.
static int64_t ggml_mm_chunk_cols(void) {
    static const int64_t v = [] { const char * e = std::getenv("GGML_CPU_MM_CHUNK_COLS"); return e != NULL ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
#include <vector>
#include <algorithm>
#include "ggml-backend-impl.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "traits.h"

#include "arch-fallback.h"

#include <atomic>
#include <type_traits>
#include <cmath>
#include <cstring>
#include <cassert>
#include <cstdio>  // for GGML_ASSERT
#include <chrono>   // job 198
#include <type_traits>

#include "repack.h"
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
#define GGML_J127C 1
#include "q4k-pdtc.h"   // job 127 t8pdtc (copied from a standalone tested bench source), v2: group-aware
#endif
// Job 127 switch, read once per process: GGML_CPU_Q4K_GEMM=t8pdtc turns on the t8pdtc path for the
// Q4_K 8x8 GEMM at batched decode (32 to 128 rows, a multiple of 8); other values leave it off.
static bool ggml_q4k_pdtc(void) {
    static const bool on = [] { const char * e = std::getenv("GGML_CPU_Q4K_GEMM"); return e != NULL && strcmp(e, "t8pdtc") == 0; }();
    return on;
}
// v2 (group-aware): t8pdtc's state is keyed by tensor (the side table, by src0->data) and by the
// quantisation (the activation preparation, at a fixed place past the quantised rows in wdata), so a
// job 129 group member that did not quantise finds the right state. The shape rule is one function,
// used both where the preparation is written (every Q8_K interleave-8 quantisation, whichever member
// does it) and where it is read (the Q4_K chunk).
static inline bool j127c_shape_ok(int64_t ne10, int64_t ne11, int64_t ne12) {
    return ne12 == 1 && ne11 >= 32 && ne11 <= 128 && ne11 % 8 == 0 && ne10 % QK_K == 0;
}
#include "outside-switches.h"
#include "fork-switches.h"
#include "vec.h"

// Job 131f (frontier formats): FMT131 selects the new Arm i8mm kernels, read once per process.
//   FMT131 contains "mxd": MXFP4 MUL_MAT_ID sends every expert with 2 or more routed rows through
//                          the decode-once multi-row kernel (k131_mxd) instead of one GEMV per row;
//   FMT131 contains "q8t": the Q8_0 4x8 GEMM (MUL_MAT, groups of 4 rows) is k131_q8t.
// Both are bit-identical to the stock path they replace (see arch/arm/k131.h). Unset: the e2cd528
// code runs unchanged.
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
#define K131_ON 1
#include "arch/arm/k131.h"
// integration (comb4): the deliberately broken build for the byte test and the gate passes a fault to
// the three format-kernel call sites; undefined (every real build) it is 0, the value kern-fmt's gated
// source passes, so the preprocessed code is that source's
#if defined(GGML_FMT131_FAULT)
#define K131_FL (K131_F_NIB | K131_F_Q8W)
#else
#define K131_FL 0
#endif
#else
#define K131_ON 0
#endif
// FMT131 containing "trace" also counts the new kernels' calls and prints the totals at exit, so a
// gate can show the kernels ran (a switch that silently fell back would pass any identity check).
static std::atomic<long long> fmt131_n_mxd_items{0}, fmt131_n_mxd_rows{0}, fmt131_n_q8t{0};
static std::atomic<int> fmt131_trace{0};
static void fmt131_report(void) {
    fprintf(stderr, "FMT131 trace: mxd items %lld rows %lld; q8t calls %lld\n", fmt131_n_mxd_items.load(),
            fmt131_n_mxd_rows.load(), fmt131_n_q8t.load());
}
static int fmt131_flags(void) {
    static std::atomic<int> f{-1};
    int v = f.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("FMT131");
        v = (e && strstr(e, "mxd") ? 1 : 0) | (e && strstr(e, "q8t") ? 2 : 0);
        if (!K131_ON) v = 0;
        int expected = -1;
        if (f.compare_exchange_strong(expected, v) && e && strstr(e, "trace")) {
            fmt131_trace.store(1);
            atexit(fmt131_report);
        }
    }
    return v;
}
// rows per mxd work item (an expert with more rows is cut into near-equal groups of at most this)
static constexpr int64_t K131_MXG = 32;

// Job 198 (GGML_CPU_J198_STATS=1, default off): expert-reuse audit of the repacked MUL_MAT_ID, per op class
// (0: one-token decode, 1: marked speculative verify batch of 2 to 8 tokens, 2: anything else). Per op (thread 0):
// active experts, the histogram of routed rows per active expert (1..8, 9-32, 33+), the logical packed expert bytes
// (each active expert once) and the bytes a one-GEMV-per-row pass would stream (rows x expert bytes). Per worker
// (local, added once after the op): weight blocks decoded by the kernels that ran (mxd group, 4-row gemm group,
// one-row gemv; each call decodes ncols x blocks-per-row), so decoded minus unique blocks is the repeated
// expert/column processing; and the activation-panel prep time (k131_mx_panel, interleave_rows).
struct j198_class {
    std::atomic<long long> ops{0}, experts{0}, rows{0}, hist[10]{}, bytes_unique{0}, bytes_perrow{0}, blk_unique{0},
                           blk_decoded{0}, calls_mxd{0}, calls_gemm{0}, calls_gemv{0}, panel_ns{0};
};
static j198_class j198_stats[3];
static void j198_report(void) {
    static const char * name[3] = { "decode (1 token)", "verify (marked, 2-8 tokens)", "other" };
    static const char * hn[10] = { "1", "2", "3", "4", "5", "6", "7", "8", "9-32", "33+" };
    for (int c = 0; c < 3; ++c) {
        const j198_class & k = j198_stats[c];
        const long long n = k.ops.load(); if (n == 0) continue;
        fprintf(stderr, "job198 stats [%s]: MUL_MAT_ID ops %lld; active experts/op %.2f; routed rows/op %.2f\n", name[c], n,
                (double) k.experts.load() / n, (double) k.rows.load() / n);
        fprintf(stderr, "job198 stats [%s]: rows per active expert:", name[c]);
        for (int h = 0; h < 10; ++h) fprintf(stderr, " %s:%lld", hn[h], k.hist[h].load());
        fprintf(stderr, "\n");
        fprintf(stderr, "job198 stats [%s]: logical packed expert MB/op %.3f (each active expert once); one-GEMV-per-row MB/op %.3f (ratio %.3f)\n", name[c],
                k.bytes_unique.load() / 1e6 / n, k.bytes_perrow.load() / 1e6 / n, k.bytes_unique.load() ? (double) k.bytes_perrow.load() / k.bytes_unique.load() : 0.0);
        fprintf(stderr, "job198 stats [%s]: weight blocks decoded %lld, unique %lld, repeated %lld (decoded/unique %.3f); calls mxd %lld, gemm4 %lld, gemv %lld; activation-panel prep %.3f ms\n", name[c],
                k.blk_decoded.load(), k.blk_unique.load(), k.blk_decoded.load() - k.blk_unique.load(),
                k.blk_unique.load() ? (double) k.blk_decoded.load() / k.blk_unique.load() : 0.0,
                k.calls_mxd.load(), k.calls_gemm.load(), k.calls_gemv.load(), k.panel_ns.load() / 1e6);
    }
}
static bool j198_on(void) {
    static const bool on = [] { const char * e = getenv("GGML_CPU_J198_STATS"); const bool v = e && !strcmp(e, "1"); if (v) atexit(j198_report); return v; }();
    return on;
}
static inline long long j198_now_ns(void) { return (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Job 151 (GGML_CPU_MMID_WSTEAL=on, default off): the column-steal deal of the repacked MUL_MAT_ID gives each active
// expert column chunks in proportion to its routed rows and deals the heaviest expert first. Pure work assignment:
// same kernel, same inputs, same NB_COLS-rounded column ranges per output column. GGML_CPU_J151_STATS=1 prints
// engagement counters at exit.
static std::atomic<long long> j151_n_ops{0}, j151_n_skew{0}, j151_n_chunks{0};
static void j151_report(void) {
    fprintf(stderr, "job151 stats: weighted deals %lld (non-uniform %lld), chunks %lld\n", j151_n_ops.load(),
            j151_n_skew.load(), j151_n_chunks.load());
}
static int j151_flags(void) {   // bit 0: switch on; bit 1: stats on
    static std::atomic<int> f{-1};
    int v = f.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_MMID_WSTEAL");
        const char * st = getenv("GGML_CPU_J151_STATS");
        v = (e && strcmp(e, "on") == 0 ? 1 : 0) | (st && strcmp(st, "1") == 0 ? 2 : 0);
        int expected = -1;
        if (f.compare_exchange_strong(expected, v) && (v & 2)) {
            atexit(j151_report);
        }
    }
    return v;
}

// Job 131q: the Q5_K gemv-order 4-row expert kernel (arch/arm/k131q5.h). With
// GGML_CPU_MMID_GEMM=safe (the default) Q5_K experts at interleave 8 are batched through it, since
// it is bit-identical to ggml_gemv_q5_K_8x8_q8_K; GGML_CPU_Q5K_GEMVORDER=0 restores the previous
// safe behaviour (Q5_K experts on one GEMV per row) in the same binary.
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
#define K131Q5_ON 1
#include "arch/arm/k131q5.h"
#else
#define K131Q5_ON 0
#endif
// GGML_CPU_Q5K_GEMVORDER=trace also counts q5g calls and prints the total at exit, so a gate can
// show the kernel ran (an identity check passes just as well on a path that silently fell back).
static std::atomic<long long> q5k_n_calls{0};
static std::atomic<int> q5k_trace{0};
static void q5k_report(void) { fprintf(stderr, "Q5K trace: q5g calls %lld\n", q5k_n_calls.load()); }
static bool q5k_gemvorder_on(void) {
    static std::atomic<int> f{-1};
    int v = f.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_Q5K_GEMVORDER");
        v = K131Q5_ON && e && (strcmp(e, "1") == 0 || strcmp(e, "on") == 0 || strcmp(e, "trace") == 0);   // fork: off unless set
        int expected = -1;
        if (f.compare_exchange_strong(expected, v) && e && strcmp(e, "trace") == 0) { q5k_trace.store(1); atexit(q5k_report); }
    }
    return v != 0;
}

// optplat campaign 1 (branch dsv4-j227-optplat-c1, from optplat r3_combine_1): four paths of the repacked
// MUL_MAT_ID with q8_K activations, each switchable at run time so tier 1a comparisons need one binary.
// GGML_CPU_OPTPLAT_C1, read once per process:
//   "on"            all four paths;
//   unset, "off"    none: the code path without C1, and its per-thread scratch size;
//   a comma list    only the parts named:
//     group  expert-major work items: up to 32 of an expert's rows packed into contiguous 4-row panels and
//            run through one gemm call, so the expert's weights stream once for all of them;
//     pf     32 KiB L2 software prefetch of the weight stream ahead of every 8-column chunk of the gemm;
//     kq4    the rewritten Q4_K gemv-order kernel in place of ggml_gemm_q4_K_8x8_q8_K_gemvorder;
//     kq6    the Q6_K row-pair kernel for grouped Q6_K experts (only reached with group).
//   "trace" anywhere also counts grouped items and kq4 and kq6 calls and prints them at exit, so a gate can
//   show the paths ran (an identity check passes just as well on a path that silently fell back).
// -DGGML_OPTPLAT_C1=0 compiles all four out. Every combination writes the off state's bytes (tier 1a).
#ifndef GGML_OPTPLAT_C1
#define GGML_OPTPLAT_C1 1
#endif
enum { C1_GROUP = 1, C1_PF = 2, C1_KQ4 = 4, C1_KQ6 = 8, C1_ALL = 15 };
static std::atomic<long long> c1_n_items{0}, c1_n_kq4{0}, c1_n_kq6{0};
static std::atomic<int> c1_trace{0};
static void c1_report(void) {
    fprintf(stderr, "OPTPLAT_C1 trace: group items %lld; kq4 calls %lld; kq6 calls %lld\n", c1_n_items.load(),
            c1_n_kq4.load(), c1_n_kq6.load());
}
static int c1_flags(void) {
    static std::atomic<int> f{-1};
    int v = f.load(std::memory_order_relaxed);
    if (v < 0) {
        const char * e = getenv("GGML_CPU_OPTPLAT_C1");
        if (e == nullptr) {
            v = 0;   // fork: off when unset
        } else if (strcmp(e, "on") == 0) {
            v = C1_ALL;
        } else if (strcmp(e, "off") == 0 || strcmp(e, "0") == 0) {
            v = 0;
        } else {
            v = (strstr(e, "group") ? C1_GROUP : 0) | (strstr(e, "pf") ? C1_PF : 0) |
                (strstr(e, "kq4") ? C1_KQ4 : 0) | (strstr(e, "kq6") ? C1_KQ6 : 0);
            if (v == 0 && strstr(e, "off") == nullptr) {
                v = C1_ALL;   // "trace" or "on,trace": everything, counted
            }
        }
        if (!GGML_OPTPLAT_C1) v = 0;
        int expected = -1;
        if (f.compare_exchange_strong(expected, v) && e && strstr(e, "trace")) {
            c1_trace.store(1);
            atexit(c1_report);
        }
    }
    return v;
}

// GCC's per-function "no pre-RA scheduling"; clang has no optimize attribute (it would warn and ignore it)
#if defined(__GNUC__) && !defined(__clang__)
#define C1_NOSCHED __attribute__((optimize("no-schedule-insns")))
#else
#define C1_NOSCHED
#endif

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif

#define UNUSED GGML_UNUSED

static inline int nearest_int(float fval) {
    assert(fabsf(fval) <= 4194303.f);
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// Functions to create the interleaved data layout formats

// interleave 4 block_q4_0s in blocks of blck_size_interleave
// returns an interleaved block_q4_0x4
// in the interleaved block_q4_0x4, place deltas for 4 block_q4_0 blocks
// first, then interleave quants from 4 block_q4_0s in blocks of blck_size_interleave
//
// - in                  : an array of block_q4_0 pointers
// - blck_size_interleave : the block_q4_0 quants bytes are interleaved in blocks of
//                         blck_size_interleave bytes
// - xor_mask            : the mask to convert the nibbles in block_q4_0 quants bytes
//                         from bias offset form to pure sign form (this saves subtract
//                         operations durin unpacking)
//

extern "C" {

#if defined __riscv_zvfh
void ggml_quantize_mat_q8_0_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 1;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_K_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    const int blck_size_interleave = 1;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;
            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }
        for (int j = 0; j < QK_K * 4; j++) {
            int src_id = j % 4;
            int src_offset = j / 4;
            int index = ((j >> 6) << 2) + (j & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}
#endif

void ggml_quantize_mat_q8_0_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 4;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_0_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 8;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_K_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    // scalar
    const int blck_size_interleave = 4;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;

            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }

        // Quants values are interleaved in sequence of four bytes from corresponding super blocks
        // Bsums values are interleaved in sequence of four bsums from each super block taken for interleaving
        // i.e first four bsums from the first super block, followed by first four bsums from second super block and so on
        for (int j = 0; j < QK_K * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id     = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);
            int index = (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}

void ggml_quantize_mat_q8_K_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    // scalar
    const int blck_size_interleave = 8;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;

            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }

        // Quants values are interleaved in sequence of eight bytes from corresponding super blocks
        // Bsums values are interleaved in sequence of four bsums from each super block taken for interleaving
        // i.e first four bsums from the first super block, followed by first four bsums from second super block and so on
        for (int j = 0; j < QK_K * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id     = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);
            int index = (((j & 31) >> 3) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}

} // extern "C"

template <int64_t INTER_SIZE, ggml_type PARAM_TYPE>
void ggml_quantize_mat_t(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row);

template <> void ggml_quantize_mat_t<4, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x4(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<8, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x8(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<4, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x4(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<8, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x8(x, vy, n_per_row);
}

#if defined __riscv_zvfh
template <> void ggml_quantize_mat_t<1, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x1(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<1, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x1(x, vy, n_per_row);
}
#endif

template <int M, int N>
static void ggml_gemv_q6_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;
    const int     blocks_per_half   = 64 / blocklen;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q6_Kx8 * b_ptr = (const block_q6_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
        }

        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                const int base_l = (k / blocks_per_half) * 128 + (k % blocks_per_half) * blocklen;
                const int base_h = base_l + 64;

                const int scale_idx_l = base_l / 16;
                const int scale_idx_h = base_h / 16;

                const int qh_shift_l = ((base_l % 128) / 32) * 2;
                const int qh_shift_h = ((base_h % 128) / 32) * 2;

                const int qh_half_l = (base_l / 128) * 32;
                const int qh_half_h = (base_h / 128) * 32;

                for (int j = 0; j < ncols_interleaved; j++) {
                    const int8_t scale_l = b_ptr[l].scales[scale_idx_l * ncols_interleaved + j];
                    const int8_t scale_h = b_ptr[l].scales[scale_idx_h * ncols_interleaved + j];

                    int sumi_l = 0;
                    int sumi_h = 0;

                    for (int i = 0; i < blocklen; i++) {
                        const int ql_pos = k * ncols_interleaved * blocklen + j * blocklen + i;
                        const int l_4    = b_ptr[l].ql[ql_pos] & 0xF;
                        const int hi_4   = (b_ptr[l].ql[ql_pos] >> 4) & 0xF;

                        const int qh_idx_l    = qh_half_l + ((base_l + i) % 32);
                        const int qh_chunk_l  = qh_idx_l / blocklen;
                        const int qh_pos_l    = qh_idx_l % blocklen;
                        const int qh_offset_l = qh_chunk_l * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_l;
                        const int hi_2_l      = (b_ptr[l].qh[qh_offset_l] >> qh_shift_l) & 0x3;

                        const int qh_idx_h    = qh_half_h + ((base_h + i) % 32);
                        const int qh_chunk_h  = qh_idx_h / blocklen;
                        const int qh_pos_h    = qh_idx_h % blocklen;
                        const int qh_offset_h = qh_chunk_h * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_h;
                        const int hi_2_h      = (b_ptr[l].qh[qh_offset_h] >> qh_shift_h) & 0x3;

                        const int q_l = ((hi_2_l << 4) | l_4) - 32;
                        const int q_h = ((hi_2_h << 4) | hi_4) - 32;

                        const int8_t a_l = a_ptr[l].qs[base_l + i];
                        const int8_t a_h = a_ptr[l].qs[base_h + i];

                        sumi_l += q_l * a_l;
                        sumi_h += q_h * a_h;
                    }

                    sumf[j] +=
                        (sumi_l * scale_l + sumi_h * scale_h) * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

template <int M, int N>
static void ggml_gemm_q6_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;
    const int     blocks_per_half   = 64 / blocklen;
    const int     q8_half_stride    = 512;
    const int     q8_low_high_step  = 256;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);

    float sumf[4][8];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q6_Kx8 * b_ptr = (const block_q6_Kx8 *) vx + (x * nb);

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0f;
                }
            }

            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    const int base_l = (k / blocks_per_half) * 128 + (k % blocks_per_half) * blocklen;
                    const int base_h = base_l + 64;

                    const int scale_idx_l = base_l / 16;
                    const int scale_idx_h = base_h / 16;

                    const int qh_shift_l = ((base_l % 128) / 32) * 2;
                    const int qh_shift_h = ((base_h % 128) / 32) * 2;

                    const int qh_half_l = (base_l / 128) * 32;
                    const int qh_half_h = (base_h / 128) * 32;

                    const int q8_base = (k / blocks_per_half) * q8_half_stride + (k % blocks_per_half) * (blocklen * 4);

                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            const int8_t scale_l = b_ptr[l].scales[scale_idx_l * ncols_interleaved + j];
                            const int8_t scale_h = b_ptr[l].scales[scale_idx_h * ncols_interleaved + j];

                            int sumi_l = 0;
                            int sumi_h = 0;

                            for (int i = 0; i < blocklen; i++) {
                                const int ql_pos = k * ncols_interleaved * blocklen + j * blocklen + i;
                                const int l_4    = b_ptr[l].ql[ql_pos] & 0xF;
                                const int hi_4   = (b_ptr[l].ql[ql_pos] >> 4) & 0xF;

                                const int qh_idx_l   = qh_half_l + ((base_l + i) % 32);
                                const int qh_chunk_l = qh_idx_l / blocklen;
                                const int qh_pos_l   = qh_idx_l % blocklen;
                                const int qh_offset_l =
                                    qh_chunk_l * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_l;
                                const int hi_2_l = (b_ptr[l].qh[qh_offset_l] >> qh_shift_l) & 0x3;

                                const int qh_idx_h   = qh_half_h + ((base_h + i) % 32);
                                const int qh_chunk_h = qh_idx_h / blocklen;
                                const int qh_pos_h   = qh_idx_h % blocklen;
                                const int qh_offset_h =
                                    qh_chunk_h * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_h;
                                const int hi_2_h = (b_ptr[l].qh[qh_offset_h] >> qh_shift_h) & 0x3;

                                const int q_l = ((hi_2_l << 4) | l_4) - 32;
                                const int q_h = ((hi_2_h << 4) | hi_4) - 32;

                                const int8_t q8_l = a_ptr[l].qs[q8_base + m * blocklen + i];
                                const int8_t q8_h = a_ptr[l].qs[q8_base + m * blocklen + i + q8_low_high_step];

                                sumi_l += q_l * q8_l;
                                sumi_h += q_h * q8_h;
                            }

                            sumf[m][j] += (sumi_l * scale_l + sumi_h * scale_h) * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) *
                                          a_ptr[l].d[m];
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

template <int M, int N>
static void ggml_gemv_q5_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int         blocklen          = M;
    constexpr int         ncols_interleaved = N;
    const int             qk                = QK_K;
    const int             nb                = n / qk;
    static const uint32_t kmask1            = 0x3f3f3f3f;
    static const uint32_t kmask2            = 0x0f0f0f0f;
    static const uint32_t kmask3            = 0x03030303;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float    sumf[ncols_interleaved];
    float    sum_minf[ncols_interleaved];
    uint32_t utmp[32];
    int      sumi1;
    int      sumi2;
    int      sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q5_Kx8 * b_ptr = (const block_q5_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j]     = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * K_SCALE_SIZE, K_SCALE_SIZE);
                utmp[sb * 4 + 3]      = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1]      = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2]      = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                constexpr int scale_stride = 32;
                uint8_t *     scales_0     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride;
                uint8_t *     scales_1     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride + 16;

                const int qh_shift = (k / (32 / blocklen)) * 2;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi  = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int b_qs_offset = k * ncols_interleaved * blocklen + j * blocklen + i;

                        const int qh_idx      = (k * blocklen + i) % 32;
                        const int qh_chunk    = qh_idx / blocklen;
                        const int qh_pos      = qh_idx % blocklen;
                        const int b_qh_offset = qh_chunk * (blocklen * ncols_interleaved) + j * blocklen + qh_pos;

                        const uint8_t qh_val = b_ptr[l].qh[b_qh_offset];
                        const uint8_t h0     = (qh_val >> qh_shift) & 1;
                        const uint8_t h1     = (qh_val >> (qh_shift + 1)) & 1;

                        const int v0 = (int8_t) ((b_ptr[l].qs[b_qs_offset] & 0xF) | (h0 << 4));
                        const int v1 = (int8_t) ((b_ptr[l].qs[b_qs_offset] >> 4) | (h1 << 4));

                        const int q8_offset = (k / (32 / blocklen)) * 64 + (k % (32 / blocklen)) * blocklen + i;

                        sumi1 = (v0 * a_ptr[l].qs[q8_offset]);
                        sumi2 = (v1 * a_ptr[l].qs[q8_offset + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) *
                                   GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

template <int M, int N>
static void ggml_gemm_q5_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int         blocklen          = M;
    constexpr int         ncols_interleaved = N;
    const int             qk                = QK_K;
    const int             nb                = n / qk;
    static const uint32_t kmask1            = 0x3f3f3f3f;
    static const uint32_t kmask2            = 0x0f0f0f0f;
    static const uint32_t kmask3            = 0x03030303;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float    sumf[4][ncols_interleaved];
    float    sum_minf[4][ncols_interleaved];
    uint32_t utmp[32];
    int      sumi1;
    int      sumi2;
    int      sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q5_Kx8 * b_ptr = (const block_q5_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j]     = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * K_SCALE_SIZE, K_SCALE_SIZE);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1]      = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2]      = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    constexpr int scale_stride = 32;
                    uint8_t *     scales_0     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride;
                    uint8_t *     scales_1     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride + 16;

                    const int qh_shift = (k / (32 / blocklen)) * 2;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi  = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int b_qs_offset = k * ncols_interleaved * blocklen + j * blocklen + i;

                                const int qh_idx   = (k * blocklen + i) % 32;
                                const int qh_chunk = qh_idx / blocklen;
                                const int qh_pos   = qh_idx % blocklen;
                                const int b_qh_offset =
                                    qh_chunk * (blocklen * ncols_interleaved) + j * blocklen + qh_pos;

                                const uint8_t qh_val = b_ptr[l].qh[b_qh_offset];
                                const uint8_t h0     = (qh_val >> qh_shift) & 1;
                                const uint8_t h1     = (qh_val >> (qh_shift + 1)) & 1;

                                const int v0 = (int8_t) ((b_ptr[l].qs[b_qs_offset] & 0xF) | (h0 << 4));
                                const int v1 = (int8_t) ((b_ptr[l].qs[b_qs_offset] >> 4) | (h1 << 4));

                                const int q8_offset = (k / (32 / blocklen)) * 256 +
                                                      (k % (32 / blocklen)) * 4 * blocklen + m * blocklen + i;

                                sumi1 = (v0 * a_ptr[l].qs[q8_offset]);
                                sumi2 = (v1 * a_ptr[l].qs[q8_offset + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                    for (int m = 0; m < 4; m++) {
                        const int16_t * bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) *
                                              GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

// TQ2_0 decodes as d * (code - 1) with codes in {0,1,2}. The raw codes are dotted
// against q8 and the "-1" is folded into one bsums total per block, as in ggml_vec_dot_tq2_0_q8_K.
// Element e of a row lives in source byte (e / 128) * 32 + e % 32 at shift 2 * ((e % 128) / 32).
template <int M, int N>
static void ggml_gemv_tq2_0_NxM_q8_K_generic_impl(int                        n,
                                                  float * GGML_RESTRICT      s,
                                                  size_t                     bs,
                                                  const void * GGML_RESTRICT vx,
                                                  const void * GGML_RESTRICT vy,
                                                  int                        nr,
                                                  int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float   sumf[ncols_interleaved];
    int32_t sumi[ncols_interleaved];

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_tq2_0x8 * b_ptr = (const block_tq2_0x8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
        }
        for (int l = 0; l < nb; l++) {
            int32_t bsum = 0;
            for (int sb = 0; sb < QK_K / 16; sb++) {
                bsum += a_ptr[l].bsums[sb];
            }
            for (int j = 0; j < ncols_interleaved; j++) {
                sumi[j] = 0;
            }
            // chunk k holds source bytes k * blocklen .. + blocklen - 1 of every interleaved row
            for (int k = 0; k < (qk / 4) / blocklen; k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    for (int i = 0; i < blocklen; i++) {
                        const int     src_byte = k * blocklen + i;
                        const int     q8_base  = (src_byte / 32) * 128 + (src_byte % 32);
                        const uint8_t q        = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        for (int sh = 0; sh < 4; sh++) {
                            sumi[j] += ((q >> (2 * sh)) & 3) * a_ptr[l].qs[q8_base + sh * 32];
                        }
                    }
                }
            }
            for (int j = 0; j < ncols_interleaved; j++) {
                sumf[j] += (float) (sumi[j] - bsum) * (GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d);
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

// NROWS is the number of activation rows of the block_q8_Kx4 panel that are actually
// computed: 4 for the full gemm, 2 for the row-pair gemm2. The panel layout is the same in
// both cases, rows NROWS .. 3 are simply never read.
template <int M, int N, int NROWS = 4>
static void ggml_gemm_tq2_0_NxM_q8_K_generic_impl(int                        n,
                                                  float * GGML_RESTRICT      s,
                                                  size_t                     bs,
                                                  const void * GGML_RESTRICT vx,
                                                  const void * GGML_RESTRICT vy,
                                                  int                        nr,
                                                  int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;

    assert(n % qk == 0);
    assert(nr % NROWS == 0);
    assert(nc % ncols_interleaved == 0);

    float   sumf[NROWS][ncols_interleaved];
    int32_t sumi[NROWS][ncols_interleaved];
    int32_t bsum[NROWS];

    for (int y = 0; y < nr / NROWS; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_tq2_0x8 * b_ptr = (const block_tq2_0x8 *) vx + (x * nb);
            for (int m = 0; m < NROWS; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0f;
                }
            }
            for (int l = 0; l < nb; l++) {
                // block_q8_Kx4 stores the 16 bsums of row m in groups of four at (g / 4) * 16 + m * 4 + g % 4
                for (int m = 0; m < NROWS; m++) {
                    bsum[m] = 0;
                    for (int g = 0; g < QK_K / 16; g++) {
                        bsum[m] += a_ptr[l].bsums[(g / 4) * 16 + m * 4 + (g % 4)];
                    }
                    for (int j = 0; j < ncols_interleaved; j++) {
                        sumi[m][j] = 0;
                    }
                }
                for (int k = 0; k < (qk / 4) / blocklen; k++) {
                    for (int j = 0; j < ncols_interleaved; j++) {
                        for (int i = 0; i < blocklen; i++) {
                            const int     src_byte = k * blocklen + i;
                            const uint8_t q        = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                            for (int sh = 0; sh < 4; sh++) {
                                const int e = (src_byte / 32) * 128 + sh * 32 + (src_byte % 32);
                                // row m element e of block_q8_Kx4 sits at (e / blocklen) * 4 * blocklen + m * blocklen + e % blocklen
                                const int q8_offset = (e / blocklen) * 4 * blocklen + (e % blocklen);
                                const int w         = (q >> (2 * sh)) & 3;
                                for (int m = 0; m < NROWS; m++) {
                                    sumi[m][j] += w * a_ptr[l].qs[q8_offset + m * blocklen];
                                }
                            }
                        }
                    }
                }
                for (int m = 0; m < NROWS; m++) {
                    for (int j = 0; j < ncols_interleaved; j++) {
                        sumf[m][j] += (float) (sumi[m][j] - bsum[m]) * (GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m]);
                    }
                }
            }
            for (int m = 0; m < NROWS; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * NROWS + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

extern "C" {

void ggml_gemv_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 4;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    float sum_minf[8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2] = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                uint8_t * scales_0 = (uint8_t *) utmp + (k / 8) * 32;
                uint8_t * scales_1 = (uint8_t *) utmp + (k / 8) * 32 + 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[(k / 8) * 64 + (k % 8) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k / 8) * 64 + (k % 8) * blocklen + i + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    float sum_minf[8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2] = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                uint8_t *scales_0 = (uint8_t*) utmp + (k / 4) * 32;
                uint8_t *scales_1 = (uint8_t*) utmp + (k / 4) * 32 + 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 64 + (k % 4) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 64 + (k % 4) * blocklen + i + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t *mins = (uint8_t*) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[8];
    float sum_minf[8];
    int sumi1,sumi2,sumi3,sumi4;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *)vy;
    for(int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q2_Kx8 * b_ptr = (const block_q2_Kx8 *) vx + (x * nb);
        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (4 * blocklen)); k++) {
                const uint8_t *scales_0 = b_ptr[l].scales + (k / 4) * 64 ;
                const uint8_t *scales_1 = b_ptr[l].scales + (k / 4) * 64 + 16;
                const uint8_t *scales_2 = b_ptr[l].scales + (k / 4) * 64 + 32;
                const uint8_t *scales_3 = b_ptr[l].scales + (k / 4) * 64 + 48;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi3 = 0;
                    sumi4 = 0;
                    sumi = 0;
                    int offset = ((k / 2) % 2) + j * 2;
                    for (int i = 0; i < blocklen; ++i){
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 3);
                        const int v1 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 2 ) & 3);
                        const int v2 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4 ) & 3);
                        const int v3 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 6 ) & 3);
                        sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 32]);
                        sumi3 = (v2 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 64]);
                        sumi4 = (v3 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 96]);

                        sumi1 = sumi1 * (scales_0[offset] & 0xF);
                        sumi2 = sumi2 * (scales_1[offset] & 0xF);
                        sumi3 = sumi3 * (scales_2[offset] & 0xF);
                        sumi4 = sumi4 * (scales_3[offset] & 0xF);
                        sumi += sumi1 + sumi2 + sumi3 + sumi4;
                    }
                    sumf[j] += sumi * GGML_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for(int sb = 0; sb < 8; sb++) {
                const uint8_t *mins = b_ptr[l].scales + sb * 16;
                for(int j = 0; j < ncols_interleaved; j++){
                    sum_minf[j] += ((mins[j * 2] >> 4) * a_ptr[l].bsums[sb * 2] + (mins[(j * 2)+ 1] >> 4) * a_ptr[l].bsums[sb * 2 + 1]) * GGML_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q5_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q5_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}


void ggml_gemv_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q6_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q6_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_tq2_0_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_tq2_0_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_tq2_0_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_tq2_0_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx4 * b_ptr = (const block_iq4_nlx4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_mxfp4x4 * b_ptr = (const block_mxfp4x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q8_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q8_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

// Only enable these for RISC-V.
#if defined __riscv_zvfh
void ggml_gemv_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[16];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x16 * b_ptr = (const block_q4_0x16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;
    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);
    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);
    float sumf[16];
    float sum_minf[16];
    uint8_t scales[128];
    uint8_t mins[128];
    int sumi1;
    int sumi2;
    int sumi;
    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx16 * b_ptr = (const block_q4_Kx16 *) vx + (x * nb);
        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
            sum_minf[j] = 0.0f;
        }
        for (int l = 0; l < nb; l++) {
            for (int i = 0; i < 128; i++) {
                scales[i] = b_ptr[l].scales[i] & 0x0F;
                mins[i] = b_ptr[l].scales[i] >> 4;
            }
            for (int i = 0; i < 64; i++) {
                scales[i] |= (b_ptr[l].scales[128 + i] & 0x03) << 4;
                mins[i] |= (b_ptr[l].scales[128 + i] & 0x0C) << 2;
                scales[i + 64] |= (b_ptr[l].scales[128 + i] & 0x30);
                mins[i + 64] |= (b_ptr[l].scales[128 + i] & 0xC0) >> 2;
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t *min = &mins[sb * 16];
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += min[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb += 2) {
                uint8_t *scales_0 = &scales[sb * 16];
                uint8_t *scales_1 = &scales[(sb + 1) * 16];
                for (int i = 0; i < QK4_0; i++) {
                    for (int j = 0; j < ncols_interleaved; j++) {
                        sumi1 = 0;
                        sumi2 = 0;
                        sumi = 0;
                        const int v0 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[sb * 32 + i]);
                        sumi2 = (v1 * a_ptr[l].qs[sb * 32 + 32 + i]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                        sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                    }
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[16];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx16 * b_ptr = (const block_iq4_nlx16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen          = 1;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[16];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x16 * b_ptr = (const block_q8_0x16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    assert(n % QK_K == 0);
    assert(nr == 1);
    assert(nc % 16 == 0);

    UNUSED(bs);
    UNUSED(nr);

    const int nb = n / QK_K;
    const block_q2_Kx16 * x = (const block_q2_Kx16 *)vx;
    const block_q8_K    * y = (const block_q8_K *)vy;

    // Layout: Even-Low(0,2,4,6), Odd-Low(1,3,5,7), Even-High(8...), Odd-High(9...)
    const int sb_perm[16] = {
        0, 4, 1, 5, 2, 6, 3, 7,  // 0-7
        8, 12, 9, 13, 10, 14, 11, 15 // 8-15
    };

    for (int col_tile = 0; col_tile < nc; col_tile += 16) {
        const block_q2_Kx16 * x_ptr = x + (col_tile / 16) * nb;
        const block_q8_K    * y_ptr = y;

        float sumf[16] = {0};

        // Loop over K-blocks
        for (int k_block = 0; k_block < nb; ++k_block) {
            int32_t isum[16]  = {0};
            int32_t summs[16] = {0};

            const uint8_t * qs_rhs = x_ptr[k_block].qs;
            const uint8_t * sc_rhs = x_ptr[k_block].scales;
            const int8_t  * qs_lhs = y_ptr[k_block].qs;
            const int16_t * bs_lhs = y_ptr[k_block].bsums;

            // Iterate over sub-blocks 0..15
            for (int sb = 0; sb < 16; ++sb) {
                // Correction Term
                int16_t bsum = bs_lhs[sb];
                int scale_offset = sb_perm[sb] * 16;

                for (int col = 0; col < 16; ++col) {
                    uint8_t sc_val = sc_rhs[scale_offset + col];
                    summs[col] += bsum * (sc_val >> 4); // Min is high 4 bits
                }

                // Main Dot Product
                // Calculate base offsets for Q2 unpacking based on SB
                int byte_base;
                if (sb < 8) byte_base = (sb % 2 == 0) ? 0 : 16;
                else        byte_base = (sb % 2 == 0) ? 32 : 48;

                int shift = ((sb / 2) % 4) * 2;

                for (int col = 0; col < 16; ++col) {
                    uint8_t sc_val = sc_rhs[scale_offset + col];
                    int32_t d_sb = sc_val & 0xF; // Scale is low 4 bits

                    // Process 16 elements (l=0..15)
                    for (int l = 0; l < 16; ++l) {
                        // Q2: Interleaved by column. Byte `l` contains 4 k-values.
                        int qs_idx = (byte_base + l) * 16 + col;
                        uint8_t q2_val = (qs_rhs[qs_idx] >> shift) & 3;

                        // Q8: Linear access
                        int k = sb * 16 + l;
                        int8_t q8_val = qs_lhs[k];

                        isum[col] += q8_val * q2_val * d_sb;
                    }
                }
            }

            // Finalize K-Block
            for (int col = 0; col < 16; ++col) {
                float d_lhs = y_ptr[k_block].d;
                float d_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].d[col]);
                float dm_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].dmin[col]);

                float d_all = d_lhs * d_rhs;
                float d_min = d_lhs * dm_rhs;

                sumf[col] += (isum[col] * d_all) - (summs[col] * d_min);
            }
        }

        for (int col = 0; col < 16; ++col) {
            s[col_tile + col] = sumf[col];
        }
    }
}
#endif

void ggml_gemm_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    {
        float sumf[4][4];
        int sumi;

        for (int y = 0; y < nr / 4; y++) {
            const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
            for (int x = 0; x < nc / ncols_interleaved; x++) {
                const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
                }
                for (int l = 0; l < nb; l++) {
                    for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi = 0;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                    const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                    sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                            (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                                }
                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++)
                        s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][4];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                        (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 4;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    float sum_minf[4][8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    uint8_t * scales_0 = (uint8_t *) utmp + (k / 8) * 32;
                    uint8_t * scales_1 = (uint8_t *) utmp + (k / 8) * 32 + 16;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[(k / 8) * 256 + (k % 8) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k / 8) * 256 + (k % 8) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t * bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);

    float sumf[4][8];
    float sum_minf[4][8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    uint8_t *scales_0 = (uint8_t*) utmp + (k / 4) * 32;
                    uint8_t *scales_1 = (uint8_t*) utmp + (k / 4) * 32 + 16;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 256 + (k % 4) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 256 + (k % 4) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t *mins = (uint8_t*) utmp + 8 + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t *bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    float sum_minf[4][8];
    int sumi1, sumi2, sumi3, sumi4;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q2_Kx8 * b_ptr = (const block_q2_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (4 * blocklen)); k++) {

                    const uint8_t *scales_0 = b_ptr[l].scales + (k / 4) * 64 ;
                    const uint8_t *scales_1 = b_ptr[l].scales + (k / 4) * 64 + 16;
                    const uint8_t *scales_2 = b_ptr[l].scales + (k / 4) * 64 + 32;
                    const uint8_t *scales_3 = b_ptr[l].scales + (k / 4) * 64 + 48;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi3 = 0;
                            sumi4 = 0;
                            sumi = 0;
                            int offset = ((k / 2) % 2) + j * 2;
                            for (int i = 0; i < blocklen; ++i){
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 3);
                                const int v1 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 2 ) & 3);
                                const int v2 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4 ) & 3);
                                const int v3 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 6 ) & 3);
                                sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 512 + (k % 4) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi3 = (v2 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 256]);
                                sumi4 = (v3 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 384]);
                                sumi1 = sumi1 * (scales_0[offset] & 0xF);
                                sumi2 = sumi2 * (scales_1[offset] & 0xF);
                                sumi3 = sumi3 * (scales_2[offset] & 0xF);
                                sumi4 = sumi4 * (scales_3[offset] & 0xF);
                                sumi += sumi1 + sumi2 + sumi3 + sumi4;
                            }
                            sumf[m][j] += sumi * GGML_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for(int sb = 0; sb < 8; sb++) {
                    const uint8_t *mins = b_ptr[l].scales + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t *bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) *  6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            int mins_prod = ((mins[j * 2] >> 4) * bsums[0] + (mins[(j * 2)+ 1] >> 4) * bsums[1]);
                            sum_minf[m][j] += (mins_prod) * GGML_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q5_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q5_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q6_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
   ggml_gemm_q6_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_tq2_0_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_tq2_0_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_tq2_0_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_tq2_0_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm2_tq2_0_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    assert(nr == 2);
    ggml_gemm_tq2_0_NxM_q8_K_generic_impl<8, 8, 2>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    {
        float sumf[4][4];
        int sumi;

        for (int y = 0; y < nr / 4; y++) {
            const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
            for (int x = 0; x < nc / ncols_interleaved; x++) {
                const block_iq4_nlx4 * b_ptr = (const block_iq4_nlx4 *) vx + (x * nb);
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
                }
                for (int l = 0; l < nb; l++) {
                    for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi = 0;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                    const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                    sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                            (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                                }
                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++)
                        s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_mxfp4x4 * b_ptr = (const block_mxfp4x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q8_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}



void ggml_gemm_q8_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

// Only enable these for RISC-V.
#if defined __riscv_zvfh
void ggml_gemm_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][16];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x16 * b_ptr = (const block_q4_0x16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][16];
    float sum_minf[4][16];
    uint8_t scales[128];
    uint8_t mins[128];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx16 * b_ptr = (const block_q4_Kx16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int i = 0; i < 128; i++) {
                    scales[i] = b_ptr[l].scales[i] & 0x0F;
                    mins[i] = b_ptr[l].scales[i] >> 4;
                }
                for (int i = 0; i < 64; i++) {
                    scales[i] |= (b_ptr[l].scales[128 + i] & 0x03) << 4;
                    mins[i] |= (b_ptr[l].scales[128 + i] & 0x0C) << 2;
                    scales[i + 64] |= (b_ptr[l].scales[128 + i] & 0x30);
                    mins[i + 64] |= (b_ptr[l].scales[128 + i] & 0xC0) >> 2;
                }

                for (int sb = 0; sb < 8; sb++) {
                    uint8_t *min = &mins[sb * 16];
                    for(int m = 0; m < 4; m++) {
                        const int16_t bsums = a_ptr[l].bsums[sb * 8 + m] + a_ptr[l].bsums[sb * 8 + m + 4];
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += min[j] * bsums * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }

                for (int sb = 0; sb < 8; sb += 2) {
                    uint8_t *scales_0 = &scales[sb * 16];
                    uint8_t *scales_1 = &scales[(sb + 1) * 16];

                    for (int i = 0; i < QK4_0; i++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi1 = 0;
                                sumi2 = 0;
                                sumi = 0;

                                const int v0 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[sb * 4 * 32 + i * 4 + m]);
                                sumi2 = (v1 * a_ptr[l].qs[sb * 4 * 32 + 32 * 4 + i * 4 + m]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;

                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                            }
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][16];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_nlx16 * b_ptr = (const block_iq4_nlx16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + (qk / 2) * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen          = 1;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][16];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x16 * b_ptr = (const block_q8_0x16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}


void ggml_gemm_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 16 == 0);
    const int nb = n / QK_K;
    const block_q2_Kx16 * x = (const block_q2_Kx16 *)vx;
    const block_q8_Kx4  * y = (const block_q8_Kx4 *)vy;

    const int sb_perm[16] = {
        0, 4, 1, 5, 2, 6, 3, 7,
        8, 12, 9, 13, 10, 14, 11, 15
    };

    // Iterate Rows in tiles of 4
    for (int row_tile = 0; row_tile < nr; row_tile += 4) {
        // Iterate Columns in tiles of 16
        for (int col_tile = 0; col_tile < nc; col_tile += 16) {

            const block_q2_Kx16 * x_ptr = x + (col_tile / 16) * nb;
            const block_q8_Kx4  * y_ptr = y + (row_tile / 4) * nb;

            float sumf[4][16];
            memset(sumf, 0, sizeof(sumf));

            for (int k_block = 0; k_block < nb; ++k_block) {
                int32_t isum[4][16];
                int32_t summs[4][16];
                memset(isum, 0, sizeof(isum));
                memset(summs, 0, sizeof(summs));

                const uint8_t * qs_rhs = x_ptr[k_block].qs;
                const uint8_t * sc_rhs = x_ptr[k_block].scales;
                const int8_t  * qs_lhs = y_ptr[k_block].qs;
                const int16_t * bs_lhs = y_ptr[k_block].bsums;

                for (int sb = 0; sb < 16; ++sb) {
                    int scale_offset = sb_perm[sb] * 16;

                    int byte_base;
                    if (sb < 8) byte_base = (sb % 2 == 0) ? 0 : 16;
                    else        byte_base = (sb % 2 == 0) ? 32 : 48;
                    int shift = ((sb / 2) % 4) * 2;

                    for (int col = 0; col < 16; ++col) {
                        uint8_t sc_val = sc_rhs[scale_offset + col];
                        int32_t d_sb = sc_val & 0xF;
                        int32_t m_sb = sc_val >> 4;

                        // Correction Term
                        for (int r = 0; r < 4; ++r) {
                            int bsum_idx = (sb / 4) * 16 + r * 4 + (sb % 4);
                            summs[r][col] += bs_lhs[bsum_idx] * m_sb;
                        }

                        // Main Dot Product
                        for (int l = 0; l < 16; ++l) {
                            int qs_idx = (byte_base + l) * 16 + col;
                            uint8_t q2_val = (qs_rhs[qs_idx] >> shift) & 3;

                            // Calculate Q8 index for this specific k and row
                            int k = sb * 16 + l;
                            int q8_idx = (k / 4) * 16 + (k % 4);

                            for (int r = 0; r < 4; ++r) {
                                // Add r*4 to jump to the correct row within the 4x4 chunk
                                int8_t q8_val = qs_lhs[q8_idx + r * 4];
                                isum[r][col] += q8_val * q2_val * d_sb;
                            }
                        }
                    }
                }

                // Finalize K-Block
                for (int col = 0; col < 16; ++col) {
                    float d_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].d[col]);
                    float dm_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].dmin[col]);

                    for (int r = 0; r < 4; ++r) {
                        float d_lhs = y_ptr[k_block].d[r];
                        float d_all = d_lhs * d_rhs;
                        float d_min = d_lhs * dm_rhs;
                        sumf[r][col] += (isum[r][col] * d_all) - (summs[r][col] * d_min);
                    }
                }
            }

            for (int r = 0; r < 4; ++r) {
                for (int col = 0; col < 16; ++col) {
                    s[(row_tile + r) * bs + (col_tile + col)] = sumf[r][col];
                }
            }
        }
    }
}
#endif

} // extern "C"

static block_q8_0x4 make_block_q8_0x4(block_q8_0 * in, unsigned int blck_size_interleave) {
    block_q8_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK8_0 * 4 / blck_size_interleave;
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 4;
        int src_offset = (i / 4) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;
        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }
    return out;
}

static block_q4_0x4 make_block_q4_0x4(block_q4_0 * in, int blck_size_interleave) {
    block_q4_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 2 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        const uint64_t xor_mask = 0x8888888888888888ULL;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            uint64_t elems;
            // Using memcpy to avoid unaligned memory accesses
            memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
            elems ^= xor_mask;
            memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
        }
    } else if (blck_size_interleave == 4) {
        const uint32_t xor_mask = 0x88888888;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            uint32_t elems;
            memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint32_t));
            elems ^= xor_mask;
            memcpy(&out.qs[dst_offset], &elems, sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

// interleave 8 block_q4_0s in blocks of blck_size_interleave
// returns an interleaved block_q4_0x8
// in the interleaved block_q4_0x8, place deltas for 8 block_q4_0 blocks
// first, then interleave quants from 8 block_q4_0s in blocks of blck_size_interleave
static block_q4_0x8 make_block_q4_0x8(block_q4_0 * in, unsigned int blck_size_interleave) {
    block_q4_0x8 out;

    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 4 / blck_size_interleave;
    const uint64_t xor_mask = 0x8888888888888888ULL;

    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
        elems ^= xor_mask;
        memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
    }

    return out;
}

static block_q4_0x16 make_block_q4_0x16(block_q4_0 * in, unsigned int blck_size_interleave) {
    block_q4_0x16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        const uint8_t xor_mask = 0x88;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset] ^ xor_mask;
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static block_q4_Kx8 make_block_q4_Kx8(block_q4_K * in, unsigned int blck_size_interleave) {
    block_q4_Kx8 out;
    //Delta(scale) and dmin values of the eight Q4_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave Q4_K quants by taking 8 bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        // buffer large enough for the max interleave block size (8 bytes)
        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], blck_size_interleave);
        memcpy(&out.qs[dst_offset], &elems, blck_size_interleave);
    }

    // The below logic is designed so as to unpack and rearrange scales and mins values in Q4_K
    // Currently the Q4_K structure has 8 scales and 8 mins packed in 12 bytes ( 6 bits for each value)
    // The output Q4_Kx8 structure has 96 bytes
    // Every 12 byte is packed such that it contains scales and mins for corresponding sub blocks from Q4_K structure
    // For eg - First 12 bytes contains 8 scales and 8 mins - each of first sub block from different Q4_K structures
    uint8_t s[8], m[8];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }

        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);

    }

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i+8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i+8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);

    }

    return out;
}

static block_q4_Kx16 make_block_q4_Kx16(block_q4_K * in, unsigned int blck_size_interleave) {
    block_q4_Kx16 out;
    //Delta(scale) and dmin values of the 16 Q4_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 16; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }

        // RVV repacking.
        //
        // Extract sums and mins for all 8 sub-blocks for each block of Q4_K.
        uint8_t s[128], m[128];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 16; j++) {
                s[i * 16 + j] = in[j].scales[i] & 63;
                m[i * 16 + j] = in[j].scales[i + 4] & 63;
            }
        }
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 16; j++) {
                s[64 + i * 16 + j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i+8] & 15);
                m[64 + i * 16 + j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i+8] & 240) >> 4);
            }
        }

        for (int i = 0; i < 128; i++) {
            out.scales[i] = (s[i] & 15) | ((m[i] & 15) << 4);
        }
        for (int i = 0; i < 64; i++) {
            out.scales[128 + i] = ((s[i] & 48) >> 4) | ((m[i] & 48) >> 2) | (s[64 + i] & 48) | ((m[64 + i] & 48) << 2);
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static block_q2_Kx8 make_block_q2_Kx8(block_q2_K * in, unsigned int blck_size_interleave) {
    block_q2_Kx8 out;

    // Delta(scale) and dmin values of the eight Q2_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 2 / blck_size_interleave;

    // Interleave Q2_K quants by taking 8 bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
        memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
    }

    // The below logic is designed so as to unpack and rearrange scales and mins values in Q2_K
    // Currently the Q2_K structure has 16 scales and 16 mins packed in 16 bytes ( 4 bits for each value)
    // The output Q2_Kx8 structure has 128 bytes for storing scales and mins
    // Every 16 byte is packed such that it contains scales and mins for corresponding sub blocks from Q2_K structure
    // For eg - First 16 bytes contains 16 scales and 16 mins - each of first and second sub blocks from different Q2_K structures

    for (int i = 0; i < 128; i++) {
        // Index for selecting which q2k super block
        int src1 = (i % 16) / 2;
        // Index for selecting scale
        int src2 = ((i / 16) * 2) + (i % 2);

        out.scales[i] = in[src1].scales[src2];
    }
    return out;
}

static block_q5_Kx8 make_block_q5_Kx8(block_q5_K * in, unsigned int blck_size_interleave) {
    block_q5_Kx8 out;
    //Delta(scale) and dmin values of the eight Q5_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave Q5_K quants by taking blck_size_interleave bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }

    // Repeat for high bits with the same chunk size, since
    // the high bits are interleaved in Q5_K and the index is
    // qh_idx = (qs_idx % 32);
    // qh_val = qh[qh_idx] >> (qs_idx / 32);
    for (int i = 0; i < end / 4; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qh[dst_offset], &in[src_id].qh[src_offset], blck_size_interleave);
    }

    // The below logic is copied over from Q4_K
    // The point is to unpack all the scales and mins for each sub block every time we load 12 bytes.
    // Currently the Q5_K structure has 8 scales and 8 mins packed in 12 bytes ( 6 bits for each value)
    // The output Q5_Kx8 structure has 96 bytes
    // Every 12 byte is packed such that it contains scales and mins for corresponding sub blocks from Q5_K structure
    // For eg - First 12 bytes contains 8 scales and 8 mins - each of first sub block from different Q5_K structures
    uint8_t s[8], m[8];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }

        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i + 8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i + 8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    return out;
}

static block_q6_Kx8 make_block_q6_Kx8(block_q6_K * in, unsigned int blck_size_interleave) {
    block_q6_Kx8  out;
    constexpr int n_blocks = 8;  // Kx8
    for (int i = 0; i < n_blocks; i++) {
        out.d[i] = in[i].d;
    }

    const int end_ls = QK_K * 4 / blck_size_interleave;
    // Interleave Q6_K quants by taking blck_size_interleave bytes at a time
    for (int i = 0; i < end_ls; ++i) {
        int src_id     = i % n_blocks;
        int src_offset = (i / n_blocks) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elem_ls;
        memcpy(&elem_ls, &in[src_id].ql[src_offset], blck_size_interleave);
        memcpy(&out.ql[dst_offset], &elem_ls, blck_size_interleave);
    }

    // Interleave high bits using same chunk size as low bits
    const int end_hs = end_ls / 2;
    for (int i = 0; i < end_hs; ++i) {
        int src_id     = i % n_blocks;
        int src_offset = (i / n_blocks) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elem_hs;
        memcpy(&elem_hs, &in[src_id].qh[src_offset], blck_size_interleave);
        memcpy(&out.qh[dst_offset], &elem_hs, blck_size_interleave);
    }

    // The below logic is designed so as to unpack and rearrange scales in Q6_K
    // The output Q6_Kx8 structure interleaves the 8 bit scales in the same fashion as the quants
    // Q6_K structure has an 8-bit scale per 16 elements -> 16 scales
    // scales: [0 bl0 0 bl1 ... 0 bl7][1 bl0 ... 1 bl7] ... [15 bl0 ... 15 bl7]  (bl = block)
    constexpr int n_scales = QK_K / 16;

    for (int i = 0; i < n_blocks; i++) {
        for (int j = 0; j < n_scales; j++) {
            out.scales[j * n_blocks + i] = in[i].scales[j];
        }
    }

    return out;
}

static block_q2_Kx16 make_block_q2_Kx16(const block_q2_K * in, unsigned int blck_size_interleave) {
    block_q2_Kx16 out;
    constexpr int N_COLS = 16;

    // 1. Copy Super-Scales (d) and Super-Mins (dmin)
    for (int i = 0; i < N_COLS; i++) {
        out.d[i]    = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    // 2. Interleave Q2_K Data
    const int bytes_per_col = 64;
    const int total_bytes = N_COLS * bytes_per_col;
    const int end = total_bytes / blck_size_interleave;

    for (int i = 0; i < end; ++i) {
        int src_col_id = i % N_COLS;
        int src_offset = (i / N_COLS) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;
        memcpy(&out.qs[dst_offset], &in[src_col_id].qs[src_offset], blck_size_interleave);
    }

    // 3. Repack Scales into the Optimized "Sequential-Parallel" Layout
    int out_idx = 0;

    // Arrays define the sub-block order for each group
    const int even_low_sbs[]  = {0, 2, 4, 6};
    const int odd_low_sbs[]   = {1, 3, 5, 7};
    const int even_high_sbs[] = {8, 10, 12, 14};
    const int odd_high_sbs[]  = {9, 11, 13, 15};

    // Pack Group 1: Even-Low
    for (int sb : even_low_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 2: Odd-Low
    for (int sb : odd_low_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 3: Even-High
    for (int sb : even_high_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 4: Odd-High
    for (int sb : odd_high_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    return out;
}

static int repack_q4_0_to_q4_0_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q4_0x4 * dst = (block_q4_0x4 *)t->data;
    const block_q4_0 * src = (const block_q4_0 *)data;
    block_q4_0 dst_tmp[4];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_0x4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q4_K_to_q4_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    GGML_ASSERT(interleave_block == 8 || interleave_block == 4);
    constexpr int nrows_interleaved = 8;

    block_q4_Kx8 * dst = (block_q4_Kx8*)t->data;
    const block_q4_K * src = (const block_q4_K*) data;
    block_q4_K dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    block_q4_Kx8 * const dst0 = dst;
    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
#if defined(GGML_J127C)
    if (ggml_q4k_pdtc() && interleave_block == 8) {   // job 127: t8pdtc's side table, built once here
        const int64_t nblk = (int64_t) (dst - dst0);
        j127c_side * side = (j127c_side *) malloc((size_t) nblk * sizeof(j127c_side));
        if (side != NULL) {
            for (int64_t i = 0; i < nblk; i++) j127c_build_side(&dst0[i], &side[i]);
            j127c_register(dst0, (size_t) nblk * sizeof(block_q4_Kx8), side, nblocks);
        }
    }
#endif
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q4_K_to_q4_K_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    constexpr int nrows_interleaved = 16;

    block_q4_Kx16 * dst = (block_q4_Kx16*)t->data;
    const block_q4_K * src = (const block_q4_K*) data;
    block_q4_K dst_tmp[16];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_Kx16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q2_K_to_q2_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q2_K);
    GGML_ASSERT(interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q2_Kx8 * dst = (block_q2_Kx8*)t->data;
    const block_q2_K * src = (const block_q2_K*) data;
    block_q2_K dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q2_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q2_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q2_K_to_q2_K_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q2_K);
    constexpr int nrows_interleaved = 16;

    block_q2_Kx16 * dst = (block_q2_Kx16*)t->data;
    const block_q2_K * src = (const block_q2_K*) data;

    block_q2_K dst_tmp[nrows_interleaved];

    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q2_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            // This loop gathers 16 separate blocks (one from each column)
            // that correspond to the same K-dimension chunk.
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }

            *dst++ = make_block_q2_Kx16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q4_0_to_q4_0_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    constexpr int nrows_interleaved = 16;

    block_q4_0x16 * dst = (block_q4_0x16*)t->data;
    const block_q4_0 * src = (const block_q4_0*) data;
    block_q4_0 dst_tmp[16];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_0x16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_tq2_0x8 make_block_tq2_0x8(block_tq2_0 * in, unsigned int blck_size_interleave) {
    block_tq2_0x8 out;

    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK_K * 2 / blck_size_interleave;

    // Interleave the raw 2-bit code bytes blck_size_interleave at a time, round-robin over the 8 rows
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }

    return out;
}

static int repack_tq2_0_to_tq2_0_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_TQ2_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_tq2_0x8 * dst = (block_tq2_0x8 *) t->data;
    const block_tq2_0 * src = (const block_tq2_0 *) data;
    block_tq2_0 dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_tq2_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_tq2_0x8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q5_K_to_q5_K_8_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q5_K);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q5_Kx8 *     dst = (block_q5_Kx8 *) t->data;
    const block_q5_K * src = (const block_q5_K *) data;
    block_q5_K         dst_tmp[8];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q5_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q5_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static int repack_q6_K_to_q6_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q6_K);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q6_Kx8 * dst = (block_q6_Kx8 *)t->data;
    const block_q6_K * src = (const block_q6_K *) data;
    block_q6_K dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q6_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q6_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static int repack_q4_0_to_q4_0_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q4_0x8 * dst = (block_q4_0x8*)t->data;
    const block_q4_0 * src = (const block_q4_0*) data;
    block_q4_0 dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_0x8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q8_0_to_q8_0_4_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q8_0x4 *     dst = (block_q8_0x4 *) t->data;
    const block_q8_0 * src = (const block_q8_0 *) data;
    block_q8_0         dst_tmp[4];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK8_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q8_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q8_0x4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static block_q8_0x16 make_block_q8_0x16(block_q8_0 * in, unsigned int blck_size_interleave) {
    block_q8_0x16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK8_0 * 16 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id     = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;
            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_q8_0_to_q8_0_16_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0);
    constexpr int nrows_interleaved = 16;

    block_q8_0x16 *     dst = (block_q8_0x16 *) t->data;
    const block_q8_0 * src = (const block_q8_0 *) data;
    block_q8_0         dst_tmp[16];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK8_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q8_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q8_0x16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static block_iq4_nlx4 make_block_iq4_nlx4(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 2 / blck_size_interleave;

    // TODO: this branch seems wrong
    //if (blck_size_interleave == 8) {
    //    for (int i = 0; i < end; ++i) {
    //        int src_id = i % 4;
    //        int src_offset = (i / 4) * blck_size_interleave;
    //        int dst_offset = i * blck_size_interleave;

    //        // Using memcpy to avoid unaligned memory accesses
    //        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
    //    }
    //} else
    if (blck_size_interleave == 4) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 4);

    const block_iq4_nl   * src = (const block_iq4_nl   *)data;
          block_iq4_nlx4 * dst = (      block_iq4_nlx4 *)t->data;

    block_iq4_nl dst_tmp[4];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 4;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_iq4_nlx4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_iq4_nlx8 make_block_iq4_nlx8(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx8 out;

    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 4 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 8;
            int src_offset = (i / 8) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 8);

    const block_iq4_nl   * src = (const block_iq4_nl   *)data;
          block_iq4_nlx8 * dst = (      block_iq4_nlx8 *)t->data;

    block_iq4_nl dst_tmp[8];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 8;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_iq4_nlx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_iq4_nlx16 make_block_iq4_nlx16(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 1);

    const block_iq4_nl    * src = (const block_iq4_nl   *)data;
          block_iq4_nlx16 * dst = (      block_iq4_nlx16 *)t->data;

    block_iq4_nl dst_tmp[16];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 16;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_iq4_nlx16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_mxfp4x4 make_block_mxfp4x4(block_mxfp4 * in, unsigned int blck_size_interleave) {
    block_mxfp4x4 out;

    for (int i = 0; i < 4; i++) {
        out.e[i] = in[i].e;
    }

    const int end = QK_MXFP4 * 2 / blck_size_interleave;

    if (blck_size_interleave == 4) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_mxfp4_to_mxfp4_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_MXFP4);
    GGML_ASSERT(interleave_block == 4);

    const block_mxfp4   * src = (const block_mxfp4   *)data;
          block_mxfp4x4 * dst = (      block_mxfp4x4 *)t->data;

    block_mxfp4 dst_tmp[4];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 4;
    int nblocks = t->ne[0] / QK_MXFP4;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_mxfp4));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_mxfp4x4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_mxfp4x8 make_block_mxfp4x8(block_mxfp4 * in, unsigned int blck_size_interleave) {
    block_mxfp4x8 out;

    for (int i = 0; i < 8; i++) {
        out.e[i] = in[i].e;
    }

    const int end = QK_MXFP4 * 4 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 8;
            int src_offset = (i / 8) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_mxfp4_to_mxfp4_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_MXFP4);
    GGML_ASSERT(interleave_block == 8);

    const block_mxfp4   * src = (const block_mxfp4   *)data;
          block_mxfp4x8 * dst = (      block_mxfp4x8 *)t->data;

    block_mxfp4 dst_tmp[8];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 8;
    int nblocks = t->ne[0] / QK_MXFP4;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_mxfp4));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_mxfp4x8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

namespace ggml::cpu::repack {
// repack
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS>
int repack(struct ggml_tensor *, const void *, size_t);

// TODO: generalise.
template <> int repack<block_q4_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q4_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_4_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_0, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q2_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q2_K_to_q2_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q5_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q5_K_to_q5_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q5_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q5_K_to_q5_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q6_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q6_K_to_q6_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q6_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q6_K_to_q6_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_tq2_0, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_tq2_0_to_tq2_0_8_bl(t, 4, data, data_size);
}

template <> int repack<block_tq2_0, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_tq2_0_to_tq2_0_8_bl(t, 8, data, data_size);
}

template <> int repack<block_iq4_nl, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_4_bl(t, 4, data, data_size);
}

// TODO: needs to be revisited
//template <> int repack<block_iq4_nl, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
//    return repack_iq4_nl_to_iq4_nl_4_bl(t, 8, data, data_size);
//}

template <> int repack<block_iq4_nl, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_8_bl(t, 8, data, data_size);
}

template <> int repack<block_mxfp4, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_mxfp4_to_mxfp4_4_bl(t, 4, data, data_size);
}

template <> int repack<block_mxfp4, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_mxfp4_to_mxfp4_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q8_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q8_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_4_bl(t, 8, data, data_size);
}

#if defined __riscv_zvfh
template <> int repack<block_q4_0, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q4_K, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_16_bl(t, 1, data, data_size);
}

template <> int repack<block_iq4_nl, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q8_0, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q2_K, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q2_K_to_q2_K_16_bl(t, 1, data, data_size);
}
#endif

// gemv
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
void gemv(int, float *, size_t, const void *, const void *, int, int);

template <> void gemv<block_q4_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <>
void gemv<block_q2_K, 8, 8, GGML_TYPE_Q8_K>(int          n,
                                            float *      s,
                                            size_t       bs,
                                            const void * vx,
                                            const void * vy,
                                            int          nr,
                                            int          nc) {
    ggml_gemv_q2_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q5_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q5_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q5_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q5_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q6_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q6_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q6_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q6_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_tq2_0, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_tq2_0_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_tq2_0, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_tq2_0_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_mxfp4, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_mxfp4_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_mxfp4, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_mxfp4_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q8_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q8_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined __riscv_zvfh
template <> void gemv<block_q4_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q8_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q2_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q2_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}
#endif

// gemm
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
void gemm(int, float *, size_t, const void *, const void *, int, int);

template <> void gemm<block_q4_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <>
void gemm<block_q4_0, 8, 8, GGML_TYPE_Q8_0>(int          n,
                                            float *      s,
                                            size_t       bs,
                                            const void * vx,
                                            const void * vy,
                                            int          nr,
                                            int          nc) {
    ggml_gemm_q4_0_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q5_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q5_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q5_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q5_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q6_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q6_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q6_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q6_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_tq2_0, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_tq2_0_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_tq2_0, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_tq2_0_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_mxfp4, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_mxfp4_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_mxfp4, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_mxfp4_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q8_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
#if K131_ON
    if (fmt131_flags() & 2) {
        k131_q8t(n, s, bs, vx, vy, nr, nc, K131_FL);
        if (fmt131_trace.load(std::memory_order_relaxed)) fmt131_n_q8t.fetch_add(1, std::memory_order_relaxed);
        return;
    }
#endif
    ggml_gemm_q8_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined __riscv_zvfh
template <> void gemm<block_q4_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q8_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}
#endif

// gemm2: a GEMM over exactly two activation rows. The i8mm kernel's natural activation
// granularity is a row pair (one vmmlaq_s32 consumes 2 rows x 8 columns), so a pair of rows
// can be served by one pass over the weights instead of two gemv passes. Only the TQ2_0 8x8
// i8mm kernel has one.
//
// NOT DISPATCHED. forward_mul_mat_id below pads a remainder of 2 or 3 rows to a full group
// and sends it through the 4-row gemm instead. Measured on the ten big cores, dispatching
// short groups to gemm2 was flat against sending them to gemv (140/281/360/420/489/556 t/s
// at npl 1/4/8/16/32/64 against 142/282/360/408/484/575), which is inside the run to run
// spread: gemm's per-row advantage comes from amortising one weight load over four
// activation rows, and amortising over two recovers too little of it to show. The kernel and
// its bit-exact record are kept on branch moe-gemm-v3 and stay compiled here so the
// comparison can be re-run, but nothing calls them.
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
constexpr bool has_gemm2 = false;

template <> constexpr bool has_gemm2<block_tq2_0, 8, 8, GGML_TYPE_Q8_K> = true;

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
void gemm2(int, float *, size_t, const void *, const void *, int, int);

template <> void gemm2<block_tq2_0, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm2_tq2_0_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

// optplat campaign 1 (kq4): the Q4_K gemv-order gemm with fewer instructions per SMMLA. Every output
// lane sees exactly the float sequence of ggml_gemm_q4_K_8x8_q8_K_gemvorder (and so of the gemv): per
// superblock, per 64-sub-block sb, per nibble plane, one vfmaq_f32 of the same scale (q4 d * q8 d, the
// same product) and the same int32 (SMMLA sum times the 6-bit scale, exact), then vmlsq_f32 of the mins
// after the eight folds. What changed is only integer and register work: the scale vectors come from a
// vector widen and a zip instead of scalar byte loads and dups; the float scales are built directly in
// the SMMLA tile layout; the mins (exact integer sums, so any order) are taken in one pass at the end of
// the superblock with vmlal_laneq; and the accumulators stay in registers. Ablation: GGML_CPU_OPTPLAT_C1
// without kq4 routes gemm_mmid back to ggml_gemm_q4_K_8x8_q8_K_gemvorder.
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8) && GGML_OPTPLAT_C1
#define KQ4_ON 1
static inline void kq4_dec_scales(const uint8_t * p, int32x4_t & slo, int32x4_t & shi) {
    uint32_t sm[3];
    memcpy(sm, p, 12);
    const uint32_t a = sm[0] & 0x3f3f3f3fu;
    const uint32_t b = (sm[2] & 0x0f0f0f0fu) | (((sm[0] >> 6) & 0x03030303u) << 4);
    const uint16x8_t h = vmovl_u8(vcreate_u8((uint64_t) a | ((uint64_t) b << 32)));
    slo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h)));
    shi = vreinterpretq_s32_u32(vmovl_high_u16(h));
}
static inline int16x8_t kq4_dec_mins(const uint8_t * p) {
    uint32_t sm[3];
    memcpy(sm, p, 12);
    const uint32_t a = sm[1] & 0x3f3f3f3fu;
    const uint32_t b = ((sm[2] >> 4) & 0x0f0f0f0fu) | (((sm[1] >> 6) & 0x03030303u) << 4);
    return vreinterpretq_s16_u16(vmovl_u8(vcreate_u8((uint64_t) a | ((uint64_t) b << 32))));
}

// one nibble plane of one sb: four column pairs, eight SMMLA each, folded into acc
template <int PLANE>
static inline __attribute__((always_inline)) void kq4_plane(const uint8_t * GGML_RESTRICT q4b, const int8_t * GGML_RESTRICT q8b,
                                                            int32x4_t slo, int32x4_t shi,
                                                            const float32x4_t * sc, float32x4_t * acc) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    int8x16_t q8v[2][4];
    for (int t = 0; t < 4; t++) {
        q8v[0][t] = vld1q_s8(q8b + (4 * PLANE + t) * 32);
        q8v[1][t] = vld1q_s8(q8b + (4 * PLANE + t) * 32 + 16);
    }
    for (int cp = 0; cp < 4; cp++) {
        int32x4_t a01 = vdupq_n_s32(0);
        int32x4_t a23 = vdupq_n_s32(0);
        for (int t = 0; t < 4; t++) {
            const uint8x16_t w = vld1q_u8(q4b + 16 * cp + 64 * t);
            const int8x16_t  q = PLANE == 0 ? vreinterpretq_s8_u8(vandq_u8(w, m4b))
                                            : vreinterpretq_s8_u8(vshrq_n_u8(w, 4));
            a01 = vmmlaq_s32(a01, q, q8v[0][t]);
            a23 = vmmlaq_s32(a23, q, q8v[1][t]);
        }
        const int32x4_t s4  = cp < 2 ? slo : shi;
        const int32x4_t blk = (cp & 1) ? vzip2q_s32(s4, s4) : vzip1q_s32(s4, s4);
        acc[cp]     = vfmaq_f32(acc[cp],     sc[cp],     vcvtq_f32_s32(vmulq_s32(a01, blk)));
        acc[cp + 4] = vfmaq_f32(acc[cp + 4], sc[cp + 4], vcvtq_f32_s32(vmulq_s32(a23, blk)));
    }
}

C1_NOSCHED static void kq4_gemm_q4_K_gemvorder(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
                                    const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_K;
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * GGML_RESTRICT q8_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / 8; x++) {
            const block_q4_Kx8 * GGML_RESTRICT q4_ptr = (const block_q4_Kx8 *) vx + (x * nb);
            float32x4_t acc[8];
            for (int i = 0; i < 8; i++) {
                acc[i] = vdupq_n_f32(0);
            }
            for (int b = 0; b < nb; b++) {
                // tile layout: acc[cp] is rows 0,1 x columns 2cp, 2cp+1 as [c0r0, c0r1, c1r0, c1r1];
                // acc[cp + 4] the same for rows 2,3. Scale lane = q4 d[col] * q8 d[row], as the gemv.
                const float32x4_t q8d  = vld1q_f32(q8_ptr[b].d);
                const float32x4_t r01  = vcombine_f32(vget_low_f32(q8d), vget_low_f32(q8d));
                const float32x4_t r23  = vcombine_f32(vget_high_f32(q8d), vget_high_f32(q8d));
                float32x4_t sc[8];
                {
                    const float32x4_t dlo = vcvt_f32_f16(vld1_f16((const __fp16 *) (q4_ptr[b].d + 0)));
                    const float32x4_t dhi = vcvt_f32_f16(vld1_f16((const __fp16 *) (q4_ptr[b].d + 4)));
                    const float32x4_t c[4] = { vzip1q_f32(dlo, dlo), vzip2q_f32(dlo, dlo),
                                               vzip1q_f32(dhi, dhi), vzip2q_f32(dhi, dhi) };
                    for (int cp = 0; cp < 4; cp++) {
                        sc[cp]     = vmulq_f32(c[cp], r01);
                        sc[cp + 4] = vmulq_f32(c[cp], r23);
                    }
                }
                const uint8_t * scales = q4_ptr[b].scales;
                const uint8_t * q4b    = q4_ptr[b].qs;
                const int8_t *  q8b    = q8_ptr[b].qs;
                for (int sb = 0; sb < QK_K / 64; sb++) {
                    int32x4_t slo0, shi0, slo1, shi1;
                    kq4_dec_scales(scales + sb * 24 + 0,  slo0, shi0);
                    kq4_dec_scales(scales + sb * 24 + 12, slo1, shi1);
                    kq4_plane<0>(q4b + sb * QK_K, q8b + sb * 256, slo0, shi0, sc, acc);
                    kq4_plane<1>(q4b + sb * QK_K, q8b + sb * 256, slo1, shi1, sc, acc);
                }
                // mins: bias_row[2r + h] = sum over sb of row r's bsums pair times the mins of columns 4h..4h+3
                int32x4_t bias[8];
                for (int i = 0; i < 8; i++) {
                    bias[i] = vdupq_n_s32(0);
                }
                for (int sb = 0; sb < QK_K / 64; sb++) {
                    const int16x8_t bsv = vpaddq_s16(vld1q_s16(q8_ptr[b].bsums + 16 * sb),
                                                     vld1q_s16(q8_ptr[b].bsums + 16 * sb + 8));
                    const int16x8_t m0 = kq4_dec_mins(scales + sb * 24 + 0);
                    const int16x8_t m1 = kq4_dec_mins(scales + sb * 24 + 12);
#define KQ4_MR(r)                                                                         \
                    bias[2 * r]     = vmlal_laneq_s16(bias[2 * r], vget_low_s16(m0), bsv, 2 * r);     \
                    bias[2 * r]     = vmlal_laneq_s16(bias[2 * r], vget_low_s16(m1), bsv, 2 * r + 1); \
                    bias[2 * r + 1] = vmlal_high_laneq_s16(bias[2 * r + 1], m0, bsv, 2 * r);         \
                    bias[2 * r + 1] = vmlal_high_laneq_s16(bias[2 * r + 1], m1, bsv, 2 * r + 1);
                    KQ4_MR(0) KQ4_MR(1) KQ4_MR(2) KQ4_MR(3)
#undef KQ4_MR
                }
                const float32x4_t mlo = vcvt_f32_f16(vld1_f16((const __fp16 *) (q4_ptr[b].dmin + 0)));
                const float32x4_t mhi = vcvt_f32_f16(vld1_f16((const __fp16 *) (q4_ptr[b].dmin + 4)));
                const float32x4_t c[4] = { vzip1q_f32(mlo, mlo), vzip2q_f32(mlo, mlo),
                                           vzip1q_f32(mhi, mhi), vzip2q_f32(mhi, mhi) };
                // bias rows (r, h) -> tile: bias[2r + h] is row r, columns 4h..4h+3
                for (int rp = 0; rp < 2; rp++) {
                    const float32x4_t rr = rp == 0 ? r01 : r23;
                    for (int h = 0; h < 2; h++) {
                        const int32x4_t ra = bias[4 * rp + h];       // row 2rp
                        const int32x4_t rb = bias[4 * rp + 2 + h];   // row 2rp + 1
                        const int32x4_t t0 = vzip1q_s32(ra, rb);     // columns 4h, 4h + 1
                        const int32x4_t t1 = vzip2q_s32(ra, rb);     // columns 4h + 2, 4h + 3
                        const int i0 = 4 * rp + 2 * h;
                        acc[i0]     = vmlsq_f32(acc[i0],     vcvtq_f32_s32(t0), vmulq_f32(c[2 * h],     rr));
                        acc[i0 + 1] = vmlsq_f32(acc[i0 + 1], vcvtq_f32_s32(t1), vmulq_f32(c[2 * h + 1], rr));
                    }
                }
            }
            // tile -> rows: row 2rp + k, columns 4h..4h+3 from acc[4rp + 2h], acc[4rp + 2h + 1]
            for (int rp = 0; rp < 2; rp++) {
                for (int h = 0; h < 2; h++) {
                    const float32x4x2_t u = vuzpq_f32(acc[4 * rp + 2 * h], acc[4 * rp + 2 * h + 1]);
                    vst1q_f32(s + (size_t) (y * 4 + 2 * rp + 0) * bs + x * 8 + 4 * h, u.val[0]);
                    vst1q_f32(s + (size_t) (y * 4 + 2 * rp + 1) * bs + x * 8 + 4 * h, u.val[1]);
                }
            }
        }
    }
}
#else
#define KQ4_ON 0
#endif

// optplat campaign 1 r2 (kq6): Q6_K x q8_K i8mm gemm for the MUL_MAT_ID expert path, row-pair granular.
// Hypothesis: the r8 kernel is bound by instruction issue (weight unpack about 4.5 ops per weight vector,
// per-panel scale vector rebuilds, spills), and a remainder of 1 to 3 rows costs a full 4-row panel. This
// kernel unpacks each weight vector in about 2.75 ops (the -32 offset folded into one XOR of qh per four
// vectors, low-nibble vectors built at 4x scale so no mask or subtract is needed), builds the per-column
// scale vectors once per superblock in a small table, and runs up to 4 row pairs (8 rows) per unpack, so
// a remainder costs only the row pairs it occupies. Integer sums are exact (the 4x scale is undone by an
// exact shift; worst case |acc| < 2^30), and the float fold per output is the r8 one: fmul of the f16
// column scale by the row's q8 d, fmul of the converted superblock sum by that, fadd onto the running sum
// from 0, superblock by superblock. So every output byte equals the r8, 4-row and gemv kernels'.
// Ablation: GGML_CPU_OPTPLAT_C1 without kq6 routes gemm_mmid_multi back to the r8 kernel on 4-row panels.
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8) && GGML_OPTPLAT_C1
#define KQ6_ON 1
#ifndef KQ6_MAXRP
#define KQ6_MAXRP 4   // row pairs per pass over the weights
#endif
#ifndef KQ6_NOSCHED
#define KQ6_NOSCHED 0
#endif
template <int RP>
#if KQ6_NOSCHED
C1_NOSCHED
#endif
__attribute__((noinline)) static void kq6_rows(int nb, float * GGML_RESTRICT s, size_t bs, const block_q6_Kx8 * GGML_RESTRICT vx,
                     const block_q8_Kx4 * GGML_RESTRICT vy, int g0, int nc) {
    const uint8x16_t xaa = vdupq_n_u8(0xAA);
    for (int x = 0; x < nc / 8; x++) {
        const block_q6_Kx8 * GGML_RESTRICT q6 = vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            // per superblock: the int32 scale vector {s[2cp], s[2cp], s[2cp+1], s[2cp+1]} of every sub-block
            // index and column pair; the h-vector (index & 4) ones at 4x, so both halves sum at 4x like the 4x low-nibble vectors
            alignas(16) int32_t sct[16][4][4];
            for (int idx = 0; idx < 16; idx++) {
                const int16x8_t s16 = vmovl_s8(vld1_s8(q6[b].scales + idx * 8));
                const int16x8_t z0 = vzip1q_s16(s16, s16), z1 = vzip2q_s16(s16, s16);
                if (!(idx & 4)) {
                    vst1q_s32(sct[idx][0], vshll_n_s16(vget_low_s16(z0), 0));
                    vst1q_s32(sct[idx][1], vshll_high_n_s16(z0, 0));
                    vst1q_s32(sct[idx][2], vshll_n_s16(vget_low_s16(z1), 0));
                    vst1q_s32(sct[idx][3], vshll_high_n_s16(z1, 0));
                } else {
                    vst1q_s32(sct[idx][0], vshll_n_s16(vget_low_s16(z0), 2));
                    vst1q_s32(sct[idx][1], vshll_high_n_s16(z0, 2));
                    vst1q_s32(sct[idx][2], vshll_n_s16(vget_low_s16(z1), 2));
                    vst1q_s32(sct[idx][3], vshll_high_n_s16(z1, 2));
                }
            }
            const int8_t * qp[RP];
            for (int r = 0; r < RP; r++) {
                const int g = g0 + r;
                qp[r] = vy[(size_t) (g >> 1) * nb + b].qs + 16 * (g & 1);
            }
            int32x4_t acc[RP][4];
            for (int r = 0; r < RP; r++) for (int cp = 0; cp < 4; cp++) acc[r][cp] = vdupq_n_s32(0);
            for (int half = 0; half < 2; half++) {
                const uint8_t * qlb = q6[b].ql + half * 512;
                const uint8_t * qhb = q6[b].qh + half * 256;
                for (int sbp = 0; sbp < 2; sbp++) {
                    for (int cp = 0; cp < 4; cp++) {
                        const uint8x16_t h0 = veorq_u8(vld1q_u8(qhb + sbp * 128 + 16 * cp), xaa);
                        const uint8x16_t h1 = veorq_u8(vld1q_u8(qhb + sbp * 128 + 64 + 16 * cp), xaa);
                        for (int hi = 0; hi < 2; hi++) {   // sub-block sb = sbp + 2*hi
                            const int sb = sbp + 2 * hi;
                            const uint8x16_t l0 = vld1q_u8(qlb + sb * 128 + 16 * cp);
                            const uint8x16_t l1 = vld1q_u8(qlb + sb * 128 + 64 + 16 * cp);
                            const uint8x16_t f0 = hi ? vshrq_n_u8(h0, 2) : h0, f1 = hi ? vshrq_n_u8(h1, 2) : h1;
                            const uint8x16_t d0 = hi ? h0 : vshlq_n_u8(h0, 2), d1 = hi ? h1 : vshlq_n_u8(h1, 2);
                            // 4 * (q - 32): low nibble in bits 2..5, the 2-bit field (bit 1 flipped) in bits 6..7
                            const int8x16_t wl0 = vreinterpretq_s8_u8(vsliq_n_u8(vshlq_n_u8(l0, 2), f0, 6));
                            const int8x16_t wl1 = vreinterpretq_s8_u8(vsliq_n_u8(vshlq_n_u8(l1, 2), f1, 6));
                            // q - 32: the field (bit 1 flipped) in bits 6..7 over the high nibble, then sign-shifted
                            const int8x16_t wh0 = vshrq_n_s8(vreinterpretq_s8_u8(vsriq_n_u8(d0, l0, 2)), 2);
                            const int8x16_t wh1 = vshrq_n_s8(vreinterpretq_s8_u8(vsriq_n_u8(d1, l1, 2)), 2);
                            const int32x4_t sl = vld1q_s32(sct[half * 8 + sb][cp]);
                            const int32x4_t sh = vld1q_s32(sct[half * 8 + sb + 4][cp]);
                            for (int r = 0; r < RP; r++) {
                                const int8_t * p = qp[r] + half * 512 + sb * 64;
                                int32x4_t tl = vmmlaq_s32(vdupq_n_s32(0), wl0, vld1q_s8(p));
                                tl           = vmmlaq_s32(tl, wl1, vld1q_s8(p + 32));
                                int32x4_t th = vmmlaq_s32(vdupq_n_s32(0), wh0, vld1q_s8(p + 256));
                                th           = vmmlaq_s32(th, wh1, vld1q_s8(p + 288));
                                acc[r][cp] = vmlaq_s32(acc[r][cp], tl, sl);
                                acc[r][cp] = vmlaq_s32(acc[r][cp], th, sh);
                            }
                        }
                    }
                }
            }
            const float32x4_t q6d0 = vcvt_f32_f16(vld1_f16((const __fp16 *) q6[b].d));
            const float32x4_t q6d1 = vcvt_f32_f16(vld1_f16((const __fp16 *) (q6[b].d + 4)));
            for (int r = 0; r < RP; r++) {
                const int g = g0 + r;
                const block_q8_Kx4 * q8 = vy + (size_t) (g >> 1) * nb + b;
                int32x4_t a[4];
                for (int cp = 0; cp < 4; cp++) a[cp] = vshrq_n_s32(acc[r][cp], 2);
                const int32x4_t v[2][2] = { { vuzp1q_s32(a[0], a[1]), vuzp1q_s32(a[2], a[3]) },
                                            { vuzp2q_s32(a[0], a[1]), vuzp2q_s32(a[2], a[3]) } };
                for (int i = 0; i < 2; i++) {
                    float * o = s + (size_t) (2 * g + i) * bs + x * 8;
                    const float32x4_t q8d = vdupq_n_f32(q8->d[2 * (g & 1) + i]);
                    for (int j = 0; j < 2; j++) {
                        const float32x4_t scale = vmulq_f32(j ? q6d1 : q6d0, q8d);
                        const float32x4_t prev = b ? vld1q_f32(o + 4 * j) : vdupq_n_f32(0);
                        vst1q_f32(o + 4 * j, vmlaq_f32(prev, vcvtq_f32_s32(v[i][j]), scale));
                    }
                }
            }
        }
    }
}
// nrows real rows of contiguous 4-row q8_K panels; writes rows 0 .. 2*ceil(nrows/2)-1 of s. Row pairs go
// in balanced groups of at most 4 (8 rows), each group one pass over the weights.
static void kq6_gemm(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
                     const void * GGML_RESTRICT vy, int nrows, int nc) {
    const int nb = n / QK_K, npair = (nrows + 1) / 2;
    const int ng = (npair + KQ6_MAXRP - 1) / KQ6_MAXRP;
    int g = 0;
    for (int k = 0; k < ng; k++) {
        const int cnt = (npair - g) / (ng - k) + ((npair - g) % (ng - k) ? 1 : 0);
        const block_q6_Kx8 * w = (const block_q6_Kx8 *) vx;
        const block_q8_Kx4 * a = (const block_q8_Kx4 *) vy;
        switch (cnt) {
            case 1: kq6_rows<1>(nb, s, bs, w, a, g, nc); break;
            case 2: kq6_rows<2>(nb, s, bs, w, a, g, nc); break;
            case 3: kq6_rows<3>(nb, s, bs, w, a, g, nc); break;
            default: kq6_rows<4>(nb, s, bs, w, a, g, nc); break;
        }
        g += cnt;
    }
}
#else
#define KQ6_ON 0
#endif

// Size and alignment of the MUL_MAT_ID work-stealing counter's slot in wdata. One cache line
// so the counter never shares a line with the per-thread scratch that follows it. Declared
// here because both work_size() and forward_mul_mat_id() have to agree on it.
static constexpr size_t MMID_STEAL_ALIGN = 64;

// optplat campaign 1 (group): expert-major MUL_MAT_ID at prefill. When the ROWS deal is taken and the
// rows are batched through the gemm, a work item is a whole expert instead of one 4-row group: all of
// its rows are packed into up to GRP_PMAX contiguous 4-row panels in per-thread scratch and run through
// one gemm call, so the expert's weights are streamed once for all of its rows and the Q6_K r8 kernel
// pairs panels over one unpack. Each output row is still produced by one thread with the same kernel
// over the whole of ne00 from the same quantised row, so the bytes are unchanged. A one-row expert keeps
// the gemv (except on the kq6 path). Harvest review: an expert with more than 4*GRP_PMAX rows is several
// items, one per 32-row block, and the grouped deal is taken only when it gives every thread at least one
// item, so a few heavily loaded experts on many threads keep the 4-row deal. Ablation: GGML_CPU_OPTPLAT_C1
// without group (the scratch then shrinks back to one 4-row panel per thread).
static constexpr int64_t GRP_PMAX = 8;
static inline int64_t c1_pmax(void) { return (c1_flags() & C1_GROUP) ? GRP_PMAX : 1; }

// Job 129 (GGML_CPU_GLU_QUANT): SWIGLU computed inside the next matmul's activation quantisation.
// Elements [c0, c0 + len) of row `row` of the GLU's destination, with the stock row function
// (ggml_vec_swiglu_f32) on the same pointers. Every span starts and ends on a quantisation block
// (256 or 32 floats), so each element falls in the same 4-wide vector lane as in the stock whole-row
// call and gets the same vector silu: the same float, bit for bit.
static void ggml_repack_glu_span(const ggml_tensor * glu, int64_t row, int64_t c0, int64_t len) {
    const ggml_tensor * src0 = glu->src[0];
    const ggml_tensor * src1 = glu->src[1];
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int32_t swapped = ggml_get_op_params_i32(glu, 1);
    float * s0 = (float *) ((char *) src0->data + row * src0->nb[1]);
    float * s1 = (float *) ((char *) (src1 ? src1->data : src0->data) + row * (src1 ? src1->nb[1] : src0->nb[1]));
    if (!src1) {
        s0 += swapped ? nc : 0;
        s1 += swapped ? 0 : nc;
    }
    float * d = (float *) ((char *) glu->data + row * glu->nb[1]);
#ifdef GGML_BANK129_GLU_FAULT
    if ((row == 5 || glu->ne[1] == 1) && c0 == 0) { d[3] = 0.0f; ggml_vec_swiglu_f32((int) len - 4, d + 4, s0 + 4, s1 + 4); return; }   // broken build
#endif
    ggml_vec_swiglu_f32((int) len, d + c0, s0 + c0, s1 + c0);
}

// Job 129 guided chunk schedule (GGML_CPU_MM_GUIDED, see outside-switches.h). Chunk sizes shrink
// as the work runs out: each is the remaining work over (GUIDED_DIV x threads), rounded up to the
// column alignment and never under GUIDED_MIN columns, so the last chunks, which set when the op
// ends, are small. A pure function of (total, nth), so every thread derives the same list.
static int64_t ggml_mm_guided_size(int64_t rem, int nth, int64_t align) {
    const int64_t div  = ggml_cpu_mm_guided_div();
    int64_t       minc = ggml_cpu_mm_guided_min();
    minc = ((minc + align - 1) / align) * align;
    int64_t sz = (rem + div * nth - 1) / (div * nth);
    sz = ((sz + align - 1) / align) * align;
    return MAX(sz, minc);
}

class tensor_traits_base : public ggml::cpu::tensor_traits {
  public:
    virtual int repack(struct ggml_tensor * t, const void * data, size_t data_size) = 0;

    // Job 129 shared-input matmul groups (GGML_CPU_MM_GROUP). See ggml_repack_mm_group_forward.
    // mm_group_key: -1 if this dense MUL_MAT cannot join a group, else a key that is equal for two
    // ops exactly when they quantise src1 with the same quantiser into the same layout.
    virtual int     mm_group_key(const struct ggml_tensor * op) const { GGML_UNUSED(op); return -1; }
    virtual void    mm_group_quant(struct ggml_compute_params * params, struct ggml_tensor * op) { GGML_UNUSED(params); GGML_UNUSED(op); }
    virtual int64_t mm_group_nchunk(const struct ggml_compute_params * params, const struct ggml_tensor * op, int64_t & dr0) const { GGML_UNUSED(params); GGML_UNUSED(op); dr0 = 0; return 0; }
    virtual void    mm_group_chunk(struct ggml_compute_params * params, struct ggml_tensor * op, int64_t chunk, int64_t dr0) { GGML_UNUSED(params); GGML_UNUSED(op); GGML_UNUSED(chunk); GGML_UNUSED(dr0); }
    virtual void    mm_glu_forward(struct ggml_compute_params * params, struct ggml_tensor * op, const struct ggml_tensor * glu) { GGML_UNUSED(params); GGML_UNUSED(op); GGML_UNUSED(glu); }
    virtual void    mm_group_range(struct ggml_compute_params * params, struct ggml_tensor * op, int64_t s0, int64_t s1) { GGML_UNUSED(params); GGML_UNUSED(op); GGML_UNUSED(s0); GGML_UNUSED(s1); }
};

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE> class tensor_traits : public tensor_traits_base {

    // job 131f: the stock MXFP4 repack on Arm (4 columns, 4-byte interleave, Q8_0 activations)
    static constexpr bool k131_is_mx = K131_ON && std::is_same<BLOC_TYPE, block_mxfp4>::value &&
                                       INTER_SIZE == 4 && NB_COLS == 4 && PARAM_TYPE == GGML_TYPE_Q8_0;
#if K131_ON
    static size_t k131_mx_scratch(int64_t k) {
        const int64_t nb = k / 32;
        return GGML_PAD((size_t) ((K131_MXG + 1) / 2) * nb * sizeof(k131_pp), 64) + GGML_PAD((size_t) nb * sizeof(k131_dec), 64);
    }
#endif

    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        if (!ggml_cpu_fork_active()) {
            return stock_work_size(op, size);
        }
        // not realy a GGML_TYPE_Q8_0 but same size.
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                {
                    size = ggml_row_size(PARAM_TYPE, ggml_nelements(op->src[1]));
#if defined(GGML_J127C)
                    if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && INTER_SIZE == 8) {
                        if (ggml_q4k_pdtc() && j127c_shape_ok(op->src[1]->ne[0], op->src[1]->ne[1], op->src[1]->ne[2])) {
                            // job 127: room for t8pdtc's activation preparation (any Q8_K 8-interleave
                            // quantisation writes it, since in a group it may serve a Q4_K member)
                            size = GGML_PAD(size, 64);
                            size += (size_t) (op->src[1]->ne[1] / 8) * (op->src[1]->ne[0] / QK_K) * sizeof(t_act) + 64;
                        }
                    }
#endif
                    return true;
                }
            case GGML_OP_MUL_MAT_ID:
                {
                    const int64_t ne01 = op->src[0]->ne[1]; // src0 rows, i.e. dst columns
                    const int64_t ne02 = op->src[0]->ne[2]; // n_as, n_expert
                    const int64_t ne10 = op->src[1]->ne[0]; // n_embd
                    const int64_t ne12 = op->src[1]->ne[2]; // n_tokens

                    size = ggml_row_size(PARAM_TYPE, ggml_nelements(op->src[1]));
                    size = GGML_PAD(size, sizeof(int64_t)); // + padding for next block.

                    const size_t sizeof_mmid_row_mapping = sizeof(int64_t);

                    size += sizeof_mmid_row_mapping*ne02*(ne12 + 1);

                    // the op's own work-stealing counter, alone on a cache line so that the
                    // threads hammering it do not share a line with the scratch below
                    size  = GGML_PAD(size, MMID_STEAL_ALIGN);
                    size += MMID_STEAL_ALIGN;

                    // per thread: the 4-row interleaved activation panel of one group, and the
                    // 4 x ne01 f32 tile the gemm writes before the rows are scattered to dst
                    size  = GGML_PAD(size, 64);
                    // (optplat group: up to GRP_PMAX panels and tile rows of 4 each, so 32 rows)
                    size += (size_t) n_threads*4*c1_pmax()*ggml_row_size(PARAM_TYPE, ne10);
                    size  = GGML_PAD(size, 64);
                    size += (size_t) n_threads*4*c1_pmax()*ne01*sizeof(float);

#if K131_ON
                    // job 131f: per thread, the mxd row-pair panel of one work item and the
                    // decoded 8-column group (both sized from ne10 = K)
                    if constexpr (k131_is_mx) {
                        size  = GGML_PAD(size, 64);
                        size += (size_t) n_threads*k131_mx_scratch(ne10);
                    }
#endif

                    return true;
                }
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (!ggml_cpu_fork_active()) {
            switch (op->op) {
                case GGML_OP_MUL_MAT:
                    stock_forward_mul_mat(params, op);
                    return true;
                case GGML_OP_MUL_MAT_ID:
                    stock_forward_mul_mat_id(params, op);
                    return true;
                default:
                    break;
            }
            return false;
        }
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                forward_mul_mat(params, op);
                return true;
            case GGML_OP_MUL_MAT_ID:
                forward_mul_mat_id(params, op);
                return true;
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    // ---- stock's repacked MUL_MAT / MUL_MAT_ID, verbatim from the base (renamed; the chunk counter
    // calls name slot 0, which is stock's counter). With every fork switch off (ggml_cpu_fork_active()
    // false) work_size and compute_forward route here, so the off path is stock's code.
    bool stock_work_size(const struct ggml_tensor * op, size_t & size) {
        // not realy a GGML_TYPE_Q8_0 but same size.
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                {
                    size = ggml_row_size(PARAM_TYPE, ggml_nelements(op->src[1]));
                    return true;
                }
            case GGML_OP_MUL_MAT_ID:
                {
                    size = ggml_row_size(PARAM_TYPE, ggml_nelements(op->src[1]));
                    size = GGML_PAD(size, sizeof(int64_t)); // + padding for next block.

                    const int64_t ne02 = op->src[0]->ne[2]; // n_as, n_expert
                    const int64_t ne12 = op->src[1]->ne[2]; // n_tokens

                    const size_t sizeof_mmid_row_mapping = sizeof(int64_t);

                    size += sizeof_mmid_row_mapping*ne02*(ne12 + 1);

                    return true;
                }
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    void stock_forward_mul_mat_one_chunk(ggml_compute_params * params,
                                   ggml_tensor *         op,
                                   int64_t               src0_start,
                                   int64_t               src0_end,
                                   int64_t               src1_start,
                                   int64_t               src1_end) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const size_t src1_col_stride = ggml_row_size(PARAM_TYPE, ne10);

        GGML_ASSERT(ne03 == 1 && ne13 == 1);
        GGML_ASSERT(ne12 % ne02 == 0);
        const int64_t r2 = ne12 / ne02;

        const int64_t i12 = src1_start / ne1;
        const int64_t i11 = src1_start - i12 * ne1;

        // Determine batch index
        const int64_t i02 = i12 / r2;

        const int64_t i1 = i11;
        const int64_t i2 = i12;

        const char * src0_ptr = (const char *) src0->data + i02 * nb02;
        const char * src1_ptr = (const char *) params->wdata + (i11 + i12 * ne11) * src1_col_stride;
        char *       dst_ptr  = ((char *) dst->data + (i1 * nb1 + i2 * nb2));

        const int64_t nrows = src1_end - src1_start;
        const int64_t ncols = src0_end - src0_start;

        GGML_ASSERT(src1_ptr + src1_col_stride * nrows <= (const char *) params->wdata + params->wsize);

        // If there are more than three rows in src1, use gemm; otherwise, use gemv.
        if (nrows > 3) {
            gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
                                                             src0_ptr + src0_start * nb01, src1_ptr,
                                                             nrows - (nrows % 4), ncols);
        }
        for (int iter = nrows - (nrows % 4); iter < nrows; iter++) {
            gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr + (iter * nb1)) + src0_start,
                                                             ne01, src0_ptr + src0_start * nb01,
                                                             src1_ptr + (src1_col_stride * iter), 1 /* nrows */, ncols);
        }
    }

    void stock_forward_mul_mat(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        GGML_ASSERT(ne0 == ne01);
        GGML_ASSERT(ne1 == ne11);
        GGML_ASSERT(ne2 == ne12);
        GGML_ASSERT(ne3 == ne13);

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        // TODO: General batched mul mat for 4D tensors
        // Currently only supports 3D tensors
        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3 == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        GGML_ASSERT(ggml_n_dims(op->src[0]) == 2);
        // GGML_ASSERT(ggml_n_dims(op->src[1]) == 2);

        char *       wdata = static_cast<char *>(params->wdata);
        const size_t nbw1  = ggml_row_size(PARAM_TYPE, ne10);
        const size_t nbw2  = nbw1 * ne11;

        assert(params->wsize >= nbw2 * ne12);

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        // INFO: Quantization is done in planes to avoid extra complexity in chunking.
        // Flattening dimensions not multiple of INTER_SIZE would require extra handling depending on how
        // the planes are broadcast.
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            char * data_ptr  = (char *) src1->data + i12 * nb12;
            char * wdata_ptr = wdata + i12 * nbw2;

            for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {
                ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *) (data_ptr + i11 * nb11),
                                                            (void *) (wdata_ptr + i11 * nbw1), 4, ne10);
            }

            const int64_t i11_processed = ne11 - ne11 % 4;
            for (int64_t i11 = i11_processed + ith; i11 < ne11; i11 += nth) {
                from_float((float *) (data_ptr + i11 * nb11), (void *) (wdata_ptr + i11 * nbw1), ne10);
            }
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        // 4x chunks per thread
        const int64_t nr0 = ggml_nrows(op->src[0]);

        int     nth_scaled  = nth * 4;
        int64_t chunk_size0 = (nr0 + nth_scaled - 1) / nth_scaled;
        int64_t nchunk0     = (nr0 + chunk_size0 - 1) / chunk_size0;

        // src1 is chunked only by full planes.
        // When we flatten we need to address dimensions not multiple of the q8 INTER_SIZE
        // to route them thorugh GEMV.
        // nchunk1 = ne12 also avoids messing the chunking for models with no 3d tensors
        // to avoid affecting their performance
        int64_t nchunk1 = ne12;

        // Ensure minimum chunk size to avoid alignment issues with high thread counts
        // Minimum chunk size should be at least NB_COLS to prevent overlapping chunks after alignment
        const int64_t min_chunk_size = NB_COLS;
        if (nchunk0 > 0 && (nr0 / nchunk0) < min_chunk_size && nr0 >= min_chunk_size) {
            nchunk0 = (nr0 + min_chunk_size - 1) / min_chunk_size;
        }

        int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        // Only increase nchunk0 to nth if it won't make chunks too small
        if (nth == 1 || ((nchunk0 < nth || disable_chunking) && (nr0 + nth - 1) / nth >= min_chunk_size)) {
            nchunk0 = nth;
            dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        }

        // Ensure nchunk doesn't exceed the number of rows divided by minimum chunk size
        // This prevents creating too many tiny chunks that could overlap after alignment
        const int64_t max_nchunk = (nr0 + min_chunk_size - 1) / min_chunk_size;
        nchunk0                  = MIN(nchunk0, max_nchunk);

        if (ith == 0) {
            // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
            ggml_threadpool_chunk_set(params->threadpool, 0, nth);
        }

        ggml_barrier(params->threadpool);

        // The first chunk comes from our thread_id, the rest will get auto-assigned.
        int current_chunk = ith;

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            int64_t src0_start = dr0 * ith0;
            int64_t src0_end   = MIN(src0_start + dr0, nr0);

            // full-plane range for src1
            int64_t src1_start = ith1 * ne11;
            int64_t src1_end = (ith1 + 1) * ne11;

            // Align boundaries to NB_COLS - round up to ensure all data is included
            // The chunk size limiting above ensures chunks are large enough to prevent overlaps
            src0_start = (src0_start % NB_COLS) ? src0_start + NB_COLS - (src0_start % NB_COLS) : src0_start;
            src0_end   = (src0_end % NB_COLS) ? src0_end + NB_COLS - (src0_end % NB_COLS) : src0_end;
            src0_end   = MIN(src0_end, ne01);

            // Make sure current plane is the last one before exiting
            if (src0_start >= src0_end) {
                current_chunk = ggml_threadpool_chunk_add(params->threadpool, 0, 1);
                continue;
            }

            stock_forward_mul_mat_one_chunk(params, dst, src0_start, src0_end, src1_start, src1_end);

            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 0, 1);
        }
    }

    void stock_forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        // we don't support permuted src0 or src1
        GGML_ASSERT(nb00 == ggml_type_size(src0->type));
        GGML_ASSERT(nb10 == ggml_type_size(src1->type));

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3  == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        // row groups
        const int n_ids = ids->ne[0]; // n_expert_used
        const int n_as  = ne02;       // n_expert

        const size_t nbw1 = ggml_row_size(PARAM_TYPE, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        struct mmid_row_mapping {
            int32_t i1;
            int32_t i2;
        };

        GGML_ASSERT(params->wsize >=
                (GGML_PAD(nbw3, sizeof(int64_t)) +
                 n_as*(ne12 + 1)*sizeof(mmid_row_mapping))
                );

        auto * wdata          = (char *)params->wdata;
        auto * wdata_src1_end = (char *)wdata + GGML_PAD(nbw3, sizeof(int64_t));

        // total of [n_as][ne12 + 1] elements of type mmid_row_mapping (2*int32_t = int64_t)
        auto * matrix_row_counts = (int64_t *) (wdata_src1_end);                                        // [n_as]
        struct mmid_row_mapping * matrix_rows = (struct mmid_row_mapping *) (matrix_row_counts + n_as); // [n_as][ne12]

        // src1: float32 => param type
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                from_float((float *)((char *) src1->data + i12 * nb12 + i11 * nb11),
                           (void *)               (wdata + i12 * nbw2 + i11 * nbw1),
                           ne10);
            }
        }

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * ne12 + (i1)]

        if (ith == 0) {
            // initialize matrix_row_counts
            memset(matrix_row_counts, 0, n_as * sizeof(int64_t));

            // group rows by src0 matrix
            for (int32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                for (int32_t id = 0; id < n_ids; ++id) {
                    const int32_t i02 =
                        *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);

                    GGML_ASSERT(i02 >= 0 && i02 < n_as);

                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = { id, iid1 };
                    matrix_row_counts[i02] += 1;
                }
            }
        }

        ggml_barrier(params->threadpool);

        // compute each matrix multiplication in sequence
        for (int cur_a = 0; cur_a < n_as; ++cur_a) {
            const int64_t cne1 = matrix_row_counts[cur_a];

            if (cne1 == 0) {
                continue;
            }

            const auto * src0_cur = (const char *) src0->data + cur_a*nb02;

            //const int64_t nr0 = ne01; // src0 rows
            const int64_t nr1 = cne1; // src1 rows

            int64_t src0_cur_start = (ith * ne01) / nth;
            int64_t src0_cur_end   = ((ith + 1) * ne01) / nth;

            // Align boundaries to NB_COLS - round up to ensure all data is included
            src0_cur_start = (src0_cur_start % NB_COLS) ? src0_cur_start + NB_COLS - (src0_cur_start % NB_COLS) : src0_cur_start;
            src0_cur_end   = (src0_cur_end   % NB_COLS) ? src0_cur_end   + NB_COLS - (src0_cur_end   % NB_COLS) : src0_cur_end;
            if (src0_cur_end > ne01) {
                src0_cur_end = ne01;
            }

            if (src0_cur_start >= src0_cur_end) {
                return;
            }

            for (int ir1 = 0; ir1 < nr1; ir1++) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                const int id = row_mapping.i1;  // selected expert index

                const int64_t i11 = id % ne11;
                const int64_t i12 = row_mapping.i2;  // row index in src1

                const int64_t i1 = id;               // selected expert index
                const int64_t i2 = i12;              // row

                const auto * src1_col = (const char *) wdata + (i11 * nbw1 + i12 * nbw2);

                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                    ne00, (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, ne01,
                    src0_cur + src0_cur_start * nb01, src1_col, 1, src0_cur_end - src0_cur_start);
            }
        }
#undef MMID_MATRIX_ROW
    }


    void forward_mul_mat_one_chunk(ggml_compute_params * params,
                                   ggml_tensor *         op,
                                   int64_t               src0_start,
                                   int64_t               src0_end,
                                   int64_t               src1_start,
                                   int64_t               src1_end) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const size_t src1_col_stride = ggml_row_size(PARAM_TYPE, ne10);

        GGML_ASSERT(ne03 == 1 && ne13 == 1);
        GGML_ASSERT(ne12 % ne02 == 0);
        const int64_t r2 = ne12 / ne02;

        const int64_t i12 = src1_start / ne1;
        const int64_t i11 = src1_start - i12 * ne1;

        // Determine batch index
        const int64_t i02 = i12 / r2;

        const int64_t i1 = i11;
        const int64_t i2 = i12;

        const char * src0_ptr = (const char *) src0->data + i02 * nb02;
        const char * src1_ptr = (const char *) params->wdata + (i11 + i12 * ne11) * src1_col_stride;
        char *       dst_ptr  = ((char *) dst->data + (i1 * nb1 + i2 * nb2));

        const int64_t nrows = src1_end - src1_start;
        const int64_t ncols = src0_end - src0_start;

        GGML_ASSERT(src1_ptr + src1_col_stride * nrows <= (const char *) params->wdata + params->wsize);

#if defined(GGML_J127C)
        if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 8 && NB_COLS == 8 && PARAM_TYPE == GGML_TYPE_Q8_K) {
            // job 127 t8pdtc (v2): state keyed by this tensor and this wdata, never by thread history
            if (ggml_q4k_pdtc() && j127c_shape_ok(ne10, ne11, ne12) && ne02 == 1 && src1_start == 0 && nrows == ne11 &&
                src0_start % 8 == 0 && ncols % 8 == 0) {
                const j127c_side * side = j127c_side_of(src0->data, ggml_nbytes(src0));
                if (side != NULL) {
                    const int64_t nbk = ne00 / QK_K;
                    const t_act * ta = (const t_act *) GGML_PAD((uintptr_t) ((const char *) params->wdata + src1_col_stride * ne11 * ne12), 64);
                    j127c_gemm((int) ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
                               (const block_q4_Kx8 *) (src0_ptr + src0_start * nb01), side + (src0_start / 8) * nbk,
                               (const block_q8_Kx4 *) src1_ptr, ta, (int) nrows, (int) (ncols / 8));
                    return;
                }
            }
        }
#endif
        // If there are more than three rows in src1, use gemm; otherwise, use gemv.
        if (nrows > 3) {
            gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
                                                             src0_ptr + src0_start * nb01, src1_ptr,
                                                             nrows - (nrows % 4), ncols);
        }
        for (int iter = nrows - (nrows % 4); iter < nrows; iter++) {
            gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr + (iter * nb1)) + src0_start,
                                                             ne01, src0_ptr + src0_start * nb01,
                                                             src1_ptr + (src1_col_stride * iter), 1 /* nrows */, ncols);
        }
    }

  public:
    // ---- job 129: the group interface. Only the dense chunked path (ne11 >= 2, one plane) joins.
    int mm_group_key(const struct ggml_tensor * op) const override {
        if (op->op != GGML_OP_MUL_MAT || op->src[1]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) { return -1; }
        // job 131 (GGML_CPU_MM_GROUP_N1): one-row decode joins groups too
        const int64_t min_rows = ggml_cpu_mm_group_n1() ? 1 : 2;
        if (ggml_n_dims(op->src[0]) != 2 || op->src[1]->ne[1] < min_rows || op->src[1]->ne[2] != 1 || op->src[1]->ne[3] != 1) { return -1; }
        if (op->nb[0] != sizeof(float) || op->ne[0] != op->src[0]->ne[1]) { return -1; }
        return (int) PARAM_TYPE * 64 + (int) INTER_SIZE;
    }
    void mm_group_quant(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        forward_mul_mat(params, op, /*quant_only =*/ true);
    }
    // the same chunk geometry forward_mul_mat's work-stealing loop uses (one plane)
    int64_t mm_group_nchunk(const struct ggml_compute_params * params, const struct ggml_tensor * op, int64_t & dr0) const override {
        const int     nth = params->nth;
        const int64_t nr0 = ggml_nrows(op->src[0]);
        const bool disable_chunking = ggml_is_numa();
        int     nth_scaled  = nth * ggml_tail_mm_chunks();
        int64_t chunk_size0 = (nr0 + nth_scaled - 1) / nth_scaled;
        int64_t nchunk0     = (nr0 + chunk_size0 - 1) / chunk_size0;
        const int64_t min_chunk_size = NB_COLS;
        if (nchunk0 > 0 && (nr0 / nchunk0) < min_chunk_size && nr0 >= min_chunk_size) {
            nchunk0 = (nr0 + min_chunk_size - 1) / min_chunk_size;
        }
        dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        if (nth == 1 || ((nchunk0 < nth || disable_chunking) && (nr0 + nth - 1) / nth >= min_chunk_size)) {
            nchunk0 = nth;
            dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        }
        const int64_t max_nchunk = (nr0 + min_chunk_size - 1) / min_chunk_size;
        nchunk0 = MIN(nchunk0, max_nchunk);
        return nchunk0;
    }
    void mm_group_chunk(struct ggml_compute_params * params, struct ggml_tensor * op, int64_t chunk, int64_t dr0) override {
        const int64_t nr0  = ggml_nrows(op->src[0]);
        const int64_t ne01 = op->src[0]->ne[1];
        int64_t src0_start = dr0 * chunk;
        int64_t src0_end   = MIN(src0_start + dr0, nr0);
        src0_start = (src0_start % NB_COLS) ? src0_start + NB_COLS - (src0_start % NB_COLS) : src0_start;
        src0_end   = (src0_end   % NB_COLS) ? src0_end   + NB_COLS - (src0_end   % NB_COLS) : src0_end;
        src0_end   = MIN(src0_end, ne01);
        if (src0_start < src0_end) {
            forward_mul_mat_one_chunk(params, op, src0_start, src0_end, 0, op->src[1]->ne[1]);
        }
    }

    void mm_glu_forward(struct ggml_compute_params * params, struct ggml_tensor * op, const struct ggml_tensor * glu) override {
        forward_mul_mat(params, op, false, glu);
    }

    void mm_group_range(struct ggml_compute_params * params, struct ggml_tensor * op, int64_t s0, int64_t s1) override {
        // s0 is a multiple of 8, which every NB_COLS here divides
        GGML_ASSERT(s0 % NB_COLS == 0);
        forward_mul_mat_one_chunk(params, op, s0, MIN(s1, op->src[0]->ne[1]), 0, op->src[1]->ne[1]);
    }

    // Job 139 (GGML_CPU_MM_TAIL1 nobar, default off): one-row dense matmul with NO in-op pool barrier.
    //
    // Stock (and comb10) quantise the one src1 row block by block across the threads, then every thread
    // waits at a pool barrier (2.3 to 2.6 us at 48 threads on Graviton4, plus the start skew of the
    // slowest thread) before the first chunk. Here every thread quantises the whole row itself into a
    // thread-private buffer and starts computing at once.
    //
    // Bit-identical: from_float (quantize_row_q8_0 / q8_K) derives each block only from its own 32 or
    // 256 floats, so the whole-row call writes exactly the bytes the block-split calls write, and every
    // thread sees the same bytes. The chunk geometry (equal chunks, or the guided list when guided
    // applies, or the resident static split) and the gemv are the stock ones: each output row is one
    // gemv over the whole of ne00 by one thread, whichever thread that is.
    //
    // The shared counter: stock thread 0 stores nth into the pool's chunk counter before the barrier.
    // Without the barrier that store could land after another thread's first fetch_add, so this path
    // uses its own counter per work-buffer slot, which is 0 at entry. Thread ith takes chunk ith, then
    // chunk nth + fetch_add(1) until that is >= total. There are exactly `total` claims in all (every
    // successful claim and one final failing claim per participating thread), so the claim that returns
    // total - 1 is the last one; that thread stores 0 back. The node's own end barrier (seq_cst fences)
    // orders the store before the counter's next use, as it already orders stock's counter.
    struct alignas(64) t1_slot_t { std::atomic<int> v{0}; char pad[64 - sizeof(std::atomic<int>)]; };
    static t1_slot_t * t1_counters() { static t1_slot_t c[9]; return c; }

    void forward_mul_mat_nobar(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        const size_t nbw1 = ggml_row_size(PARAM_TYPE, ne10);
        thread_local std::vector<uint8_t> t1_buf;
        if (t1_buf.size() < nbw1 + 64) { t1_buf.resize(nbw1 + 64); }
        char * priv = (char *) GGML_PAD((uintptr_t) t1_buf.data(), 64);
        ggml_get_type_traits_cpu(PARAM_TYPE)->from_float((const float *) src1->data, (void *) priv, ne10);

        ggml_compute_params p1 = *params;
        p1.wdata = priv;
        p1.wsize = nbw1;

        const int64_t nr0 = ggml_nrows(src0);

        // the resident static split (mm-invoke change 2): no counter at all; job 144 (GGML_CPU_MM_SPLIT1) takes
        // the same split for the named types whatever the working set
        const bool mm_resident = ggml_mm_static_resident(params->mm_weight_bytes);
        const bool nb_static1 = ggml_mm_static1() && mm_resident && nr0 == ne01 && ne01 >= NB_COLS;
        const bool nb_split1  = !nb_static1 && nr0 == ne01 && ne01 >= NB_COLS && ggml_cpu_mm_split1(src0->type);
        if (nb_static1 || nb_split1) {
            int64_t s0 = ((int64_t) ith       * ne01) / nth;
            int64_t s1 = ((int64_t) (ith + 1) * ne01) / nth;
            s0 = (s0 % NB_COLS) ? s0 + NB_COLS - (s0 % NB_COLS) : s0;
            s1 = (s1 % NB_COLS) ? s1 + NB_COLS - (s1 % NB_COLS) : s1;
            s1 = MIN(s1, ne01);
            if (nb_split1 && ith == 0) { ggml_cpu_mm_split1_count(0); }
#ifdef GGML_BANK144_SPLIT1_FAULT
            if (nb_split1 && s1 == ne01 && nth > 1) { s1 -= NB_COLS; }   // deliberately broken build: the last column block is dropped
#endif
#ifdef GGML_J139_FAULT
            if (s1 == ne01) { return; }   // deliberately broken build: the range ending at the last column is dropped
#endif
            if (s0 < s1) { forward_mul_mat_one_chunk(&p1, dst, s0, s1, 0, 1); }
            return;
        }

        // chunk bounds, exactly as forward_mul_mat's loops derive them (one plane)
        thread_local std::vector<int64_t> gb;
        gb.clear(); gb.push_back(0);
        if (ggml_cpu_mm_guided_for(nr0, nth)) {
            while (gb.back() < nr0) { gb.push_back(MIN(nr0, gb.back() + ggml_mm_guided_size(nr0 - gb.back(), nth, NB_COLS))); }
        } else {
            int     nth_scaled  = nth * ggml_tail_mm_chunks();
            int64_t chunk_size0 = (nr0 + nth_scaled - 1) / nth_scaled;
            int64_t nchunk0     = (nr0 + chunk_size0 - 1) / chunk_size0;
            const int64_t min_chunk_size = NB_COLS;
            if (nchunk0 > 0 && (nr0 / nchunk0) < min_chunk_size && nr0 >= min_chunk_size) {
                nchunk0 = (nr0 + min_chunk_size - 1) / min_chunk_size;
            }
            int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
            if ((nchunk0 < nth || ggml_is_numa()) && (nr0 + nth - 1) / nth >= min_chunk_size) {
                nchunk0 = nth;
                dr0 = (nr0 + nchunk0 - 1) / nchunk0;
            }
            const int64_t max_nchunk = (nr0 + min_chunk_size - 1) / min_chunk_size;
            nchunk0 = MIN(nchunk0, max_nchunk);
            for (int64_t c = 0; c < nchunk0; c++) {
                int64_t s1 = MIN(dr0 * (c + 1), nr0);
                s1 = (s1 % NB_COLS) ? s1 + NB_COLS - (s1 % NB_COLS) : s1;
                gb.push_back(MIN(s1, ne01));
            }
        }
        const int64_t total = (int64_t) gb.size() - 1;

        std::atomic<int> & ctr = t1_counters()[params->wslot <= 0 ? 8 : (params->wslot & 7)].v;
        int64_t c = ith;
        while (c < total) {
            const int64_t s0 = gb[c], s1 = gb[c + 1];
#ifdef GGML_J139_FAULT
            const bool skip = (s1 == ne01 && s0 < s1);   // deliberately broken build: the chunk ending at the last column is dropped
#else
            const bool skip = false;
#endif
            if (s0 < s1 && !skip) { forward_mul_mat_one_chunk(&p1, dst, s0, s1, 0, 1); }
            const int v = ctr.fetch_add(1, std::memory_order_relaxed);
            if (v == total - 1) { ctr.store(0, std::memory_order_relaxed); }
            c = nth + v;
        }
    }

    void forward_mul_mat(ggml_compute_params * params, ggml_tensor * op, bool quant_only = false, const ggml_tensor * glu = nullptr) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        GGML_ASSERT(ne0 == ne01);
        GGML_ASSERT(ne1 == ne11);
        GGML_ASSERT(ne2 == ne12);
        GGML_ASSERT(ne3 == ne13);

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        // TODO: General batched mul mat for 4D tensors
        // Currently only supports 3D tensors
        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3 == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        GGML_ASSERT(ggml_n_dims(op->src[0]) == 2);
        // GGML_ASSERT(ggml_n_dims(op->src[1]) == 2);

        char *       wdata = static_cast<char *>(params->wdata);
        const size_t nbw1  = ggml_row_size(PARAM_TYPE, ne10);
        const size_t nbw2  = nbw1 * ne11;

        assert(params->wsize >= nbw2 * ne12);

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        // job 139 (GGML_CPU_MM_TAIL1 nobar): one row, one plane, no GLU fusion, not a group quantisation
        if (!quant_only && glu == nullptr && nth > 1 && ne11 == 1 && ne12 == 1 && ne02 == 1 &&
            ne10 <= (int64_t) ggml_cpu_mm_tail1_kmax() && ggml_cpu_mm_tail1_nobar()) {
            forward_mul_mat_nobar(params, op);
            return;
        }

        // mm-invoke change 1: PARALLEL src1 QUANTISATION AT ONE ROW.
        //
        // The loops below split src1 by ROWS, so at decode (ne11 == 1) thread 0 quantises the
        // only row and every other thread goes straight to the internal barrier and waits for
        // it. Measured on the A725 quad that is the single largest per-invocation item: the
        // barrier costs 0.5 us on thread 0 and 2.5 to 4.0 us on the others, and the difference
        // IS this serial quantisation (2.4 us at ne10 = 1536, 3.8 us at 2560).
        //
        // Every quantisation format used as PARAM_TYPE here derives a block ENTIRELY from its
        // own elements: quantize_row_q8_K_ref takes amax over its 256 floats and quantize_row_q8_0
        // over its 32, with no state carried between blocks. So a call on a sub-range of WHOLE
        // blocks writes exactly the bytes the whole-row call would have written for those blocks,
        // and splitting the row's blocks across threads is bit-identical. It changes which thread
        // writes a byte, never the byte.
        //
        // Restricted to the one-row one-plane case, which is decode: with more rows than threads
        // the existing row split already has work for everyone.
        const int64_t q_blck = ggml_blck_size(PARAM_TYPE);
        const size_t  q_tsz  = ggml_type_size(PARAM_TYPE);
        const bool    q_par  = ggml_mm_parquant() && nth > 1 && ne12 == 1 && ne11 == 1 &&
                               q_blck > 0 && (ne10 % q_blck) == 0 && (ne10 / q_blck) > 1;

        if (q_par) {
            const int64_t nblk = ne10 / q_blck;
            const int64_t b0   = ((int64_t) ith       * nblk) / nth;
            const int64_t b1   = ((int64_t) (ith + 1) * nblk) / nth;
            if (b1 > b0) {
                if (glu) { ggml_repack_glu_span(glu, 0, b0 * q_blck, (b1 - b0) * q_blck); }
                from_float((float *) ((char *) src1->data) + b0 * q_blck,
                           (void *) (wdata + (size_t) b0 * q_tsz), (b1 - b0) * q_blck);
            }
        } else {
        // INFO: Quantization is done in planes to avoid extra complexity in chunking.
        // Flattening dimensions not multiple of INTER_SIZE would require extra handling depending on how
        // the planes are broadcast.
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            char * data_ptr  = (char *) src1->data + i12 * nb12;
            char * wdata_ptr = wdata + i12 * nbw2;

            // Job 124 (GGML_CPU_MM_QSPLIT=blocks, the default; see bank-switches.h): when the
            // 4-row groups do not divide evenly over the threads (16 groups over 10 threads at a
            // 64-user decode gives six threads two groups and four threads one), deal out
            // (group, K block) units evenly instead. Every block of the interleaved 4-row output
            // is derived only from the 4 x blck floats of that block (per-block amax, scale and
            // sums), so quantising a group's blocks in pieces writes exactly the bytes the whole
            // group call writes. The pieces go through the same quantiser on a contiguous copy
            // of the 4 rows' sub-range, which is what the quantiser's row stride requires.
            const int64_t q_ngrp = (ne11 - ne11 % 4) / 4;
            const int64_t q_bsz  = ggml_blck_size(PARAM_TYPE);
            const int64_t q_nblk = q_bsz > 0 ? ne10 / q_bsz : 0;
            const bool    q_split = ggml_cpu_mm_qsplit_blocks() && nth > 1 && q_ngrp > 0 && (q_ngrp % nth) != 0 &&
                                    q_nblk > 1 && (ne10 % q_bsz) == 0 && nb11 == (size_t) ne10 * sizeof(float);
            if (q_split) {
                const int64_t units = q_ngrp * q_nblk;
                const int64_t u0    = (ith * units) / nth;
                const int64_t u1    = ((ith + 1) * units) / nth;
                const size_t  oblk  = 4 * ggml_type_size(PARAM_TYPE);   // one interleaved block of 4 rows
                thread_local std::vector<float> q_tmp;
                for (int64_t u = u0; u < u1;) {
                    const int64_t g  = u / q_nblk;
                    const int64_t b0 = u % q_nblk;
                    const int64_t b1 = std::min<int64_t>(q_nblk, b0 + (u1 - u));
                    const float * src = (const float *) (data_ptr + 4 * g * nb11);
                    char *        dst = wdata_ptr + 4 * g * nbw1 + (size_t) b0 * oblk;
                    if (glu) {
                        for (int r = 0; r < 4; r++) { ggml_repack_glu_span(glu, 4 * g + r, b0 * q_bsz, (b1 - b0) * q_bsz); }
                    }
                    if (b0 == 0 && b1 == q_nblk) {
                        ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>(src, (void *) dst, 4, ne10);
                    } else {
                        const int64_t len = (b1 - b0) * q_bsz;
                        q_tmp.resize((size_t) (4 * len));
                        for (int r = 0; r < 4; r++) {
                            memcpy(q_tmp.data() + r * len, src + r * ne10 + b0 * q_bsz, (size_t) len * sizeof(float));
                        }
                        ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>(q_tmp.data(), (void *) dst, 4, len);
                    }
                    u += b1 - b0;
                }
            } else {
            for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {
                if (glu) {
                    for (int r = 0; r < 4; r++) { ggml_repack_glu_span(glu, i11 + r, 0, ne10); }
                }
                ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *) (data_ptr + i11 * nb11),
                                                            (void *) (wdata_ptr + i11 * nbw1), 4, ne10);
            }
            }

            const int64_t i11_processed = ne11 - ne11 % 4;
            for (int64_t i11 = i11_processed + ith; i11 < ne11; i11 += nth) {
                if (glu) { ggml_repack_glu_span(glu, i11, 0, ne10); }
                from_float((float *) (data_ptr + i11 * nb11), (void *) (wdata_ptr + i11 * nbw1), ne10);
            }
        }
        }

#if defined(GGML_J127C)
        // Job 127 t8pdtc (v2): after the quantisation, and BEFORE the group's quant_only return, every
        // Q8_K interleave-8 quantisation in the t8pdtc shape range writes the activation preparation at
        // a fixed place past the quantised rows, where any Q4_K chunk on this wdata finds it.
        if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && INTER_SIZE == 8) {
            if (ggml_q4k_pdtc() && j127c_shape_ok(ne10, ne11, ne12)) {
                const int64_t nbk = ne10 / QK_K, nyb = ne11 / 8;
                t_act * ta = (t_act *) GGML_PAD((uintptr_t) (wdata + nbw2 * ne12), 64);
                GGML_ASSERT((char *) (ta + nyb * nbk) <= wdata + params->wsize);
                ggml_barrier(params->threadpool);
                const block_q8_Kx4 * q8p = (const block_q8_Kx4 *) wdata;
                for (int64_t u = ith; u < nyb * nbk; u += nth) {
                    const int64_t yi = u / nbk, b = u % nbk;
                    t_prep_act(&q8p[(size_t) (2 * yi) * nbk + b], &q8p[(size_t) (2 * yi + 1) * nbk + b], &ta[u]);
                }
            }
        }
#endif

        if (quant_only) {
            return;   // job 129 group: the caller takes the barrier and runs the chunks
        }

        const int64_t nr0_static = ggml_nrows(op->src[0]);

        // mm-invoke change 2: STATIC ROW SPLIT AT ONE ROW, NO CHUNK COUNTER.
        //
        // At decode the work-stealing loop below cuts src0 into nth * GGML_CPU_MM_CHUNKS
        // chunks and hands them out through the threadpool's single shared atomic counter:
        // one relaxed store, one barrier and about four contended fetch_adds per thread per
        // matmul, plus the chunk geometry (two divisions, a MIN chain and the NB_COLS
        // rounding) recomputed on every call. There is nothing to balance: at one token every
        // chunk is the same number of output rows over the same ne00, so a fixed contiguous
        // range per thread does the same work.
        //
        // Bit-identity is the same argument the GGML_CPU_MM_CHUNKS comment below already makes.
        // Each output row is its own dot product over the whole of ne00; which thread computes
        // it, and how many rows are passed to one gemv call, changes neither the accumulation
        // order within a row nor the order of rows within a thread. The boundaries are rounded
        // up to NB_COLS exactly as the chunk loop rounds them, so every row is covered exactly
        // once and the repacked group a gemv call sees is the same group.
        //
        // It also takes this node OFF the shared chunk counter entirely, which is what lets the
        // work-buffer regions of change 4 make two decode matmuls independent.
        // RESIDENCY GATE, added after job 103 measured the ungated form. The static split
        // removes the work-stealing counter, and the counter is what lets a fast thread take
        // a second chunk while a slow one is still on its first. On the GB10 the ten big
        // cores are NOT equal (the bimodal finding: they sit in two L3 domains and run at
        // different speeds), so with the counter gone a streamed matmul finishes when the
        // slowest five finish. Measured on ten big cores: resident synth-L1 and synth-L2
        // gain 15 and 19 percent, streamed BitNet tg128 loses 4 percent and Maple npl 1
        // loses 15 percent.
        //
        // The quantity that separates those two groups is the graph's WHOLE weight working
        // set, not the size of this matmul: the largest single weight is 1.7 MB on the
        // synthetic models and 4.4 MB on BitNet, so every model on the bench is far under any
        // per-matrix threshold and a per-matrix test would change nothing. The working sets
        // are 7.9 MB (synth-L1), 14.1 MB (synth-L2), 100.7 MB (synth-L16), 512 MB (BitNet)
        // and gigabytes (Maple), which 16 MB cuts exactly where the measurement does.
        const bool mm_resident = ggml_mm_static_resident(params->mm_weight_bytes);

        const bool mm_one_row = ne11 == 1 && ne12 == 1 && ne02 == 1 && nr0_static == ne01 && ne01 >= NB_COLS;
        const bool mm_static1 = ggml_mm_static1() && mm_resident && mm_one_row;
        // job 144 (GGML_CPU_MM_SPLIT1): the same static split for the named types, whatever the working set
        const bool mm_split1  = !mm_static1 && mm_one_row && ggml_cpu_mm_split1(src0->type);

        if (mm_static1 || mm_split1) {
            int64_t src0_start = ((int64_t) ith       * ne01) / nth;
            int64_t src0_end   = ((int64_t) (ith + 1) * ne01) / nth;

            src0_start = (src0_start % NB_COLS) ? src0_start + NB_COLS - (src0_start % NB_COLS) : src0_start;
            src0_end   = (src0_end   % NB_COLS) ? src0_end   + NB_COLS - (src0_end   % NB_COLS) : src0_end;
            src0_end   = MIN(src0_end, ne01);
            if (mm_split1 && ith == 0) { ggml_cpu_mm_split1_count(0); }
#ifdef GGML_BANK144_SPLIT1_FAULT
            if (mm_split1 && src0_end == ne01 && nth > 1) { src0_end -= NB_COLS; }   // deliberately broken build: the last column block is dropped
#endif

            ggml_barrier(params->threadpool);

            if (src0_start < src0_end) {
                forward_mul_mat_one_chunk(params, dst, src0_start, src0_end, 0, ne11);
            }
            return;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        // chunks per thread (4 upstream; GGML_CPU_MM_CHUNKS retunes the granularity).
        // This only changes how the work-stealing loop below cuts src0 into chunks;
        // every chunk is still a whole set of output rows computed by one thread with
        // the same dot products in the same order, so the result does not depend on it.
        const int64_t nr0 = nr0_static;

        int     nth_scaled  = nth * ggml_tail_mm_chunks();
        int64_t chunk_size0 = (nr0 + nth_scaled - 1) / nth_scaled;
        // Job 127 (GGML_CPU_MM_CHUNK_COLS, default 16; 0 restores the line above): at batched
        // decode (32 to 128 activation rows) cut src0 into chunks of a fixed number of output
        // columns instead of nth x GGML_CPU_MM_CHUNKS chunks. Production chunking left the ten
        // X925 cores 77 to 84 percent busy at 64 rows (jobs 127b and 127c: 40 chunks of about
        // 300 columns finish unevenly); 16-column chunks keep them 96 percent busy. Identical by
        // the argument above: chunking only changes which thread computes whole output rows.
        const int64_t chunk_cols = ggml_mm_chunk_cols();
        if (chunk_cols > 0 && ne11 >= 32 && ne11 <= 128 && nr0 >= chunk_cols) {
            chunk_size0 = chunk_cols;
        }
        int64_t nchunk0     = (nr0 + chunk_size0 - 1) / chunk_size0;

        // src1 is chunked only by full planes.
        // When we flatten we need to address dimensions not multiple of the q8 INTER_SIZE
        // to route them thorugh GEMV.
        // nchunk1 = ne12 also avoids messing the chunking for models with no 3d tensors
        // to avoid affecting their performance
        int64_t nchunk1 = ne12;

        // Ensure minimum chunk size to avoid alignment issues with high thread counts
        // Minimum chunk size should be at least NB_COLS to prevent overlapping chunks after alignment
        const int64_t min_chunk_size = NB_COLS;
        if (nchunk0 > 0 && (nr0 / nchunk0) < min_chunk_size && nr0 >= min_chunk_size) {
            nchunk0 = (nr0 + min_chunk_size - 1) / min_chunk_size;
        }

        int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        // Only increase nchunk0 to nth if it won't make chunks too small
        if (nth == 1 || ((nchunk0 < nth || disable_chunking) && (nr0 + nth - 1) / nth >= min_chunk_size)) {
            nchunk0 = nth;
            dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        }

        // Ensure nchunk doesn't exceed the number of rows divided by minimum chunk size
        // This prevents creating too many tiny chunks that could overlap after alignment
        const int64_t max_nchunk = (nr0 + min_chunk_size - 1) / min_chunk_size;
        nchunk0                  = MIN(nchunk0, max_nchunk);

        if (ith == 0) {
            // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
            ggml_threadpool_chunk_set(params->threadpool, params->wslot, nth);
        }

        ggml_barrier(params->threadpool);

        // The first chunk comes from our thread_id, the rest will get auto-assigned.
        const bool guided = ggml_cpu_mm_guided_for(nr0, nth);   // job 138e: with GGML_CPU_MM_GUIDED_COLS, only when columns per thread allow
        if (guided && nchunk1 == 1) {
            thread_local std::vector<int64_t> gb;
            gb.clear(); gb.push_back(0);
            while (gb.back() < nr0) { gb.push_back(MIN(nr0, gb.back() + ggml_mm_guided_size(nr0 - gb.back(), nth, NB_COLS))); }
            const int64_t ng = (int64_t) gb.size() - 1;
            for (int64_t c = ith; c < ng; c = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1)) {
#ifdef GGML_BANK129_FAULT
                if (c == ng - 1) { continue; }   // deliberately broken build: drop the last chunk
#endif
                forward_mul_mat_one_chunk(params, dst, gb[c], MIN(gb[c + 1], ne01), 0, ne11);
            }
            return;
        }

        int current_chunk = ith;
#ifdef GGML_BANK138E_GCOLS_FAULT
        // deliberately broken build: when the threshold (not the switch) sends the op here, thread 0 skips its first chunk
        if (ith == 0 && ggml_cpu_mm_guided() && !guided && nchunk1 == 1) { current_chunk = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1); }
#endif

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            int64_t src0_start = dr0 * ith0;
            int64_t src0_end   = MIN(src0_start + dr0, nr0);
#if defined(GGML_J127_FAULT)
            if (chunk_cols > 0 && ne11 >= 32 && ne11 <= 128 && src0_end == nr0 && src0_end - src0_start > NB_COLS) {
                src0_end -= NB_COLS;   // DELIBERATELY BROKEN BUILD: the last chunk drops its last column block
            }
#endif

            // full-plane range for src1
            int64_t src1_start = ith1 * ne11;
            int64_t src1_end = (ith1 + 1) * ne11;

            // Align boundaries to NB_COLS - round up to ensure all data is included
            // The chunk size limiting above ensures chunks are large enough to prevent overlaps
            src0_start = (src0_start % NB_COLS) ? src0_start + NB_COLS - (src0_start % NB_COLS) : src0_start;
            src0_end   = (src0_end % NB_COLS) ? src0_end + NB_COLS - (src0_end % NB_COLS) : src0_end;
            src0_end   = MIN(src0_end, ne01);

            // Make sure current plane is the last one before exiting
            if (src0_start >= src0_end) {
                current_chunk = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1);
                continue;
            }

            forward_mul_mat_one_chunk(params, dst, src0_start, src0_end, src1_start, src1_end);

            current_chunk = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1);
        }
    }

    // The activation panel the 4-row gemm wants is assembled from four already quantised rows,
    // which is only wired up for q8_K activations with an interleave of 4 or 8. Every other
    // parameter type keeps the one gemv per row MUL_MAT_ID path untouched: the q8_0 family
    // repack kernels are not bit-exact against the un-repacked reference to begin with, so a
    // change there could not be gated the way this one is.
    static constexpr bool has_interleave =
        PARAM_TYPE == GGML_TYPE_Q8_K && (INTER_SIZE == 4 || INTER_SIZE == 8);

    // Whether the 4-row gemm this op would run is BIT-IDENTICAL to the per-row gemv it
    // replaces. Stock llama.cpp runs MUL_MAT_ID one gemv per row, so this, and not the
    // existence of the batched path, is what decides whether a batched arm can carry an
    // identity claim. See ggml/src/ggml-cpu/mmid-gemm.h.
    //
    //   TQ2_0: exact, and exact against the un-repacked reference too; held there by
    //          tests/test-repack-mul-mat-id.cpp.
    //   Q4_K at interleave 8 on aarch64+NEON: exact through the gemv-order kernel below,
    //          which is not the kernel the dense MUL_MAT path uses; held by
    //          tests/test-repack-q4_K-mmid-order.cpp.
    //   Q6_K at interleave 8 on aarch64+NEON: exact with NO new kernel, because the
    //          question does not arise there. Both ggml_gemv_q6_K_8x8_q8_K and
    //          ggml_gemm_q6_K_8x8_q8_K accumulate a whole superblock in int32, take the
    //          mins off in int32, and convert to float exactly once per superblock, so
    //          there is no per-sub-block fold to disagree about. Measured as well as read:
    //          tests/test-mmid-gemm-switch.cpp runs Q6_K through the real op in all three
    //          settings at three thread counts and the batched arm moves nothing.
    //   Q5_K: NOT exact. Its gemm folds once per superblock while its gemv folds per
    //          sub-block, the Q4_K shape exactly, and no gemv-order kernel was written for
    //          it, so it stays on the gemv. The same test carries the measurement.
    //   Q2_K, and Q4_K off aarch64: not checked, so not claimed.
    static constexpr bool mmid_gemm_exact =
        has_interleave &&
        (std::is_same<BLOC_TYPE, block_tq2_0>::value
#if defined(__aarch64__) && defined(__ARM_NEON)
         || (std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 8)
         || (std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 8)
#endif
        );

    // The 4-row gemm for this op. Identical to gemm<> except on Q4_K at interleave 8, where
    // the gemv-order kernel is taken unless the fast path was asked for explicitly.
    // job 131q: Q5_K at interleave 8 has a gemv-order kernel too, switchable at run time
    static constexpr bool mmid_q5k_gemvorder = K131Q5_ON && has_interleave &&
        std::is_same<BLOC_TYPE, block_q5_K>::value && INTER_SIZE == 8 && NB_COLS == 8;

    static void gemm_mmid(int mode, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
#if K131Q5_ON
        if constexpr (mmid_q5k_gemvorder) {
            if (mode != GGML_MMID_GEMM_FAST) {
#if defined(GGML_Q5G_FAULT)   // integration: the deliberately broken build only, kern-fmt's own fault flag
                k131_q5g2_f(n, s, bs, vx, vy, nr, nc, K131Q5_F_NIB);
#else
                k131_q5g2(n, s, bs, vx, vy, nr, nc);   // q5g2: q5g with the bookkeeping hoisted (job 131q)
#endif
                if (q5k_trace.load(std::memory_order_relaxed)) q5k_n_calls.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
        if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 8 && NB_COLS == 8 &&
                      PARAM_TYPE == GGML_TYPE_Q8_K) {
            if (mode != GGML_MMID_GEMM_FAST) {
#if KQ4_ON
                if (c1_flags() & C1_KQ4) {
                    kq4_gemm_q4_K_gemvorder(n, s, bs, vx, vy, nr, nc);
                    if (c1_trace.load(std::memory_order_relaxed)) c1_n_kq4.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
#endif
                ggml_gemm_q4_K_8x8_q8_K_gemvorder(n, s, bs, vx, vy, nr, nc);
                return;
            }
        }
#endif
        UNUSED(mode);
        gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(n, s, bs, vx, vy, nr, nc);
    }

    // prefetch study (optplat campaign 1, agent prefetch): run the 4-row gemm in column chunks and
    // software prefetch the weight stream a fixed distance ahead of the chunk being computed. Column
    // chunks are multiples of the 8-column interleave, so every output column is the same kernel over
    // the whole of ne00 in the same block order: the bytes written do not change.
    // Measured on the op microbenchmark (Qwen3-MoE FFN, 128 experts, pp128, 5 threads on GB10 X925 cores): 8 columns
    // per chunk, 32 KiB ahead, into L2. 16 to 64 KiB all gave 1.1x to 1.2x; 128 KiB and above, or 16-column
    // chunks, lost most of it.
    struct pf_cfg { int cols; long dist; int op; };
    static pf_cfg pf_get() { return pf_cfg { 8, 32768, 2 }; }
    // Prefetch nbytes from base + off, clipped to end (the end of src0's data, so it can run into the next
    // expert of the same tensor but never past the tensor). Offsets are compared as integers so no
    // out-of-range pointer is ever formed; PRFM does not fault in any case.
    static inline void pf_range(const char * base, size_t off, const char * end, size_t nbytes, int op) {
        const uintptr_t b = (uintptr_t) base, e = (uintptr_t) end;
        if (b >= e || off >= e - b) { return; }
        if (nbytes > e - b - off) { nbytes = (size_t) (e - b - off); }
        const char * const p = base + off;
        for (size_t o = 0; o < nbytes; o += 64) {
#if defined(__aarch64__)
            switch (op) {
                case 0:  __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(p + o)); break;
                case 1:  __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(p + o)); break;
                case 2:  __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p + o)); break;
                default: __asm__ volatile("prfm pldl2strm, [%0]" :: "r"(p + o)); break;
            }
#else
            __builtin_prefetch(p + o, 0, 3);
#endif
        }
    }
    static void pf_gemm(int mode, int n, float * s, int64_t ncols, const char * w, size_t nb01,
                        const void * panel, int64_t ncols_total, const char * w_end) {
        const pf_cfg c = pf_get();
        if (!(c1_flags() & C1_PF) || c.cols <= 0 || c.cols % 8 != 0 || ncols % 8 != 0) {
            gemm_mmid(mode, n, s, ncols, w, panel, 4, (int) ncols);
            return;
        }
        GGML_UNUSED(ncols_total);
        const size_t step = (size_t) c.cols * nb01;
        for (int64_t c0 = 0; c0 < ncols; c0 += c.cols) {
            const int64_t cn = MIN((int64_t) c.cols, ncols - c0);
            pf_range(w, (size_t) (c0 * nb01 + c.dist), w_end, step, c.op);
            gemm_mmid(mode, n, s + c0, ncols, w + c0 * nb01, panel, 4, (int) cn);
        }
    }

    // optplat stack (round 2): r1_group_1's expert-major item with r1_prefetch_2's column-chunked prefetch on
    // every panel pass. Measured on the op microbenchmark against r1_prefetch_2 alone (5 runs, noisy host): prefetching on
    // every pass about 1.06x to 1.11x; prefetching only the first pass over an expert lost (0.92x to 1.04x);
    // 16 KiB against 32 KiB per weight type, and prefetching the start of the next claimed expert, were not
    // separable from noise, so one 32 KiB distance and no next-expert prefetch. Every output column is still
    // the same kernel over the whole of ne00 in the same block order, so the bytes are unchanged.
    // Ablation: r1_group_1's gemm_mmid_multi (no prefetch) or r1_prefetch_2 alone.
    static void pf_gemm_n(int mode, int n, float * s, int64_t ncols, const char * w, size_t nb01,
                          const void * panel, int nr, const char * w_end) {
        const pf_cfg c = pf_get();
        if (!(c1_flags() & C1_PF) || ncols % 8 != 0) {
            gemm_mmid(mode, n, s, ncols, w, panel, nr, (int) ncols);
            return;
        }
        const size_t step = (size_t) 8 * nb01;
        for (int64_t c0 = 0; c0 < ncols; c0 += 8) {
            pf_range(w, (size_t) (c0 * nb01 + c.dist), w_end, step, c.op);
            gemm_mmid(mode, n, s + c0, ncols, w + c0 * nb01, panel, nr, 8);
        }
    }

    // np contiguous 4-row panels. Q6_K at interleave 8 takes them in one call, where the r8 kernel runs two
    // panels over each unpacked weight vector; every other type runs one 4-row call per panel, back to back.
    // optplat combine (round 3): Q6_K at interleave 8 goes to r2_kq6_2's row-pair kernel, which computes only
    // the row pairs holding real rows, run in 8-column chunks with r2_stack_1's prefetch ahead of every chunk.
    // Column chunks change only which columns a call covers, not any output's float sequence.
    // Ablation: KQ6_PATH 0 restores r2_stack_1's r8 path.
#ifndef KQ6_PATH
#define KQ6_PATH 1
#endif
#ifndef KQ6_PF
#define KQ6_PF 1
#endif
    static constexpr bool kq6_path = KQ6_PATH && KQ6_ON && std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 8 &&
                                     NB_COLS == 8 && PARAM_TYPE == GGML_TYPE_Q8_K;
    static void gemm_mmid_multi(int mode, int n, float * s, const char * vx, size_t nb01, const void * vy,
                                int np, int64_t nc, const char * w_end, int nrows) {
#if KQ6_ON
        if constexpr (kq6_path) {
          if (c1_flags() & C1_KQ6) {
            if (c1_trace.load(std::memory_order_relaxed)) c1_n_kq6.fetch_add(1, std::memory_order_relaxed);
            const pf_cfg c = pf_get();
            if (!KQ6_PF || !(c1_flags() & C1_PF) || nc % 8 != 0) {
                kq6_gemm(n, s, nc, vx, vy, nrows, (int) nc);
                return;
            }
            const size_t step = (size_t) 8 * nb01;
            for (int64_t c0 = 0; c0 < nc; c0 += 8) {
                pf_range(vx, (size_t) (c0 * nb01 + c.dist), w_end, step, c.op);
                kq6_gemm(n, s + c0, nc, vx + c0 * nb01, vy, nrows, 8);
            }
            return;
          }
        }
#endif
        UNUSED(nrows);
        if constexpr (std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 8) {
            pf_gemm_n(mode, n, s, nc, vx, nb01, vy, 4*np, w_end);
            return;
        }
        const size_t pstride = (size_t) 4*ggml_row_size(PARAM_TYPE, n);
        for (int p = 0; p < np; ++p) {
            pf_gemm_n(mode, n, s + (size_t) 4*p*nc, nc, vx, nb01, (const char *) vy + p*pstride, 4, w_end);
        }
    }

    // Assemble the interleaved activation panel for one group out of already quantised rows.
    // Scales, quants and block sums are copied unchanged and only their position in the
    // buffer changes, so this is exactly the panel ggml_quantize_mat_t would have produced
    // from the same source rows, without quantising anything again.
    // The placement rule is read off ggml_quantize_mat_q8_K_4x4 and _4x8:
    // qs[c*4*BL + r*BL + t] = row r, element c*BL + t, and
    // bsums[(sb/4)*16 + r*4 + (sb%4)] = row r, sub block sb.
    // nrows is the number of real rows, 2, 3 or 4. The slots of rows nrows .. 3 are filled
    // with zeros, which is exactly what ggml_quantize_mat_q8_K_4x4 and _4x8 produce from an
    // all-zero source row: their amax is 0, so they take the "amax ? ... : 0" branch and
    // yield d = 0, zero quants and zero block sums, with no division by zero. A padded row
    // therefore contributes only to its own output row, which the caller discards.
    static void interleave_rows(const char * const rows[4], int64_t nrows, char * panel, int64_t n_per_row) {
        constexpr int64_t BL = INTER_SIZE; // blck_size_interleave

        if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K) {
            const int64_t nb = n_per_row / QK_K;
            auto * y = (block_q8_Kx4 *) panel;
            for (int64_t b = 0; b < nb; b++) {
                for (int64_t r = 0; r < nrows; r++) {
                    const block_q8_K * x = (const block_q8_K *) rows[r] + b;
                    y[b].d[r] = x->d;
                    for (int64_t c = 0; c < QK_K/BL; c++) {
                        memcpy(y[b].qs + c*4*BL + r*BL, x->qs + c*BL, BL);
                    }
                    for (int64_t sb = 0; sb < QK_K/16; sb++) {
                        y[b].bsums[(sb >> 2)*16 + r*4 + (sb & 3)] = x->bsums[sb];
                    }
                }
                for (int64_t r = nrows; r < 4; r++) {
                    y[b].d[r] = 0.0f;
                    for (int64_t c = 0; c < QK_K/BL; c++) {
                        memset(y[b].qs + c*4*BL + r*BL, 0, BL);
                    }
                    for (int64_t sb = 0; sb < QK_K/16; sb++) {
                        y[b].bsums[(sb >> 2)*16 + r*4 + (sb & 3)] = 0;
                    }
                }
            }
        } else {
            GGML_ABORT("no activation interleave for this parameter type");
        }
    }

    // MUL_MAT_ID over a repacked src0. Each activation row is quantised exactly once, as
    // before. The rows routed to one expert are then taken four at a time through the same
    // 4-row gemm that forward_mul_mat uses, with the panel assembled by permuting those four
    // quantised rows in per-thread scratch. A remainder of 2 or 3 rows is zero padded to a
    // full group and takes the same gemm, so it costs one pass over the expert weights
    // rather than two or three; the padded output rows are discarded. A remainder of 1 row
    // goes through gemv, the original path unchanged, so a batch of one cannot regress.
    // There is no extra barrier.
    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        // we don't support permuted src0 or src1
        GGML_ASSERT(nb00 == ggml_type_size(src0->type));
        GGML_ASSERT(nb10 == ggml_type_size(src1->type));

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3  == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        // row groups
        const int n_ids = ids->ne[0]; // n_expert_used
        const int n_as  = ne02;       // n_expert

        const size_t nbw1 = ggml_row_size(PARAM_TYPE, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        struct mmid_row_mapping {
            int32_t i1;
            int32_t i2;
        };

        auto * wdata          = (char *)params->wdata;
        auto * wdata_src1_end = (char *)wdata + GGML_PAD(nbw3, sizeof(int64_t));

        // total of [n_as][ne12 + 1] elements of type mmid_row_mapping (2*int32_t = int64_t)
        auto * matrix_row_counts = (int64_t *) (wdata_src1_end);                                        // [n_as]
        struct mmid_row_mapping * matrix_rows = (struct mmid_row_mapping *) (matrix_row_counts + n_as); // [n_as][ne12]

        size_t woff = (size_t) (wdata_src1_end - wdata) + sizeof(int64_t)*(size_t) n_as*(ne12 + 1);

        // The op's own work-stealing counter. It is NOT the threadpool's shared current_chunk;
        // see the work partition comment below for why that distinction is the whole safety
        // argument. int64_t so the chunk index cannot wrap, on its own cache line.
        woff = GGML_PAD(woff, MMID_STEAL_ALIGN);
        auto * const steal_ctr = (std::atomic<int64_t> *) (wdata + woff);
        woff += MMID_STEAL_ALIGN;

        // per thread scratch: the interleaved panel of one group, and the gemm output tile
        woff = GGML_PAD(woff, 64);
        // (optplat group: GRP_PMAX panels and 4*GRP_PMAX tile rows per thread, as work_size() reserves)
        const int64_t pmax = c1_pmax();
        char * const panel = wdata + woff + (size_t) ith*4*pmax*nbw1;
        woff += (size_t) nth*4*pmax*nbw1;

        woff = GGML_PAD(woff, 64);
        float * const dst_tile = (float *) (wdata + woff) + (size_t) ith*4*pmax*ne01;
        woff += (size_t) nth*4*pmax*ne01*sizeof(float);

#if K131_ON
        const bool k131_mxd_on = k131_is_mx && (fmt131_flags() & 1);
        k131_pp *  k131_panel = nullptr;
        k131_dec * k131_decb  = nullptr;
        if constexpr (k131_is_mx) {
            woff = GGML_PAD(woff, 64);
            char * const mine = wdata + woff + (size_t) ith*k131_mx_scratch(ne10);
            k131_panel = (k131_pp *) mine;
            k131_decb  = (k131_dec *) (mine + GGML_PAD((size_t) ((K131_MXG + 1) / 2) * (ne10 / 32) * sizeof(k131_pp), 64));
            woff += (size_t) nth*k131_mx_scratch(ne10);
        }
#else
        const bool k131_mxd_on = false;
#endif

        GGML_ASSERT(params->wsize >= woff);

        // job 198: per-op audit (thread 0) and this worker's local counters, added once after the op
        const bool j198 = j198_on();
        const int  j198_c = ids->ne[1] == 1 ? 0 : (params->spec_verify && ids->ne[1] <= GGML_J218_VMAX ? 1 : 2);
        const int64_t j198_bpr = ne00 / ggml_blck_size(src0->type);   // weight blocks per output column
        long long j198_blk = 0, j198_nmxd = 0, j198_ngemm = 0, j198_ngemv = 0, j198_pns = 0;

        // src1: float32 => param type.
        //
        // The rows live along both i11 and i12, and build_moe_ffn reshapes the activation to
        // [n_embd, 1, n_tokens], so the gate and up expert matmuls arrive with ne11 == 1 and
        // every token along ne12. Splitting on i11 alone therefore gave the whole plane to
        // thread 0 while the rest of the pool waited in the barrier below. Flatten the row
        // index over (i11, i12) and deal the rows out round robin instead.
        //
        // This is bit-identical by construction: the same set of (i11, i12) rows is still
        // quantised exactly once each, by the same from_float call, reading the same source
        // address and writing the same destination address. Only which thread performs a
        // given row changes, and the ggml_barrier below orders every write before any read.
        const int64_t nrow1 = ne11*ne12;

        for (int64_t ir = ith; ir < nrow1; ir += nth) {
            const int64_t i11 = ir % ne11;
            const int64_t i12 = ir / ne11;

            from_float((float *)((char *) src1->data + i12 * nb12 + i11 * nb11),
                       (void *)               (wdata + i12 * nbw2 + i11 * nbw1),
                       ne10);
        }

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * ne12 + (i1)]

        if (ith == 0) {
            // initialize matrix_row_counts
            memset(matrix_row_counts, 0, n_as * sizeof(int64_t));

            // group rows by src0 matrix
            for (int32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                for (int32_t id = 0; id < n_ids; ++id) {
                    const int32_t i02 =
                        *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);

                    GGML_ASSERT(i02 >= 0 && i02 < n_as);

                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = { id, iid1 };
                    matrix_row_counts[i02] += 1;
                }
            }

            // Reset the work-stealing counter for THIS op, in the same pre-pass and under the
            // same single-writer guard as matrix_row_counts, so the barrier below publishes
            // both. nth rather than 0 because chunks 0 .. nth-1 are pre-assigned to threads
            // 0 .. nth-1 below, exactly as forward_mul_mat does with the threadpool counter.
            steal_ctr->store(nth, std::memory_order_relaxed);
        }

        ggml_barrier(params->threadpool);

        // ------------------------------------------------------------------- work partition
        //
        // Two ways to deal this op out over the pool, picked per op from the row count.
        //
        // COLUMNS, the original split. Every thread walks every expert and every group, over
        // its own slice of the src0 columns. The row work is shared evenly, but the slice is
        // rounded to NB_COLS so slices differ by up to NB_COLS - 1 columns, and, the larger
        // cost, the activation panel of a group is interleaved independently by every thread.
        // That is nth times the work of one panel and it does not shrink with the slice.
        //
        // ROWS. Each thread takes a disjoint subset of the (expert, group) work items and
        // runs each over the FULL column range. The gemm and gemv work per thread is the same
        // total divided the other way round, the panel of a group is interleaved once instead
        // of nth times, and there is no NB_COLS rounding left to be uneven about.
        //
        // Rows are used when there are at least nth work items, so that every thread has one.
        // Below that the column split is kept, which is what npl 1 decode needs: one token
        // routed to 8 experts is 8 single row items, and dealing those out by rows would idle
        // two of ten threads and hand the other eight a full width gemv each.
        //
        // Both are pure work assignments. Either way an output row is computed by exactly one
        // thread, by the same kernel, from the same inputs, and the dst rows of distinct work
        // items are disjoint, so the bytes written are the same under both and at every thread
        // count. Neither changes an accumulation order: the kernels reduce over ne00, and
        // ncols only selects which output columns a call produces.
        //
        // The ROWS deal is DYNAMIC. The item list is the same as before, but a thread claims
        // a chunk of it at a time from an atomic counter instead of owning a fixed interval.
        // The reason is measured, not aesthetic: on the ten GB10 big cores the pool straddles
        // two L3 domains, five cores on 8 MB and five on 16 MB, and five threads run the same
        // expert GEMM about 1.2x slower than the other five. An equal deal (1.03 max over
        // mean by item count in the v6 profile) therefore still ends with five threads waiting
        // 15 to 22 ms on a 77 ms step. Stealing lets the fast five simply take more items.
        //
        // WHICH thread runs an item is now nondeterministic. WHAT is computed is not: the
        // paragraph above does not depend on the assignment, so the output bytes are fixed.

        // How one expert's rows decompose into work items, exactly as the loop below spends
        // them: full 4-row gemm groups, then at most one padded group carrying a remainder of
        // 2 or 3 rows, then a gemv each for whatever is left, which here is 0 or 1 row. This
        // is the v4 dispatch, not the 2-row gemm2 dispatch it replaced: gemm2 is compiled but
        // never called, so no work item can be one.
        //
        // Written once, because the running item index, the expert level skip and the per
        // item steps below are only consistent while all three agree on what an item is.
        //
        // There are no cost weights any more. A full group is 4 gemm rows and the measured
        // per row costs are 0.44 us (gemm) against 1.65 us (gemv), so a group and a gemv are
        // within 7 percent of each other and counting items IS the weighting. Anything the
        // weights used to buy is now bought better by the counter, which balances against
        // what the cores actually do rather than against a cost model.
        // WHETHER the rows of an expert are batched at all. Read once here, from the same
        // process-wide cached environment on every thread, so the item list below is the
        // same list on every thread. See ggml/src/ggml-cpu/mmid-gemm.h.
        //
        //   off   never batch: one gemv per row, which is stock's dispatch for this op.
        //   safe  batch only where the gemm is bit-identical to that gemv (the default).
        //   on    batch wherever the path is eligible, fastest kernel, NOT identical on the
        //         K-quants. Kept so the cost of identity is measurable in one binary.
        const int  mmid_mode = ggml_cpu_mmid_gemm_mode();
        const bool use_gemm  = has_interleave &&
                               (mmid_mode == GGML_MMID_GEMM_FAST ||
                                (mmid_mode == GGML_MMID_GEMM_SAFE && mmid_gemm_exact) ||
                                (mmid_mode == GGML_MMID_GEMM_SAFE && mmid_q5k_gemvorder && q5k_gemvorder_on()));

        // job 198: the per-op audit, after the barrier that publishes matrix_row_counts
        if (j198 && ith == 0) {
            j198_class & k = j198_stats[j198_c];
            long long ne = 0, nr = 0;
            for (int a = 0; a < n_as; ++a) {
                const int64_t r = matrix_row_counts[a]; if (r == 0) continue;
                ne++; nr += r; k.hist[r <= 8 ? r - 1 : (r <= 32 ? 8 : 9)].fetch_add(1, std::memory_order_relaxed);
            }
            k.ops.fetch_add(1, std::memory_order_relaxed); k.experts.fetch_add(ne, std::memory_order_relaxed); k.rows.fetch_add(nr, std::memory_order_relaxed);
            k.bytes_unique.fetch_add(ne * (long long) nb02, std::memory_order_relaxed); k.bytes_perrow.fetch_add(nr * (long long) nb02, std::memory_order_relaxed);
            k.blk_unique.fetch_add(ne * (long long) ne01 * j198_bpr, std::memory_order_relaxed);
        }
        bool grp_em = false;   // optplat group: one work item per expert, all its panels in one gemm call
        auto expert_items = [use_gemm, k131_mxd_on, &grp_em](int64_t rows) -> int64_t {
            if (grp_em) {
                return (rows + 4*GRP_PMAX - 1) / (4*GRP_PMAX);   // one item per 32-row block
            }
            if (k131_mxd_on && rows >= 2) {
                // job 131f: an expert's rows go to mxd in ceil(rows / K131_MXG) near-equal groups
                return (rows + K131_MXG - 1) / K131_MXG;
            }
            if (use_gemm) {
                const int64_t rem = rows % 4;
                return rows/4 + (rem >= 2 ? 1 : rem);
            }
            return rows;
        };

        int64_t n_items = 0;
        for (int cur_a = 0; cur_a < n_as; ++cur_a) {
            n_items += expert_items(matrix_row_counts[cur_a]);
        }

        bool split_rows = n_items >= nth;
        // Job 134 (GGML_CPU_MMID_COLSTEAL_ROWS, default off): at a few items per thread (decode at about
        // 4 users: 25 to 32 one-row items over 10 threads) the row split ends every op with a tail of
        // about one full-width GEMV. Deal (expert, column chunk) pairs instead, exactly as COLSTEAL does
        // below nth items. Each output column is the same kernel over the whole of ne00 from the same
        // inputs; only which thread and which call changes.
        const bool colsteal_rows = split_rows && nth > 1 && n_items < 4 * (int64_t) nth &&
                                   ggml_cpu_mmid_colsteal() && ggml_cpu_mmid_colsteal_rows();
        if (colsteal_rows) {
            split_rows = false;
        }
        // optplat group: decided after the deal above, from the same counts, so the choice of deal is unchanged
        // Harvest review: taken only if the grouped list still gives every thread an item, otherwise (a few
        // experts with many rows each on many threads) the 4-row list is kept. Same counts on every thread, so
        // every thread takes the same decision.
        if (split_rows && has_interleave && use_gemm && !k131_mxd_on && (c1_flags() & C1_GROUP)) {
            const int64_t n_items_4row = n_items;
            grp_em = true;
            n_items = 0;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                n_items += expert_items(matrix_row_counts[cur_a]);
            }
            if (n_items < nth) {
                grp_em  = false;
                n_items = n_items_4row;
            }
        }
        // kq6 at run time: Q6_K at interleave 8 with the row-pair kernel switched on (it takes one-row experts too)
        const bool kq6_rt = kq6_path && (c1_flags() & C1_KQ6) != 0;

        // the src0 column range does not depend on the expert, so split it once
        int64_t src0_cur_start = split_rows ? 0    : (ith * ne01) / nth;
        int64_t src0_cur_end   = split_rows ? ne01 : ((ith + 1) * ne01) / nth;

        if (!split_rows) {
            // Align boundaries to NB_COLS - round up to ensure all data is included
            src0_cur_start = (src0_cur_start % NB_COLS) ? src0_cur_start + NB_COLS - (src0_cur_start % NB_COLS) : src0_cur_start;
            src0_cur_end   = (src0_cur_end   % NB_COLS) ? src0_cur_end   + NB_COLS - (src0_cur_end   % NB_COLS) : src0_cur_end;
            if (src0_cur_end > ne01) {
                src0_cur_end = ne01;
            }
        }

        // Job 131 (GGML_CPU_MMID_COLSTEAL, default on): with fewer work items than threads (decode at
        // 1 to 4 users) the static column split above gives each thread a fixed NB_COLS-rounded slice
        // of every expert, which is up to NB_COLS columns uneven and ignores that five of the ten cores
        // run slower. Instead the (active expert, column chunk) pairs, about four per thread, are dealt
        // out from the op's own counter. Every output column is still computed by the same kernel over
        // the whole of ne00 from the same inputs; only which thread, and in which call, changes.
        // job 144 (GGML_CPU_MM_SPLIT1): for the named types, the static per-expert slice above instead of the counter
        const bool mmid_split1 = !split_rows && nth > 1 && ggml_cpu_mm_split1(src0->type);
        const bool col_steal = !split_rows && nth > 1 && ggml_cpu_mmid_colsteal() && !mmid_split1;
        if (mmid_split1 && ith == 0) { ggml_cpu_mm_split1_count(1); }
#ifdef GGML_BANK144_SPLIT1_FAULT
        if (mmid_split1 && src0_cur_end == ne01 && src0_cur_end - src0_cur_start > NB_COLS) { src0_cur_end -= NB_COLS; }   // deliberately broken build
#endif

        if (!col_steal && src0_cur_start >= src0_cur_end) {
            return;
        }

        int64_t ncols = src0_cur_end - src0_cur_start;
        int only_a = -1;   // col_steal: run only this expert

        // ------------------------------------------------------- the work-stealing counter
        //
        // Items are numbered 0 .. n_items-1 in the order the expert loop below reaches them.
        // Every thread derives that numbering from the same matrix_row_counts, so the LIST is
        // identical on every thread; only the claims differ. A claim is a chunk of CHUNK
        // consecutive item indices, and chunk index c covers [c*chunk, (c+1)*chunk).
        //
        // WHY THE COUNTER LIVES IN wdata AND NOT IN THE THREADPOOL.
        //
        // forward_mul_mat uses the threadpool's single shared current_chunk and primes it with
        // ggml_threadpool_chunk_set before the barrier it already has. That is correct only
        // because ggml_graph_compute_thread puts a pool-wide ggml_barrier after every node, so
        // no thread can still be draining the previous op's chunk loop when the next op primes
        // the field. The earlier fuse work removed that separation and this is exactly what
        // broke: a shared counter primed while other threads were still fetch_adding it on the
        // previous op corrupted decode. A single field shared by every op in the graph has a
        // lifetime longer than any one op, and priming it early is a claim about ops the op
        // cannot see.
        //
        // This counter's lifetime is exactly matrix_row_counts' lifetime. It is written once,
        // by the pre-pass thread, inside the same ith == 0 block, and read only between this
        // op's barrier and this op's return. Anything that would let a late thread see a
        // clobbered counter would already let it see clobbered row counts, so the counter adds
        // no constraint that MUL_MAT_ID did not already impose. Nothing outside this op can
        // touch it, so it also does not serialise this op against an unrelated MUL_MAT the way
        // the shared field would. This is the same shape as upstream's own non-repack
        // ggml_compute_forward_mul_mat_id, which keeps its per-expert atomic_current_chunk
        // array in wdata for the same reason.
        //
        // NO SECOND BARRIER. The op already has one barrier and it is already in the right
        // place: after the single-threaded pre-pass and before any thread looks at the row
        // counts. The store above sits inside that pre-pass, so the barrier publishes the
        // counter for free. ggml_barrier's enter and exit are seq_cst fences, so thread 0's
        // relaxed store is ordered before every other thread's first fetch_add.
        //
        // CHUNK SIZE. Aim at about 4 claims per thread, as forward_mul_mat does, clamped to
        // 8 so the tail cannot be lumpy and to 1 so it is always legal. At npl 64 that is
        // around 180 items over 10 threads, chunk 4, about 45 fetch_adds per op.
        const int64_t chunk = grp_em ? 1 : split_rows
            ? MAX((int64_t) 1, MIN((int64_t) 8, n_items / (4*(int64_t) nth)))
            : 1;

        // The first claim is our own thread index, which is why the counter starts at nth:
        // chunks 0 .. nth-1 are spoken for without anybody touching the counter.
        int64_t claim_lo = split_rows ? (int64_t) ith * chunk : 0;
        int64_t claim_hi = claim_lo + chunk;

        // Is item idx ours? Claim forward until the window covers idx, then answer. A thread's
        // own fetch_add results strictly increase and idx only ever moves forward, so each
        // item is tested against exactly one window and no item is tested twice.
        //
        // EXACTLY ONCE. Chunk indices partition the item list, and each index is held by one
        // thread: 0 .. nth-1 by construction, the rest because each fetch_add returns a value
        // no other fetch_add returns. A thread stops only when it holds a window with
        // claim_lo >= n_items, and the counter only ever increases, so every index below that
        // has already been handed out; a thread never abandons a window it has not walked,
        // because the only exit from the expert loop is that same claim_lo >= n_items test.
        // So every item is run, by one thread.
        auto own = [&](int64_t idx) -> bool {
            while (idx >= claim_hi) {
                claim_lo = steal_ctr->fetch_add(1, std::memory_order_relaxed) * chunk;
                claim_hi = claim_lo + chunk;
            }
            return idx >= claim_lo;
        };

        int64_t item = 0;
        const char * const src0_end = (const char *) src0->data + (size_t) n_as*nb02;

        auto run_experts = [&]() {
        // compute each matrix multiplication in sequence
        for (int cur_a = 0; cur_a < n_as; ++cur_a) {
            const int64_t cne1 = matrix_row_counts[cur_a];

            if (cne1 == 0 || (only_a >= 0 && cur_a != only_a)) {
                continue;
            }

            if (split_rows) {
                if (claim_lo >= n_items) {
                    // our window is past the end of the list, so nothing left here is ours
                    break;
                }
                const int64_t k = expert_items(cne1);
                if (item + k <= claim_lo) {
                    // every item of this expert sits below our window, and the window only
                    // ever moves forward, so skip the whole expert without walking it
                    item += k;
                    continue;
                }
            }

            const auto * src0_cur = (const char *) src0->data + cur_a*nb02;

            int64_t ir1 = 0;

#if K131_ON
            if constexpr (k131_is_mx) {
                if (k131_mxd_on && cne1 >= 2) {
                    // job 131f: decode each weight block once per 8 columns and run every row of
                    // the group against it. Each output row is still produced by exactly one
                    // thread with the stock GEMV's per-lane operations in block order, so the
                    // bytes written are the stock bytes (arch/arm/k131.h).
                    const int64_t ng = (cne1 + K131_MXG - 1) / K131_MXG;
                    for (int64_t g = 0; g < ng; ++g) {
                        const bool mine = !split_rows || own(item);
                        item++;
                        if (!mine) {
                            continue;
                        }
                        const int64_t r0 = (g * cne1) / ng, r1 = ((g + 1) * cne1) / ng;
                        const k131_q80 * rows[K131_MXG];
                        float *          outs[K131_MXG];
                        for (int64_t ir = r0; ir < r1; ++ir) {
                            const struct mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, ir);
                            rows[ir - r0] = (const k131_q80 *) (wdata + (rm.i1 % ne11)*nbw1 + (int64_t) rm.i2*nbw2);
                            outs[ir - r0] = (float *) ((char *) dst->data + (rm.i1 * nb1 + (int64_t) rm.i2 * nb2)) + src0_cur_start;
                        }
                        const long long j198_t0 = j198 ? j198_now_ns() : 0;
                        k131_mx_panel(rows, (int) (r1 - r0), (int) (ne00 / 32), k131_panel, K131_FL);
                        if (j198) { j198_pns += j198_now_ns() - j198_t0; j198_blk += (long long) ncols * j198_bpr; j198_nmxd++; }
                        k131_mxd((int) ne00, (int) ncols, src0_cur + src0_cur_start * nb01, k131_panel, (int) (r1 - r0), outs, k131_decb, K131_FL);
                        if (fmt131_trace.load(std::memory_order_relaxed)) {
                            fmt131_n_mxd_items.fetch_add(1, std::memory_order_relaxed);
                            fmt131_n_mxd_rows.fetch_add(r1 - r0, std::memory_order_relaxed);
                        }
                    }
                    ir1 = cne1;
                }
            }
#endif

            if constexpr (has_interleave) {
              if (grp_em) {
                if (cne1 < (kq6_rt ? 1 : 2)) {
                    // one row, one item: the gemv below runs it if it is ours
                    const bool mine = own(item);
                    item++;
                    if (!mine) {
                        continue;
                    }
                } else {
                    // one item per block of up to 4*GRP_PMAX rows
                    for (int64_t g0 = 0; g0 < cne1; g0 += 4*GRP_PMAX) {
                        const bool mine = own(item);
                        item++;
                        if (!mine) {
                            continue;
                        }
                        if (c1_trace.load(std::memory_order_relaxed)) c1_n_items.fetch_add(1, std::memory_order_relaxed);
                        const int64_t nr = MIN(cne1 - g0, 4*GRP_PMAX);
                        const int64_t np = (nr + 3) / 4;
                        for (int64_t p = 0; p < np; ++p) {
                            const int64_t nrp = MIN((int64_t) 4, nr - 4*p);
                            const char * rows[4];
                            for (int64_t ir = 0; ir < nrp; ++ir) {
                                const struct mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, g0 + 4*p + ir);
                                rows[ir] = wdata + (rm.i1 % ne11)*nbw1 + (int64_t) rm.i2*nbw2;
                            }
                            interleave_rows(rows, nrp, panel + (size_t) p*4*nbw1, ne10);
                        }
                        gemm_mmid_multi(mmid_mode, ne00, dst_tile, src0_cur + src0_cur_start * nb01, nb01, panel, (int) np, ncols, src0_end, (int) nr);
                        for (int64_t ir = 0; ir < nr; ++ir) {
                            const struct mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, g0 + ir);
                            memcpy((float *) ((char *) dst->data + (rm.i1 * nb1 + (int64_t) rm.i2 * nb2)) + src0_cur_start,
                                   dst_tile + ir*ncols,
                                   ncols*sizeof(float));
                        }
                    }
                    ir1 = cne1;
                }
              } else if (use_gemm) {
                // gather the group's quantised rows, run one gemm over them and scatter the
                // result: the dst rows of one expert are not contiguous, so the gemm writes
                // a contiguous per-thread tile which is then copied out row by row
                // gather the group's quantised rows, zero pad to four, run one gemm over
                // them and scatter the result: the dst rows of one expert are not
                // contiguous, so the gemm writes a contiguous per-thread tile which is then
                // copied out row by row, padded rows excluded
                auto run_group = [&](int64_t first, int64_t nrows) {
                    const char * rows[4];
                    for (int64_t ir = 0; ir < nrows; ++ir) {
                        const struct mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, first + ir);
                        rows[ir] = wdata + (rm.i1 % ne11)*nbw1 + (int64_t) rm.i2*nbw2;
                    }

                    const long long j198_t0 = j198 ? j198_now_ns() : 0;
                    interleave_rows(rows, nrows, panel, ne10);
                    if (j198) { j198_pns += j198_now_ns() - j198_t0; j198_blk += (long long) ncols * j198_bpr; j198_ngemm++; }

                    pf_gemm(mmid_mode, ne00, dst_tile, ncols, src0_cur + src0_cur_start * nb01, nb01, panel, ncols, src0_end);

                    for (int64_t ir = 0; ir < nrows; ++ir) {
                        const struct mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, first + ir);
                        memcpy((float *) ((char *) dst->data + (rm.i1 * nb1 + (int64_t) rm.i2 * nb2)) + src0_cur_start,
                               dst_tile + ir*ncols,
                               ncols*sizeof(float));
                    }
                };

                // full groups of 4 rows through the gemm
                for (; ir1 + 4 <= cne1; ir1 += 4) {
                    const bool mine = !split_rows || own(item);
                    item++;
                    if (mine) {
                        run_group(ir1, 4);
                    }
                }

                // a remainder of 2 or 3 rows, padded to a full group and through the same
                // gemm, as one more work item. A remainder of 1 is left to gemv: one real row
                // against three padded ones is three quarters wasted gemm, and it is the
                // batch-of-one case, which must not regress.
                //
                // It is ONE item because it is one call, which is what expert_items above
                // counts it as.
                if (cne1 - ir1 >= 2) {
                    const bool mine = !split_rows || own(item);
                    item++;
                    if (mine) {
                        run_group(ir1, cne1 - ir1);
                    }
                    ir1 = cne1;
                }
              }
            }

            // whatever is left, one gemv each
            for (; ir1 < cne1; ir1++) {
                const bool mine = grp_em || !split_rows || own(item);
                item += grp_em ? 0 : 1;
                if (!mine) {
                    continue;
                }

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                const int id = row_mapping.i1;  // selected expert index

                const int64_t i11 = id % ne11;
                const int64_t i12 = row_mapping.i2;  // row index in src1

                const int64_t i1 = id;               // selected expert index
                const int64_t i2 = i12;              // row

                const auto * src1_col = (const char *) wdata + (i11 * nbw1 + i12 * nbw2);

                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                    ne00, (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, ne01,
                    src0_cur + src0_cur_start * nb01, src1_col, 1, ncols);
                if (j198) { j198_blk += (long long) ncols * j198_bpr; j198_ngemv++; }
            }
        }
        };

        if (!col_steal) {
            run_experts();
        } else {
            int act[512]; int na = 0;
            for (int a = 0; a < n_as && na < 512; ++a) { if (matrix_row_counts[a] > 0) { act[na++] = a; } }
            GGML_ASSERT(na < 512 || n_as <= 512);
            const int j151 = j151_flags();
            if (na > 0 && (j151 & 1)) {
                // job 151: per-expert chunk counts in proportion to routed rows, heaviest expert first. The order is a
                // strict total order on (rows descending, expert ascending), so every thread builds the same list.
                std::sort(act, act + na, [&](int a, int b) {
                    const int64_t ra = matrix_row_counts[a], rb = matrix_row_counts[b];
                    return ra != rb ? ra > rb : a < b;
                });
                int64_t rtot = 0;
                for (int i = 0; i < na; ++i) { rtot += matrix_row_counts[act[i]]; }
                const int64_t ctot = 4 * (int64_t) nth;   // COLSTEAL's target: about four chunks per thread
                int64_t off[513];
                int64_t wcol[512];
                off[0] = 0;
                for (int i = 0; i < na; ++i) {
                    const int64_t per_e = MAX((int64_t) 1, (ctot * matrix_row_counts[act[i]] + rtot - 1) / rtot);
                    int64_t We = (ne01 + per_e - 1) / per_e;
                    We = ((We + NB_COLS - 1) / NB_COLS) * NB_COLS;
                    wcol[i] = We;
                    off[i + 1] = off[i] + (ne01 + We - 1) / We;
                }
                const int64_t total = off[na];
                if ((j151 & 2) && ith == 0) {
                    j151_n_ops.fetch_add(1, std::memory_order_relaxed);
                    j151_n_chunks.fetch_add(total, std::memory_order_relaxed);
                    if (wcol[0] != wcol[na - 1]) { j151_n_skew.fetch_add(1, std::memory_order_relaxed); }
                }
                for (int64_t c = ith; c < total; c = steal_ctr->fetch_add(1, std::memory_order_relaxed)) {
#ifdef GGML_BANK151_WSTEAL_FAULT
                    if (c == total - 1) { continue; }   // deliberately broken build (job 151): the last chunk dropped
#endif
                    int lo = 0, hi = na - 1;   // the expert whose chunk range holds c: the last i with off[i] <= c
                    while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (off[mid] <= c) { lo = mid; } else { hi = mid - 1; } }
                    const int64_t j = c - off[lo];
                    src0_cur_start = j * wcol[lo];
                    src0_cur_end   = MIN(ne01, (j + 1) * wcol[lo]);
                    ncols = src0_cur_end - src0_cur_start;
                    only_a = act[lo];
                    run_experts();
                }
            } else if (na > 0) {
                const int64_t per = MAX((int64_t) 1, (4 * (int64_t) nth + na - 1) / na);             // chunks per expert
                int64_t W = (ne01 + per - 1) / per;
                W = ((W + NB_COLS - 1) / NB_COLS) * NB_COLS;
                const int64_t nch = (ne01 + W - 1) / W;
                const int64_t total = (int64_t) na * nch;
                for (int64_t c = ith; c < total; c = steal_ctr->fetch_add(1, std::memory_order_relaxed)) {
#ifdef GGML_BANK129_FAULT
                    if (c == total - 1) { continue; }   // deliberately broken build: last chunk dropped
#endif
#ifdef GGML_J134_FAULT
                    if (colsteal_rows && c == total - 1) { continue; }   // deliberately broken build (job 134): last chunk dropped
#endif
                    const int64_t e = c / nch, j = c % nch;
                    src0_cur_start = j * W;
                    src0_cur_end   = MIN(ne01, (j + 1) * W);
                    ncols = src0_cur_end - src0_cur_start;
                    only_a = act[e];
                    run_experts();
                }
            }
        }
        if (j198) {   // job 198: this worker's counts, once per op
            j198_class & k = j198_stats[j198_c];
            k.blk_decoded.fetch_add(j198_blk, std::memory_order_relaxed); k.panel_ns.fetch_add(j198_pns, std::memory_order_relaxed);
            k.calls_mxd.fetch_add(j198_nmxd, std::memory_order_relaxed); k.calls_gemm.fetch_add(j198_ngemm, std::memory_order_relaxed);
            k.calls_gemv.fetch_add(j198_ngemv, std::memory_order_relaxed);
        }
#undef MMID_MATRIX_ROW
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_LOG_DEBUG("%s: repack tensor %s with %s_%dx%d\n", __func__, t->name, ggml_type_name(t->type),
                       (int) NB_COLS, (int) INTER_SIZE);
        return ggml::cpu::repack::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(t, data, data_size);
    }
};

}  // namespace ggml::cpu::repack

// ---------------------------------------------------------------------------------------------
// Job 129: shared-input matmul groups (GGML_CPU_MM_GROUP, default on; =off restores one node per
// slot). Q, K and V read the same activations, and so do gate and up. One node each, every one of
// them quantises the same src1 into wdata, takes an internal barrier, runs its own work-stealing
// chunk loop and ends at a pool barrier, so every member exposes its own tail imbalance twice.
// As a group: the activations are quantised ONCE (by the first member's own quantiser, which is
// the same template, so the same bytes, as every other member's: the key says so), one barrier,
// then ONE work-stealing loop over the concatenation of every member's chunks, and one barrier at
// the end of the slot. Each chunk is the member's own chunk, computed by the member's own
// forward_mul_mat_one_chunk with the member's own geometry, so every output element is the same
// dot product in the same order: which thread and when change, the bytes do not.
extern "C" int ggml_repack_mm_group_key(const struct ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->src[0]->buffer == NULL ||
        op->src[0]->buffer->buft != ggml_backend_cpu_repack_buffer_type() || op->src[0]->extra == NULL) {
        return -1;
    }
    if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
        return -1;
    }
    auto * tr = (ggml::cpu::repack::tensor_traits_base *) op->src[0]->extra;
    return tr->mm_group_key(op);
}

// SWIGLU + the MUL_MAT that reads it, as one slot (GGML_CPU_GLU_QUANT)
extern "C" void ggml_repack_mm_glu_forward(struct ggml_compute_params * params, struct ggml_tensor * glu, struct ggml_tensor * mm) {
    auto * tr = (ggml::cpu::repack::tensor_traits_base *) mm->src[0]->extra;
    tr->mm_glu_forward(params, mm, glu);
}

extern "C" void ggml_repack_mm_group_forward(struct ggml_compute_params * params, struct ggml_tensor ** ops, int n) {
    GGML_ASSERT(n >= 1 && n <= 8);
    ggml::cpu::repack::tensor_traits_base * tr[8];
    int64_t nch[8], dr0[8];
    int64_t total = 0;
    for (int i = 0; i < n; i++) {
        tr[i]  = (ggml::cpu::repack::tensor_traits_base *) ops[i]->src[0]->extra;
        nch[i] = tr[i]->mm_group_nchunk(params, ops[i], dr0[i]);
        total += nch[i];
    }
    // one quantisation of the shared src1, by the first member (the same bytes any member writes)
    tr[0]->mm_group_quant(params, ops[0]);

    const int ith = params->ith;
    const int nth = params->nth;
    if (ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, params->wslot, nth);
    }
    ggml_barrier(params->threadpool);

    int64_t grows = 0;   // job 138e: the group's total columns decide the threshold
    for (int i = 0; i < n; i++) { grows += ggml_nrows(ops[i]->src[0]); }
    const bool gguided = ggml_cpu_mm_guided_for(grows, nth);
    if (gguided) {
        // one guided schedule over the whole pool: sizes from the pool's remaining work, taken from
        // the members in order, so the small chunks come last whichever member they fall in
        struct gch { int m; int64_t s, e; };
        thread_local std::vector<gch> gl;
        gl.clear();
        int64_t rem = 0, nr[8];
        for (int i = 0; i < n; i++) { nr[i] = ggml_nrows(ops[i]->src[0]); rem += nr[i]; }
        int m = 0; int64_t pos = 0;
        while (rem > 0) {
            const int64_t sz   = ggml::cpu::repack::ggml_mm_guided_size(rem, nth, 16);
            const int64_t take = MIN(sz, nr[m] - pos);
            gl.push_back({ m, pos, pos + take });
            pos += take; rem -= take;
            if (pos == nr[m]) { m++; pos = 0; }
        }
        const int64_t ng = (int64_t) gl.size();
        for (int64_t c = ith; c < ng; c = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1)) {
#ifdef GGML_BANK129_FAULT
            if (c == ng - 1) { continue; }   // deliberately broken build: drop the last chunk
#endif
            tr[gl[c].m]->mm_group_range(params, ops[gl[c].m], gl[c].s, gl[c].e);
        }
        return;
    }

    int64_t c0 = ith;
#ifdef GGML_BANK138E_GCOLS_FAULT
    if (ith == 0 && ggml_cpu_mm_guided() && !gguided) { c0 = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1); }   // broken build: thread 0 skips chunk 0
#endif
    for (int64_t c = c0; c < total; c = ggml_threadpool_chunk_add(params->threadpool, params->wslot, 1)) {
        int64_t k = c;
        int     i = 0;
        while (k >= nch[i]) { k -= nch[i]; i++; }
#ifdef GGML_BANK129_FAULT
        if (i == n - 1 && k == 0) { continue; }   // deliberately broken build: drop one chunk of the last member
#endif
        tr[i]->mm_group_chunk(params, ops[i], k, dr0[i]);
    }
}

static const ggml::cpu::tensor_traits * ggml_repack_get_optimal_repack_type(const struct ggml_tensor * cur) {
    // instance for Q4
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 4, 4, GGML_TYPE_Q8_0> q4_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 8, 4, GGML_TYPE_Q8_0> q4_0_4x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 8, 8, GGML_TYPE_Q8_0> q4_0_8x8_q8_0;

    // instance for Q4_K
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 4, 8, GGML_TYPE_Q8_K> q4_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 8, 8, GGML_TYPE_Q8_K> q4_K_8x8_q8_K;

    // instance for Q5_K
    static const ggml::cpu::repack::tensor_traits<block_q5_K, 4, 8, GGML_TYPE_Q8_K> q5_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q5_K, 8, 8, GGML_TYPE_Q8_K> q5_K_8x8_q8_K;

    // instance for Q6_K
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 4, 8, GGML_TYPE_Q8_K> q6_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 8, 8, GGML_TYPE_Q8_K> q6_K_8x8_q8_K;

    // instance for Q2
    static const ggml::cpu::repack::tensor_traits<block_q2_K, 8, 8, GGML_TYPE_Q8_K> q2_K_8x8_q8_K;

    // instance for TQ2_0
    static const ggml::cpu::repack::tensor_traits<block_tq2_0, 4, 8, GGML_TYPE_Q8_K> tq2_0_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_tq2_0, 8, 8, GGML_TYPE_Q8_K> tq2_0_8x8_q8_K;

    // instance for IQ4
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0> iq4_nl_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0> iq4_nl_8x8_q8_0;

    // instance for MXFP4
    static const ggml::cpu::repack::tensor_traits<block_mxfp4, 4, 4, GGML_TYPE_Q8_0> mxfp4_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_mxfp4, 8, 8, GGML_TYPE_Q8_0> mxfp4_8x8_q8_0;

    // instance for Q8_0
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 4, 4, GGML_TYPE_Q8_0> q8_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 8, 4, GGML_TYPE_Q8_0> q8_0_4x8_q8_0;

    // instances for RISC-V
    //
    // These implement outer-product style matrix multiplication kernels with
    // an interleave of 1.
#if defined __riscv_zvfh
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 1, 16, GGML_TYPE_Q8_0> q4_0_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 1, 16, GGML_TYPE_Q8_K> q4_K_16x1_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0> iq4_nl_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 1, 16, GGML_TYPE_Q8_0> q8_0_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q2_K, 1, 16, GGML_TYPE_Q8_K> q2_K_16x1_q8_K;
#endif

    if (cur->type == GGML_TYPE_Q4_0) {
        if (ggml_cpu_has_avx2() || (ggml_cpu_has_sve() && ggml_cpu_has_matmul_int8() && ggml_cpu_get_sve_cnt() == QK8_0)) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_0_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_vxe()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q4_0_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q4_K) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x4_q8_K;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q4_K_16x1_q8_K; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q2_K) {
        if (ggml_cpu_has_avx512()) {
            if (cur->ne[1] % 8 == 0) {
                return &q2_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q2_K_16x1_q8_K; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q5_K) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q5_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q5_K_8x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_Q6_K) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q6_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q6_K_8x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_TQ2_0 && ggml_cpu_tq2_repack()) {   // fork switch A1: GGML_CPU_TQ2_REPACK=on
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &tq2_0_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &tq2_0_8x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_IQ4_NL) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &iq4_nl_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &iq4_nl_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &iq4_nl_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_MXFP4) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &mxfp4_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &mxfp4_4x4_q8_0;
            }
        }
    } else if (cur->type == GGML_TYPE_Q8_0) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q8_0_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    }

    return nullptr;
}

static enum ggml_status ggml_backend_cpu_repack_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    tensor->extra = (void *) const_cast<ggml::cpu::tensor_traits *>(ggml_repack_get_optimal_repack_type(tensor));

    GGML_UNUSED(buffer);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cpu_repack_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                       const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    auto tensor_traits = (ggml::cpu::repack::tensor_traits_base *) tensor->extra;
    auto OK            = tensor_traits->repack(tensor, data, size);

    GGML_ASSERT(OK == 0);
    GGML_UNUSED(buffer);
}

static const char * ggml_backend_cpu_repack_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_REPACK";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_repack_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);

    if (buffer == nullptr) {
        return nullptr;
    }

    buffer->buft              = buft;
    buffer->iface.init_tensor = ggml_backend_cpu_repack_buffer_init_tensor;
    buffer->iface.set_tensor  = ggml_backend_cpu_repack_buffer_set_tensor;
    buffer->iface.get_tensor  = nullptr;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}

static size_t ggml_backend_cpu_repack_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

namespace ggml::cpu::repack {
class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        if (    op->op == GGML_OP_MUL_MAT &&
                op->src[0]->buffer &&
                (ggml_n_dims(op->src[0]) == 2) &&
                op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type() &&
                ggml_repack_get_optimal_repack_type(op->src[0])
                ) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            if (op->src[1]->type == GGML_TYPE_F32) {
                return true;
            }
            //if (op->src[1]->type == GGML_TYPE_Q8_0) {
            //    return true;
            //}
            // may be possible if Q8_0 packed...
        } else if (op->op == GGML_OP_MUL_MAT_ID
                && op->src[0]->buffer
                && (ggml_n_dims(op->src[0]) == 3)
                && op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()
                && ggml_repack_get_optimal_repack_type(op->src[0])
                ) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            if (op->src[1]->type == GGML_TYPE_F32) {
                return true;
            }
            //if (op->src[1]->type == GGML_TYPE_Q8_0) {
            //    return true;
            //}
        }
        return false;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) {
            if (op->src[0]->buffer && op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()) {
                return (ggml::cpu::tensor_traits *) op->src[0]->extra;
            }
        }
        return nullptr;
    }
};
}  // namespace ggml::cpu::repack

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type_repack = {
        /* .iface    = */ {
                           /* .get_name         = */ ggml_backend_cpu_repack_buffer_type_get_name,
                           /* .alloc_buffer     = */ ggml_backend_cpu_repack_buffer_type_alloc_buffer,
                           /* .get_alignment    = */ ggml_backend_cpu_repack_buffer_type_get_alignment,
                           /* .get_max_size     = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size   = */ nullptr,  // defaults to ggml_nbytes
                           /* .is_host          = */ nullptr,
                           },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::repack::extra_buffer_type(),
    };

    return &ggml_backend_cpu_buffer_type_repack;
}

#if defined(GGML_J127C)
// Job 127 byte test entry (for a standalone byte test): t8pdtc on repacked Q4_K blocks vx (nc/8 column
// blocks x n/256 superblocks) and 4x8-interleaved q8_K panels vy (nr rows, a multiple of 8, at most 128),
// with the side table and activation preparation built here exactly as the runtime path builds them.
extern "C" int ggml_j127c_test_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    if (nr % 8 || nr > 128 || nc % 8 || n % QK_K) return -1;
    const int64_t nbk = n / QK_K, nxb = nc / 8, nyb = nr / 8;
    std::vector<j127c_side> side((size_t) (nxb * nbk));
    for (int64_t i = 0; i < nxb * nbk; i++) j127c_build_side((const block_q4_Kx8 *) vx + i, &side[i]);
    std::vector<t_act> ta((size_t) (nyb * nbk));
    const block_q8_Kx4 * q8p = (const block_q8_Kx4 *) vy;
    for (int64_t u = 0; u < nyb * nbk; u++) { const int64_t yi = u / nbk, b = u % nbk; t_prep_act(&q8p[(2 * yi) * nbk + b], &q8p[(2 * yi + 1) * nbk + b], &ta[u]); }
    j127c_gemm(n, s, bs, (const block_q4_Kx8 *) vx, side.data(), q8p, ta.data(), nr, (int) nxb);
    return 0;
}
#endif
