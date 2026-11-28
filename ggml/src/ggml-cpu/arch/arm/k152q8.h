// Job 152 (tier 1, exact; GGML_CPU_MM_Q8TILE=on, default off): Q8_0 x Q8_0 register-tiled kernel for the generic
// ggml_compute_forward_mul_mat chunk, in stock's ggml_vec_dot_q8_0_q8_0 nrc == 2 order.
//
// Hypothesis: DSV4's attn_wo_a ({4096, 1024, 8} Q8_0, 3-D, so not in the repack buffer) runs at prefill on the 2 x 2
// i8mm vec_dot (one call per two weight rows and two tokens, 8 loads and 8 zips per 4 SMMLA). In the J151 trace it
// takes 327 ms per 512-token graph against 119 ms for attn_out (wo_b: the same MACs, repacked GEMM). An 8 x 4 tile
// (8 weight rows, 4 tokens) reuses each zipped operand 2 to 4 times and should close most of that gap.
//
// Identity: stock's nrc == 2 vec_dot computes, for each output (row r, column c), one float accumulator over the
// blocks b = 0 .. nb-1 in order:
//     acc = acc + float(isum(r, c, b)) * (fp32(d_x[r][b]) * fp32(d_y[c][b]))
// with isum the exact int32 dot product of the 32 int8 pairs (SMMLA chain from zero; integer sums are exact), the
// scale product rounded to fp32 first, then a separate multiply and add (vmlaq_f32 compiles to FMUL + FADD, not FMLA:
// checked in stock's disassembly). This kernel evaluates the same expression per output, with the same intrinsics, in
// the same block order; only the grouping of outputs into registers changes. It runs ONLY where stock would run the
// nrc == 2 vec_dot for that chunk (the caller's num_rows_per_vec_dot == 2), and it keeps stock's pairing of columns
// (a pair's second column is the first column's src1 pointer plus src1_col_stride and its output is the first
// column's plus nb1), so even stock's addressing in corner cases is reproduced. Chunks where stock uses nrc == 1
// (odd shapes, one-token decode) are left to stock's own loop.
//
// Ablate: GGML_CPU_MM_Q8TILE unset or off restores stock's loop in the same binary. GGML_CPU_J152_STATS=1 prints, at
// exit, chunks taken by the tile kernel, outputs computed by it, and Q8_0 chunks left to stock's nrc == 1 loop.
// -DGGML_BANK152_FAULT: the first tile's accumulation uses a fused multiply-add (vfmaq_f32): same maths, one rounding
// fewer, so the byte test must catch it.
#pragma once
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>
#include <stdatomic.h>
#define K152_ON 1

static atomic_int  k152_flag = -1;   // bit 0: switch on; bit 1: stats on
static atomic_llong k152_n_fast_chunks, k152_n_fast_outputs, k152_n_nrc1_chunks;
static void k152_report(void) {
    fprintf(stderr, "job152 stats: tile chunks %lld (outputs %lld), Q8_0 chunks left to stock nrc1 %lld\n",
            (long long) atomic_load(&k152_n_fast_chunks), (long long) atomic_load(&k152_n_fast_outputs),
            (long long) atomic_load(&k152_n_nrc1_chunks));
}
static inline int k152_flags(void) {
    int v = atomic_load_explicit(&k152_flag, memory_order_relaxed);
    if (v < 0) {
        const char * e  = getenv("GGML_CPU_MM_Q8TILE");
        const char * st = getenv("GGML_CPU_J152_STATS");
        v = (e && strcmp(e, "on") == 0 ? 1 : 0) | (st && strcmp(st, "1") == 0 ? 2 : 0);
        int expected = -1;
        if (atomic_compare_exchange_strong(&k152_flag, &expected, v) && (v & 2)) { atexit(k152_report); }
        v = atomic_load(&k152_flag);
    }
    return v;
}

// RP row pairs (2 RP weight rows from x, stride bx) x CP column pairs. Column pair p: first column's Q8_0 row at yp[p],
// second at yp[p] + by; outputs for the first column at dp[p][row], for the second at dp[p][ds + row].
static inline __attribute__((always_inline)) void k152_tile(const int RP, const int CP, const int nb,
        const char * x, const size_t bx, const char * const * yp, const size_t by, float * const * dp, const size_t ds) {
    float32x4_t acc[4][2];
    for (int rp = 0; rp < RP; rp++) { for (int cp = 0; cp < CP; cp++) { acc[rp][cp] = vdupq_n_f32(0.0f); } }
    for (int i = 0; i < nb; i++) {
        int8x16_t r[2][4];
        float32x4_t dy[2];
        for (int cp = 0; cp < CP; cp++) {
            const block_q8_0 * y0 = (const block_q8_0 *) yp[cp] + i;
            const block_q8_0 * y1 = (const block_q8_0 *) (yp[cp] + by) + i;
            const int8x16_t y0_l = vld1q_s8(y0->qs), y0_h = vld1q_s8(y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(y1->qs), y1_h = vld1q_s8(y1->qs + 16);
            r[cp][0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            r[cp][1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            r[cp][2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            r[cp][3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            // {d0, d1, d0, d1}: fp16 -> fp32 is exact, so the vector conversion gives stock's scalar values
            float16x4_t hy = vld1_dup_f16((const float16_t *) &y0->d);
            hy = vld1_lane_f16((const float16_t *) &y1->d, hy, 1);
            hy = vld1_lane_f16((const float16_t *) &y1->d, hy, 3);
            dy[cp] = vcvt_f32_f16(hy);
        }
        for (int rp = 0; rp < RP; rp++) {
            const block_q8_0 * x0 = (const block_q8_0 *) (x + (size_t) (2*rp) * bx) + i;
            const block_q8_0 * x1 = (const block_q8_0 *) (x + (size_t) (2*rp + 1) * bx) + i;
            const int8x16_t x0_l = vld1q_s8(x0->qs), x0_h = vld1q_s8(x0->qs + 16);
            const int8x16_t x1_l = vld1q_s8(x1->qs), x1_h = vld1q_s8(x1->qs + 16);
            const int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));
            const int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));
            const int8x16_t l2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));
            const int8x16_t l3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));
            float16x4_t hx = vld1_dup_f16((const float16_t *) &x0->d);   // {a0, a0, a1, a1}
            hx = vld1_lane_f16((const float16_t *) &x1->d, hx, 2);
            hx = vld1_lane_f16((const float16_t *) &x1->d, hx, 3);
            const float32x4_t dx = vcvt_f32_f16(hx);
            for (int cp = 0; cp < CP; cp++) {
                const int32x4_t s = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),
                                        l0, r[cp][0]), l1, r[cp][1]), l2, r[cp][2]), l3, r[cp][3]);
                const float32x4_t scale = vmulq_f32(dx, dy[cp]);   // {a0 d0, a0 d1, a1 d0, a1 d1}: stock's _scale
#ifdef GGML_BANK152_FAULT
                if (rp == 0 && cp == 0) { acc[rp][cp] = vfmaq_f32(acc[rp][cp], vcvtq_f32_s32(s), scale); } else   // deliberately broken build
#endif
                acc[rp][cp] = vmlaq_f32(acc[rp][cp], vcvtq_f32_s32(s), scale);
            }
        }
    }
    // lanes {x0 y0, x0 y1, x1 y0, x1 y1}: stock stores x0 y0, x1 y0 to the first column and x0 y1, x1 y1 to the second
    for (int rp = 0; rp < RP; rp++) {
        for (int cp = 0; cp < CP; cp++) {
            float * d = dp[cp];
            d[2*rp]          = vgetq_lane_f32(acc[rp][cp], 0);
            d[2*rp + 1]      = vgetq_lane_f32(acc[rp][cp], 2);
            d[ds + 2*rp]     = vgetq_lane_f32(acc[rp][cp], 1);
            d[ds + 2*rp + 1] = vgetq_lane_f32(acc[rp][cp], 3);
        }
    }
}

static void k152_tile_rc(int RP, int CP, int nb, const char * x, size_t bx, const char * const * yp, size_t by,
                         float * const * dp, size_t ds) {
    switch (RP * 4 + CP) {
        case 4*4 + 2: k152_tile(4, 2, nb, x, bx, yp, by, dp, ds); break;
        case 4*4 + 1: k152_tile(4, 1, nb, x, bx, yp, by, dp, ds); break;
        case 3*4 + 2: k152_tile(3, 2, nb, x, bx, yp, by, dp, ds); break;
        case 3*4 + 1: k152_tile(3, 1, nb, x, bx, yp, by, dp, ds); break;
        case 2*4 + 2: k152_tile(2, 2, nb, x, bx, yp, by, dp, ds); break;
        case 2*4 + 1: k152_tile(2, 1, nb, x, bx, yp, by, dp, ds); break;
        case 1*4 + 2: k152_tile(1, 2, nb, x, bx, yp, by, dp, ds); break;
        case 1*4 + 1: k152_tile(1, 1, nb, x, bx, yp, by, dp, ds); break;
        default: GGML_ABORT("k152: bad tile %d x %d", RP, CP);
    }
}
#else
#define K152_ON 0
static inline int k152_flags(void) { return 0; }
#endif
