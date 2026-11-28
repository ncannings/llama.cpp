// Job 197 (GGML_CPU_Q8_MULTI=on, default off): Q8_0 dot of one weight row against 2 or 4 activation rows with each
// weight block pair loaded once. Used only inside a marked (exact-mode) verify batch on the chunks job 192 keeps on the
// one-row vec_dot. Every token keeps its own accumulators and the one-row kernel's exact operation sequence:
//   NEON (ggml_vec_dot_q8_0_q8_0, __ARM_NEON without SVE): two float32x4 accumulators (even and odd block of a pair),
//     per block vcvtq(vaddq(vdot(0, xl, yl), vdot(0, xh, yh))) times dx*dy with vmlaq_n_f32, horizontal sums added
//     even + odd, then the scalar tail block, then *s;
//   SVE at 128-bit vectors (the same function's "case 128"): the same with svdot/svadd_x/svcvt/svmla_n_f32_x under
//     ph16/pl16, svaddv(pl16, svadd(sumv0, sumv1)), then the scalar tail.
// Other SVE vector lengths: one one-row call per token (the stock function itself). Never the 2-row mmla kernel.
// GGML_BANK197_FAULT (deliberately broken build): the horizontal reduction is regrouped (NEON: vaddv(even + odd)
// instead of vaddv(even) + vaddv(odd); SVE: svaddv(even) + svaddv(odd) instead of svaddv(even + odd)), which changes
// bits on some outputs.
#pragma once
#if defined(__aarch64__) && defined(__ARM_NEON)
#define K197_ON 1
#include <arm_neon.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static inline float k197_tail(const block_q8_0 * x, const block_q8_0 * y, int ib, int nb, float sumf) {
    for (; ib < nb; ++ib) {
        int sumi = 0;
        for (int j = 0; j < QK8_0; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }
        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }
    return sumf;
}

#define K197_DEF(NT)                                                                                                   \
static void k197_dot_q8_0_##NT(int n, float * s, const void * vx, const void * const * vy) {                         \
    const int nb = n / QK8_0;                                                                                          \
    const block_q8_0 * GGML_RESTRICT x = (const block_q8_0 *) vx;                                                      \
    const block_q8_0 * y[NT];                                                                                          \
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0 *) vy[t];                                                    \
    K197_BODY(NT)                                                                                                      \
}

#if defined(__ARM_FEATURE_SVE)
#define K197_BODY(NT)                                                                                                  \
    if (ggml_cpu_get_sve_cnt()*8 != 128) {                                                                             \
        for (int t = 0; t < NT; ++t) ggml_vec_dot_q8_0_q8_0(n, &s[t], 0, vx, 0, vy[t], 0, 1);                          \
        return;                                                                                                        \
    }                                                                                                                  \
    const svbool_t ph16 = svptrue_pat_b8 (SV_VL16);                                                                    \
    const svbool_t pl16 = svptrue_pat_b32(SV_VL4);                                                                     \
    /* SVE types cannot be array elements: one named accumulator pair per token */                                     \
    svfloat32_t a0 = svdup_n_f32(0.0f), b0 = svdup_n_f32(0.0f), a1 = svdup_n_f32(0.0f), b1 = svdup_n_f32(0.0f);        \
    svfloat32_t a2 = svdup_n_f32(0.0f), b2 = svdup_n_f32(0.0f), a3 = svdup_n_f32(0.0f), b3 = svdup_n_f32(0.0f);        \
    int ib = 0;                                                                                                        \
    for (; ib + 1 < nb; ib += 2) {                                                                                     \
        const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];                                                              \
        const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];                                                              \
        const svint8_t qx0_0 = svld1_s8(ph16, x0->qs);                                                                 \
        const svint8_t qx0_1 = svld1_s8(ph16, x0->qs+16);                                                              \
        const svint8_t qx1_0 = svld1_s8(ph16, x1->qs);                                                                 \
        const svint8_t qx1_1 = svld1_s8(ph16, x1->qs+16);                                                              \
        K197_SVE_TOK(0, a0, K197_F2_ODD(NT, a0, b0))                                                                   \
        K197_SVE_TOK(1, a1, K197_F2_ODD(NT, a1, b1))                                                                   \
        if (NT > 2) { K197_SVE_TOK(2, a2, K197_F2_ODD(NT, a2, b2)) K197_SVE_TOK(3, a3, K197_F2_ODD(NT, a3, b3)) }      \
    }                                                                                                                  \
    s[0] = k197_tail(x, y[0], ib, nb, K197_SVE_SUM(a0, b0));                                                           \
    s[1] = k197_tail(x, y[1], ib, nb, K197_SVE_SUM(a1, b1));                                                           \
    if (NT > 2) {                                                                                                      \
        s[2] = k197_tail(x, y[2], ib, nb, K197_SVE_SUM(a2, b2));                                                       \
        s[3] = k197_tail(x, y[3], ib, nb, K197_SVE_SUM(a3, b3));                                                       \
    }
// GGML_BANK197_FAULT2 (second deliberately broken build, SVE only, 4-token path only): the odd block of each pair is
// accumulated into the even accumulator (one accumulator instead of two), which regroups every 4-token output's sum.
#ifdef GGML_BANK197_FAULT2
#define K197_F2_ODD(NT, A, B) (*((NT) == 4 ? &(A) : &(B)))
#else
#define K197_F2_ODD(NT, A, B) B
#endif
#define K197_SVE_TOK(t, A, B)                                                                                          \
    {                                                                                                                  \
        const block_q8_0 * GGML_RESTRICT y0 = &y[t][ib + 0];                                                           \
        const block_q8_0 * GGML_RESTRICT y1 = &y[t][ib + 1];                                                           \
        const svint8_t qy0_0 = svld1_s8(ph16, y0->qs);                                                                 \
        const svint8_t qy0_1 = svld1_s8(ph16, y0->qs+16);                                                              \
        const svint8_t qy1_0 = svld1_s8(ph16, y1->qs);                                                                 \
        const svint8_t qy1_1 = svld1_s8(ph16, y1->qs+16);                                                              \
        A = svmla_n_f32_x(pl16, A, svcvt_f32_s32_x(pl16, svadd_x(pl16,                                                 \
                        svdot_s32(svdup_n_s32(0), qx0_0, qy0_0),                                                       \
                        svdot_s32(svdup_n_s32(0), qx0_1, qy0_1))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d)); \
        B = svmla_n_f32_x(pl16, B, svcvt_f32_s32_x(pl16, svadd_x(pl16,                                                 \
                        svdot_s32(svdup_n_s32(0), qx1_0, qy1_0),                                                       \
                        svdot_s32(svdup_n_s32(0), qx1_1, qy1_1))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d)); \
    }
#ifdef GGML_BANK197_FAULT
#define K197_SVE_SUM(a, b) (svaddv_f32(pl16, a) + svaddv_f32(pl16, b))
#else
#define K197_SVE_SUM(a, b) svaddv_f32(pl16, svadd_f32_x(pl16, a, b))
#endif
#else
#define K197_BODY(NT)                                                                                                  \
    float32x4_t sumv0[NT], sumv1[NT];                                                                                  \
    for (int t = 0; t < NT; ++t) { sumv0[t] = vdupq_n_f32(0.0f); sumv1[t] = vdupq_n_f32(0.0f); }                       \
    int ib = 0;                                                                                                        \
    for (; ib + 1 < nb; ib += 2) {                                                                                     \
        const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];                                                              \
        const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];                                                              \
        const int8x16_t x0_0 = vld1q_s8(x0->qs);                                                                       \
        const int8x16_t x0_1 = vld1q_s8(x0->qs + 16);                                                                  \
        const int8x16_t x1_0 = vld1q_s8(x1->qs);                                                                       \
        const int8x16_t x1_1 = vld1q_s8(x1->qs + 16);                                                                  \
        for (int t = 0; t < NT; ++t) {                                                                                 \
            const block_q8_0 * GGML_RESTRICT y0 = &y[t][ib + 0];                                                       \
            const block_q8_0 * GGML_RESTRICT y1 = &y[t][ib + 1];                                                       \
            const int8x16_t y0_0 = vld1q_s8(y0->qs);                                                                   \
            const int8x16_t y0_1 = vld1q_s8(y0->qs + 16);                                                              \
            const int8x16_t y1_0 = vld1q_s8(y1->qs);                                                                   \
            const int8x16_t y1_1 = vld1q_s8(y1->qs + 16);                                                              \
            sumv0[t] = vmlaq_n_f32(sumv0[t], vcvtq_f32_s32(vaddq_s32(                                                  \
                            ggml_vdotq_s32(vdupq_n_s32(0), x0_0, y0_0),                                                \
                            ggml_vdotq_s32(vdupq_n_s32(0), x0_1, y0_1))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d)); \
            sumv1[t] = vmlaq_n_f32(sumv1[t], vcvtq_f32_s32(vaddq_s32(                                                  \
                            ggml_vdotq_s32(vdupq_n_s32(0), x1_0, y1_0),                                                \
                            ggml_vdotq_s32(vdupq_n_s32(0), x1_1, y1_1))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d)); \
        }                                                                                                              \
    }                                                                                                                  \
    for (int t = 0; t < NT; ++t) {                                                                                     \
        float sumf = K197_NEON_SUM(sumv0[t], sumv1[t]);                                                                \
        s[t] = k197_tail(x, y[t], ib, nb, sumf);                                                                       \
    }
#ifdef GGML_BANK197_FAULT
#define K197_NEON_SUM(a, b) (vaddvq_f32(vaddq_f32(a, b)))
#else
#define K197_NEON_SUM(a, b) (vaddvq_f32(a) + vaddvq_f32(b))
#endif
#endif

K197_DEF(2)
K197_DEF(4)

#else
#define K197_ON 0
#endif
