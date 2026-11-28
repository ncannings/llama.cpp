// Job 131q kernel: Q5_K 4-row expert GEMM in the per-row GEMV's fold order (q5g), Arm i8mm.
//
// Hypothesis tested: the Q5_K experts of the frontier UD files (GLM-5.3, Qwen3.5-397B: 35 to 37
// percent of bytes) can be batched across the rows routed to one expert with SMMLA while staying
// bit-identical to stock llama.cpp, which runs MUL_MAT_ID one ggml_gemv_q5_K_8x8_q8_K per row.
// Ablation: GGML_CPU_Q5K_GEMVORDER=0 (runtime) leaves Q5_K experts on the per-row GEMV, as before;
// GGML_CPU_MMID_GEMM=on takes stock's non-identical superblock-order GEMM instead.
//
// What is identical to ggml_gemv_q5_K_8x8_q8_K per output (row, column), bit for bit:
//  - the int32 per 32-element sub-block and column: the exact sum of the same 32 products of the
//    5-bit quant (0..31) and the Q8_K activation, times the same 6-bit scale, in int32;
//  - the float scale d[col] * q8_d[row] (one FMUL) and the fold: per superblock, per sub-block
//    pair sb = 0..3: FMA(low sub-block), FMA(high sub-block), then the mins of that pair,
//    acc - fl(dmin[col]*q8_d[row] * float(bsum_lo*min_lo + bsum_hi*min_hi)), UNFUSED (vmlsq_f32,
//    FMUL then FSUB, as the shipped GEMV compiles). Unlike Q4_K, whose GEMV takes the mins off
//    once per superblock, Q5_K's GEMV takes them off per sub-block pair.
// Only the lane layout differs: SMMLA 2x2 tiles [r0 cA, r0 cB, r1 cA, r1 cB], permuted back once.
// C and C++; -march=armv8.2-a+dotprod+i8mm+fp16.
#pragma once
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

typedef struct { uint16_t d[8]; uint16_t dmin[8]; uint8_t scales[96]; uint8_t qh[256]; uint8_t qs[1024]; } k131_q5x8;   // = block_q5_Kx8
typedef struct { float d[4]; int8_t qs[1024]; int16_t bsums[64]; } k131_q8kx4;                                         // = block_q8_Kx4

#define K131Q5_F_NIB  1   // flip one low-nibble bit of superblock 0
#define K131Q5_F_QH   2   // flip one fifth bit of superblock 0
#define K131Q5_F_SC   4   // change one sub-block scale of superblock 0
#define K131Q5_F_MIN  8   // change one sub-block min of superblock 0
#define K131Q5_F_BSUM 16  // change one activation block sum of superblock 0
#define K131Q5_F_ORDER 32 // the Q4_K order: all mins of a superblock off once, after its eight folds (must differ)

// the 6-bit scales and mins of one sub-block of all 8 columns (== decode_q_Kx8_6bit_scales)
static inline void k131q5_scales(const uint8_t * in, int16x8_t * mins, int8_t * scales) {
    uint32_t sm[3];
    memcpy(sm, in, 12);
    const uint32_t m03 = sm[1] & 0x3f3f3f3f;
    const uint32_t m47 = ((sm[2] >> 4) & 0x0f0f0f0f) | (((sm[1] >> 6) & 0x03030303) << 4);
    const uint32x2_t mu = {m03, m47};
    *mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mu)));
    uint32_t su[2];
    su[0] = sm[0] & 0x3f3f3f3f;
    su[1] = (sm[2] & 0x0f0f0f0f) | (((sm[0] >> 6) & 0x03030303) << 4);
    memcpy(scales, su, 8);
}

// Drop-in for ggml_gemm_q5_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc) on the MUL_MAT_ID path:
// nr % 4 == 0, nc % 8 == 0, vy = block_q8_Kx4 panels (interleave 8).
static inline void k131_q5g_f(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, int flags) {
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0f), mone = vdupq_n_u8(1), mtwo = vdupq_n_u8(2);
    for (int y = 0; y < nr / 4; y++) {
        const k131_q8kx4 * q8 = (const k131_q8kx4 *) vy + (size_t) y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const k131_q5x8 * q5 = (const k131_q5x8 *) vx + (size_t) x * nb;
            float32x4_t acc[2][4];   // [row pair][column pair]
            for (int rp = 0; rp < 2; rp++) for (int cp = 0; cp < 4; cp++) acc[rp][cp] = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; b++) {
                const int f0 = (x == 0 && y == 0 && b == 0) ? flags : 0;
                float d[8], dm[8];
                for (int j = 0; j < 8; j++) { __fp16 h; memcpy(&h, &q5[b].d[j], 2); d[j] = (float) h; memcpy(&h, &q5[b].dmin[j], 2); dm[j] = (float) h; }
                // scale and min tiles: d[col] * q8_d[row], the gemv's product, in tile layout
                float32x4_t sc_t[2][4], mn_t[2][4];
                for (int rp = 0; rp < 2; rp++) {
                    const float qa = q8[b].d[2 * rp], qb = q8[b].d[2 * rp + 1];
                    const float32x4_t qv = {qa, qa, qb, qb};
                    for (int cp = 0; cp < 4; cp++) {
                        const float32x4_t dv = {d[2 * cp], d[2 * cp + 1], d[2 * cp], d[2 * cp + 1]};
                        const float32x4_t mv = {dm[2 * cp], dm[2 * cp + 1], dm[2 * cp], dm[2 * cp + 1]};
                        sc_t[rp][cp] = vmulq_f32(dv, qv);
                        mn_t[rp][cp] = vmulq_f32(mv, qv);
                    }
                }
                int32x4_t biasacc[2][4];
                for (int rp = 0; rp < 2; rp++) for (int cp = 0; cp < 4; cp++) biasacc[rp][cp] = vdupq_n_s32(0);
                for (int sb = 0; sb < 4; sb++) {
                    int8_t sc[2][8];
                    int16x8_t mins[2];
                    uint8_t scb[24];
                    memcpy(scb, q5[b].scales + sb * 24, 24);
                    if ((f0 & K131Q5_F_SC) && sb == 0) scb[0] ^= 1;
                    if ((f0 & K131Q5_F_MIN) && sb == 0) scb[4] ^= 1;
                    k131q5_scales(scb, &mins[0], sc[0]);
                    k131q5_scales(scb + 12, &mins[1], sc[1]);
                    // activation block sums of this sub-block pair, per row: lo = 16-element sums 4sb, 4sb+1; hi = 4sb+2, 4sb+3
                    int16_t bl[4], bh[4];
                    for (int r = 0; r < 4; r++) {
                        const int16_t * bsr = q8[b].bsums + sb * 16 + r * 4;
                        bl[r] = (int16_t) (bsr[0] + bsr[1]);
                        bh[r] = (int16_t) (bsr[2] + bsr[3]);
                    }
                    if ((f0 & K131Q5_F_BSUM) && sb == 0) bl[0] += 1;
                    const int8_t * q8b = q8[b].qs + sb * 256;
                    const uint8_t * qsb = q5[b].qs + sb * 256;
                    for (int plane = 0; plane < 2; plane++) {
                        int8x16_t av[2][4];
                        for (int rp = 0; rp < 2; rp++) for (int t = 0; t < 4; t++) av[rp][t] = vld1q_s8(q8b + (4 * plane + t) * 32 + rp * 16);
                        for (int cp = 0; cp < 4; cp++) {
                            int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                            for (int t = 0; t < 4; t++) {
                                uint8x16_t w = vld1q_u8(qsb + 16 * cp + 64 * t);
                                uint8x16_t qh = vld1q_u8(q5[b].qh + 16 * cp + 64 * t);
                                if ((f0 & K131Q5_F_NIB) && sb == 0 && cp == 0 && t == 0) w = veorq_u8(w, vsetq_lane_u8(1, vdupq_n_u8(0), 0));
                                if ((f0 & K131Q5_F_QH) && cp == 0 && t == 0) qh = veorq_u8(qh, vsetq_lane_u8(1, vdupq_n_u8(0), 0));
                                qh = vshlq_u8(qh, vdupq_n_s8((int8_t) (-2 * sb)));
                                const uint8x16_t q = plane == 0 ? vsliq_n_u8(vandq_u8(w, m4b), vandq_u8(qh, mone), 4)
                                                                : vorrq_u8(vshrq_n_u8(w, 4), vshlq_n_u8(vandq_u8(qh, mtwo), 3));
                                const int8x16_t qv = vreinterpretq_s8_u8(q);
                                t0 = vmmlaq_s32(t0, av[0][t], qv);
                                t1 = vmmlaq_s32(t1, av[1][t], qv);
                            }
                            const int32x4_t scv = {sc[plane][2 * cp], sc[plane][2 * cp + 1], sc[plane][2 * cp], sc[plane][2 * cp + 1]};
                            acc[0][cp] = vfmaq_f32(acc[0][cp], sc_t[0][cp], vcvtq_f32_s32(vmulq_s32(scv, t0)));
                            acc[1][cp] = vfmaq_f32(acc[1][cp], sc_t[1][cp], vcvtq_f32_s32(vmulq_s32(scv, t1)));
                        }
                    }
                    // the mins of this sub-block pair, after its two folds, as the gemv
                    int16_t ml[8], mh[8];
                    vst1q_s16(ml, mins[0]); vst1q_s16(mh, mins[1]);
                    for (int rp = 0; rp < 2; rp++) {
                        const int32x4_t blv = {bl[2 * rp], bl[2 * rp], bl[2 * rp + 1], bl[2 * rp + 1]};
                        const int32x4_t bhv = {bh[2 * rp], bh[2 * rp], bh[2 * rp + 1], bh[2 * rp + 1]};
                        for (int cp = 0; cp < 4; cp++) {
                            const int32x4_t mlv = {ml[2 * cp], ml[2 * cp + 1], ml[2 * cp], ml[2 * cp + 1]};
                            const int32x4_t mhv = {mh[2 * cp], mh[2 * cp + 1], mh[2 * cp], mh[2 * cp + 1]};
                            const int32x4_t bias = vmlaq_s32(vmulq_s32(blv, mlv), bhv, mhv);
                            if (flags & K131Q5_F_ORDER) biasacc[rp][cp] = vaddq_s32(biasacc[rp][cp], bias);
                            else acc[rp][cp] = vmlsq_f32(acc[rp][cp], mn_t[rp][cp], vcvtq_f32_s32(bias));
                        }
                    }
                }
                if (flags & K131Q5_F_ORDER)
                    for (int rp = 0; rp < 2; rp++) for (int cp = 0; cp < 4; cp++) acc[rp][cp] = vmlsq_f32(acc[rp][cp], mn_t[rp][cp], vcvtq_f32_s32(biasacc[rp][cp]));
            }
            for (int rp = 0; rp < 2; rp++) for (int h = 0; h < 2; h++) {
                const float64x2_t A = vreinterpretq_f64_f32(acc[rp][2 * h]), B = vreinterpretq_f64_f32(acc[rp][2 * h + 1]);
                vst1q_f32(s + (size_t) (4 * y + 2 * rp) * bs + 8 * x + 4 * h, vreinterpretq_f32_f64(vzip1q_f64(A, B)));
                vst1q_f32(s + (size_t) (4 * y + 2 * rp + 1) * bs + 8 * x + 4 * h, vreinterpretq_f32_f64(vzip2q_f64(A, B)));
            }
        }
    }
}
static inline void k131_q5g(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    k131_q5g_f(n, s, bs, vx, vy, nr, nc, 0);
}

// q5g2: the same per-lane operations as k131_q5g_f, with the bookkeeping taken off the inner loop:
// scale, min, block-sum and float-scale tiles built with vector shuffles once per superblock or
// sub-block pair; the fifth bits loaded once per (sub-block pair, column pair, chunk) and used for
// both nibble planes. Fold order per lane unchanged: low FMA, high FMA, mins (unfused), per pair.
static inline void k131_q5g2_f(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, int flags) {
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0f), mone = vdupq_n_u8(1), mtwo = vdupq_n_u8(2);
    for (int y = 0; y < nr / 4; y++) {
        const k131_q8kx4 * q8 = (const k131_q8kx4 *) vy + (size_t) y * nb;
        for (int x = 0; x < nc / 8; x++) {
            const k131_q5x8 * q5 = (const k131_q5x8 *) vx + (size_t) x * nb;
            float32x4_t acc[2][4];
            for (int rp = 0; rp < 2; rp++) for (int cp = 0; cp < 4; cp++) acc[rp][cp] = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; b++) {
                const int f0 = (x == 0 && y == 0 && b == 0) ? flags : 0;
                const float32x4_t d03 = vcvt_f32_f16(vld1_f16((const __fp16 *) q5[b].d)), d47 = vcvt_f32_f16(vld1_f16((const __fp16 *) q5[b].d + 4));
                const float32x4_t m03 = vcvt_f32_f16(vld1_f16((const __fp16 *) q5[b].dmin)), m47 = vcvt_f32_f16(vld1_f16((const __fp16 *) q5[b].dmin + 4));
                const float32x4_t qd = vld1q_f32(q8[b].d);
                const float32x4_t qv[2] = {vzip1q_f32(qd, qd), vzip2q_f32(qd, qd)};   // {q0,q0,q1,q1}, {q2,q2,q3,q3}
                float32x4_t dv[4], mv[4];
#define K131Q5_PAIR_F(V, H) vreinterpretq_f32_f64(vdupq_laneq_f64(vreinterpretq_f64_f32(V), H))
                dv[0] = K131Q5_PAIR_F(d03, 0); dv[1] = K131Q5_PAIR_F(d03, 1); dv[2] = K131Q5_PAIR_F(d47, 0); dv[3] = K131Q5_PAIR_F(d47, 1);
                mv[0] = K131Q5_PAIR_F(m03, 0); mv[1] = K131Q5_PAIR_F(m03, 1); mv[2] = K131Q5_PAIR_F(m47, 0); mv[3] = K131Q5_PAIR_F(m47, 1);
                float32x4_t sc_t[2][4], mn_t[2][4];
                for (int rp = 0; rp < 2; rp++) for (int cp = 0; cp < 4; cp++) { sc_t[rp][cp] = vmulq_f32(dv[cp], qv[rp]); mn_t[rp][cp] = vmulq_f32(mv[cp], qv[rp]); }
                int32x4_t biasacc[2][4];
                for (int rp = 0; rp < 2; rp++) for (int cp = 0; cp < 4; cp++) biasacc[rp][cp] = vdupq_n_s32(0);
                for (int sb = 0; sb < 4; sb++) {
                    int8_t sc8[2][8]; int16x8_t mins[2];
                    uint8_t scb[24];
                    memcpy(scb, q5[b].scales + sb * 24, 24);
                    if ((f0 & K131Q5_F_SC) && sb == 0) scb[0] ^= 1;
                    if ((f0 & K131Q5_F_MIN) && sb == 0) scb[4] ^= 1;
                    k131q5_scales(scb, &mins[0], sc8[0]);
                    k131q5_scales(scb + 12, &mins[1], sc8[1]);
                    int32x4_t scv[2][4], mlv[2][4];
#define K131Q5_PAIR_S(V, H) vreinterpretq_s32_s64(vdupq_laneq_s64(vreinterpretq_s64_s32(V), H))
                    for (int pl = 0; pl < 2; pl++) {
                        const int16x8_t s16 = vmovl_s8(vld1_s8(sc8[pl]));
                        const int32x4_t s03 = vmovl_s16(vget_low_s16(s16)), s47 = vmovl_s16(vget_high_s16(s16));
                        scv[pl][0] = K131Q5_PAIR_S(s03, 0); scv[pl][1] = K131Q5_PAIR_S(s03, 1); scv[pl][2] = K131Q5_PAIR_S(s47, 0); scv[pl][3] = K131Q5_PAIR_S(s47, 1);
                        const int32x4_t n03 = vmovl_s16(vget_low_s16(mins[pl])), n47 = vmovl_s16(vget_high_s16(mins[pl]));
                        mlv[pl][0] = K131Q5_PAIR_S(n03, 0); mlv[pl][1] = K131Q5_PAIR_S(n03, 1); mlv[pl][2] = K131Q5_PAIR_S(n47, 0); mlv[pl][3] = K131Q5_PAIR_S(n47, 1);
                    }
                    // block sums: [r0lo r0hi r1lo r1hi r2lo r2hi r3lo r3hi] by one pairwise add (the gemv's own int16 adds)
                    int16x8_t bs01 = vld1q_s16(q8[b].bsums + sb * 16), bs23 = vld1q_s16(q8[b].bsums + sb * 16 + 8);
                    if ((f0 & K131Q5_F_BSUM) && sb == 0) bs01 = vsetq_lane_s16((int16_t) (vgetq_lane_s16(bs01, 0) + 1), bs01, 0);
                    const int16x8_t bsp = vpaddq_s16(bs01, bs23);
                    const int32x4_t b01 = vmovl_s16(vget_low_s16(bsp)), b23 = vmovl_s16(vget_high_s16(bsp));
                    const int32x4_t blv[2] = {vtrn1q_s32(b01, b01), vtrn1q_s32(b23, b23)};   // {r0lo,r0lo,r1lo,r1lo}
                    const int32x4_t bhv[2] = {vtrn2q_s32(b01, b01), vtrn2q_s32(b23, b23)};   // {r0hi,r0hi,r1hi,r1hi}
                    const int8_t * q8b = q8[b].qs + sb * 256;
                    const uint8_t * qsb = q5[b].qs + sb * 256;
                    const int8x16_t shv = vdupq_n_s8((int8_t) (-2 * sb));
                    for (int cp = 0; cp < 4; cp++) {
                        int32x4_t tl0 = vdupq_n_s32(0), tl1 = vdupq_n_s32(0), th0 = vdupq_n_s32(0), th1 = vdupq_n_s32(0);
                        for (int t = 0; t < 4; t++) {
                            uint8x16_t w = vld1q_u8(qsb + 16 * cp + 64 * t);
                            uint8x16_t qh = vld1q_u8(q5[b].qh + 16 * cp + 64 * t);
                            if ((f0 & K131Q5_F_NIB) && sb == 0 && cp == 0 && t == 0) w = veorq_u8(w, vsetq_lane_u8(1, vdupq_n_u8(0), 0));
                            if ((f0 & K131Q5_F_QH) && cp == 0 && t == 0) qh = veorq_u8(qh, vsetq_lane_u8(1, vdupq_n_u8(0), 0));
                            qh = vshlq_u8(qh, shv);
                            const int8x16_t lo = vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(w, m4b), vandq_u8(qh, mone), 4));
                            const int8x16_t hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(w, 4), vshlq_n_u8(vandq_u8(qh, mtwo), 3)));
                            tl0 = vmmlaq_s32(tl0, vld1q_s8(q8b + t * 32), lo);
                            tl1 = vmmlaq_s32(tl1, vld1q_s8(q8b + t * 32 + 16), lo);
                            th0 = vmmlaq_s32(th0, vld1q_s8(q8b + (4 + t) * 32), hi);
                            th1 = vmmlaq_s32(th1, vld1q_s8(q8b + (4 + t) * 32 + 16), hi);
                        }
                        acc[0][cp] = vfmaq_f32(acc[0][cp], sc_t[0][cp], vcvtq_f32_s32(vmulq_s32(scv[0][cp], tl0)));
                        acc[1][cp] = vfmaq_f32(acc[1][cp], sc_t[1][cp], vcvtq_f32_s32(vmulq_s32(scv[0][cp], tl1)));
                        acc[0][cp] = vfmaq_f32(acc[0][cp], sc_t[0][cp], vcvtq_f32_s32(vmulq_s32(scv[1][cp], th0)));
                        acc[1][cp] = vfmaq_f32(acc[1][cp], sc_t[1][cp], vcvtq_f32_s32(vmulq_s32(scv[1][cp], th1)));
                        for (int rp = 0; rp < 2; rp++) {
                            const int32x4_t bias = vmlaq_s32(vmulq_s32(blv[rp], mlv[0][cp]), bhv[rp], mlv[1][cp]);
                            if (flags & K131Q5_F_ORDER) biasacc[rp][cp] = vaddq_s32(biasacc[rp][cp], bias);
                            else acc[rp][cp] = vmlsq_f32(acc[rp][cp], mn_t[rp][cp], vcvtq_f32_s32(bias));
                        }
                    }
                }
                if (flags & K131Q5_F_ORDER)
                    for (int rp = 0; rp < 2; rp++) for (int cp = 0; cp < 4; cp++) acc[rp][cp] = vmlsq_f32(acc[rp][cp], mn_t[rp][cp], vcvtq_f32_s32(biasacc[rp][cp]));
            }
            for (int rp = 0; rp < 2; rp++) for (int h = 0; h < 2; h++) {
                const float64x2_t A = vreinterpretq_f64_f32(acc[rp][2 * h]), B = vreinterpretq_f64_f32(acc[rp][2 * h + 1]);
                vst1q_f32(s + (size_t) (4 * y + 2 * rp) * bs + 8 * x + 4 * h, vreinterpretq_f32_f64(vzip1q_f64(A, B)));
                vst1q_f32(s + (size_t) (4 * y + 2 * rp + 1) * bs + 8 * x + 4 * h, vreinterpretq_f32_f64(vzip2q_f64(A, B)));
            }
        }
    }
}
static inline void k131_q5g2(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    k131_q5g2_f(n, s, bs, vx, vy, nr, nc, 0);
}
