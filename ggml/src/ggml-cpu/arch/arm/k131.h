// Job 131f kernels: MXFP4 multi-row expert kernel (mxd) and Q8_0 4x8 GEMM (q8t), Arm i8mm.
//
// Hypothesis tested: on the X925 the stock MXFP4 MUL_MAT_ID path (one SDOT GEMV per routed row)
// and the stock Q8_0 4x4 SMMLA GEMM leave vector-issue slots and weight traffic on the table that a
// decode-once, SMMLA, tile-layout-fold kernel recovers, while staying bit-identical.
// Ablation: every kernel is selected by name at run time (harness) or by FMT131 (runtime); with
// FMT131 unset the stock code runs unchanged.
//
// Identity argument (by construction, then tested with deliberate faults):
//  - int32 block sums are exact in any instruction order (|sum| < 2^31);
//  - mxd reproduces the stock GEMV's UNFUSED fold per output lane, block by block in order:
//      acc = acc + fl( fl(b_d * a_d) * float(isum) )     (vmlaq_f32: FMUL then FADD, as stock)
//  - q8t reproduces the stock Q8_0 GEMM's FUSED fold per lane:
//      acc = fma(acc, float(isum), b_d * a_d)            (vfmaq_f32, as stock)
// Only the lane layout differs (SMMLA 2x2 tiles), and outputs are unshuffled once at the end.
// C and C++ compatible; needs -march=armv8.2-a+dotprod+i8mm+fp16. Compile the harness with
// -ffp-contract=off; the fold uses vmlaq_f32 / vfmaq_f32 exactly as the stock source does.
#pragma once
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

typedef struct { uint8_t e[4]; uint8_t qs[64]; } k131_mx4;            // = block_mxfp4x4
typedef struct { uint16_t d; int8_t qs[32]; } k131_q80;               // = block_q8_0
typedef struct { uint16_t d[4]; int8_t qs[128]; } k131_q80x4;         // = block_q8_0x4 (blocklen 8)
typedef struct { float a[4]; int8_t qs[64]; } k131_pp;                // one row pair, one block: a = {a0,a0,a1,a1}; qs chunk c = [r0 8c..8c+7 | r1 8c..8c+7]
typedef struct { int8x16_t w[4][4]; float32x4_t b[4]; } k131_dec;     // one block of 8 columns, decoded: w[colpair][chunk], b[colpair] = {bA,bB,bA,bB}

// fault injection for the identity test (0 in production)
#define K131_F_NIB  1   // flip one weight nibble of block 0 in the decode
#define K131_F_E    2   // change one E8M0 scale of block 0
#define K131_F_ACT  4   // change one activation scale of row 0, block 0
#define K131_F_Q8W  8   // q8t: change one weight byte of block 0
#define K131_F_Q8D 16   // q8t: change one weight scale of block 0

static inline float k131_e8m0_half(uint8_t x) {   // == ggml_e8m0_to_fp32_half
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
    float f; memcpy(&f, &bits, 4); return f;
}
static inline float k131_h2f(uint16_t h) { __fp16 v; memcpy(&v, &h, 2); return (float) v; }

// ------------------------------------------------------------------------------------------ mxd
// Gather nrows quantised Q8_0 rows (each nb blocks) into row-pair panels. A missing second row of
// the last pair is zero (scale 0, quants 0); its outputs are never written.
static inline void k131_mx_panel(const k131_q80 * const * rows, int nrows, int nb, k131_pp * panel, int flags) {
    const int np = (nrows + 1) / 2;
    for (int p = 0; p < np; p++) {
        const k131_q80 * r0 = rows[2 * p];
        const k131_q80 * r1 = 2 * p + 1 < nrows ? rows[2 * p + 1] : 0;
        for (int l = 0; l < nb; l++) {
            k131_pp * o = panel + (size_t) p * nb + l;
            float a0 = k131_h2f(r0[l].d);
            if ((flags & K131_F_ACT) && p == 0 && l == 0) a0 *= 2.0f;
            const float a1 = r1 ? k131_h2f(r1[l].d) : 0.0f;
            o->a[0] = a0; o->a[1] = a0; o->a[2] = a1; o->a[3] = a1;
            for (int c = 0; c < 4; c++) {
                memcpy(o->qs + 16 * c, r0[l].qs + 8 * c, 8);
                if (r1) memcpy(o->qs + 16 * c + 8, r1[l].qs + 8 * c, 8); else memset(o->qs + 16 * c + 8, 0, 8);
            }
        }
    }
}

// decode one x4 block (4 columns) into colpairs q0 (cols 0,1) and q0+1 (cols 2,3)
static inline void k131_mx_dec4(const k131_mx4 * B, k131_dec * D, int q0, int8x16_t kv, int fault_nib, int fault_e) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    uint8x16_t L[4];
    for (int k = 0; k < 4; k++) L[k] = vld1q_u8(B->qs + 16 * k);
    if (fault_nib) L[0] = veorq_u8(L[0], vsetq_lane_u8(1, vdupq_n_u8(0), 0));
    int32x4_t lo[4], hi[4];
    for (int k = 0; k < 4; k++) {
        lo[k] = vreinterpretq_s32_s8(vqtbl1q_s8(kv, vandq_u8(L[k], m4)));
        hi[k] = vreinterpretq_s32_s8(vqtbl1q_s8(kv, vshrq_n_u8(L[k], 4)));
    }
    // lo[k] lane j = column j, elements 4k..4k+3; hi[k] lane j = column j, elements 16+4k..16+4k+3
    D->w[q0][0]     = vreinterpretq_s8_s32(vzip1q_s32(lo[0], lo[1]));   // cols 0,1 elements 0-7
    D->w[q0 + 1][0] = vreinterpretq_s8_s32(vzip2q_s32(lo[0], lo[1]));   // cols 2,3 elements 0-7
    D->w[q0][1]     = vreinterpretq_s8_s32(vzip1q_s32(lo[2], lo[3]));   // 8-15
    D->w[q0 + 1][1] = vreinterpretq_s8_s32(vzip2q_s32(lo[2], lo[3]));
    D->w[q0][2]     = vreinterpretq_s8_s32(vzip1q_s32(hi[0], hi[1]));   // 16-23
    D->w[q0 + 1][2] = vreinterpretq_s8_s32(vzip2q_s32(hi[0], hi[1]));
    D->w[q0][3]     = vreinterpretq_s8_s32(vzip1q_s32(hi[2], hi[3]));   // 24-31
    D->w[q0 + 1][3] = vreinterpretq_s8_s32(vzip2q_s32(hi[2], hi[3]));
    float b[4];
    for (int j = 0; j < 4; j++) b[j] = k131_e8m0_half(B->e[j]);
    if (fault_e) b[1] = k131_e8m0_half((uint8_t) (B->e[1] + 1));
    const float32x2_t b01 = vld1_f32(b), b23 = vld1_f32(b + 2);
    D->b[q0]     = vcombine_f32(b01, b01);
    D->b[q0 + 1] = vcombine_f32(b23, b23);
}

// one row pair or two row pairs against one decoded 8-column group (NQ colpairs: 4, or 2 for a
// 4-column tail); writes the real rows only
#define K131_MX_FOLD(ACC, T, AV, BQ) ACC = vmlaq_f32(ACC, vmulq_f32(BQ, AV), vcvtq_f32_s32(T))
static inline void k131_mx_pairs(const k131_dec * dec, const k131_pp * P0, const k131_pp * P1, int nb, int nq,
                                 float * o00, float * o01, float * o10, float * o11) {
    float32x4_t acc0[4], acc1[4];
    for (int q = 0; q < 4; q++) { acc0[q] = vdupq_n_f32(0.0f); acc1[q] = vdupq_n_f32(0.0f); }
    for (int l = 0; l < nb; l++) {
        const k131_dec * D = dec + l;
        const int8x16_t x00 = vld1q_s8(P0[l].qs), x01 = vld1q_s8(P0[l].qs + 16), x02 = vld1q_s8(P0[l].qs + 32), x03 = vld1q_s8(P0[l].qs + 48);
        const float32x4_t av0 = vld1q_f32(P0[l].a);
        if (P1) {
            const int8x16_t x10 = vld1q_s8(P1[l].qs), x11 = vld1q_s8(P1[l].qs + 16), x12 = vld1q_s8(P1[l].qs + 32), x13 = vld1q_s8(P1[l].qs + 48);
            const float32x4_t av1 = vld1q_f32(P1[l].a);
            for (int q = 0; q < nq; q++) {
                int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0);
                t0 = vmmlaq_s32(t0, x00, D->w[q][0]); t1 = vmmlaq_s32(t1, x10, D->w[q][0]);
                t0 = vmmlaq_s32(t0, x01, D->w[q][1]); t1 = vmmlaq_s32(t1, x11, D->w[q][1]);
                t0 = vmmlaq_s32(t0, x02, D->w[q][2]); t1 = vmmlaq_s32(t1, x12, D->w[q][2]);
                t0 = vmmlaq_s32(t0, x03, D->w[q][3]); t1 = vmmlaq_s32(t1, x13, D->w[q][3]);
                K131_MX_FOLD(acc0[q], t0, av0, D->b[q]);
                K131_MX_FOLD(acc1[q], t1, av1, D->b[q]);
            }
        } else {
            for (int q = 0; q < nq; q++) {
                int32x4_t t0 = vdupq_n_s32(0);
                t0 = vmmlaq_s32(t0, x00, D->w[q][0]);
                t0 = vmmlaq_s32(t0, x01, D->w[q][1]);
                t0 = vmmlaq_s32(t0, x02, D->w[q][2]);
                t0 = vmmlaq_s32(t0, x03, D->w[q][3]);
                K131_MX_FOLD(acc0[q], t0, av0, D->b[q]);
            }
        }
    }
    // tile (pair, colpair q) = [r0 c2q, r0 c2q+1, r1 c2q, r1 c2q+1]
    for (int h = 0; h < nq; h += 2) {
        const float64x2_t A = vreinterpretq_f64_f32(acc0[h]), B = vreinterpretq_f64_f32(acc0[h + 1]);
        vst1q_f32(o00 + 2 * h, vreinterpretq_f32_f64(vzip1q_f64(A, B)));
        if (o01) vst1q_f32(o01 + 2 * h, vreinterpretq_f32_f64(vzip2q_f64(A, B)));
        if (P1) {
            const float64x2_t C = vreinterpretq_f64_f32(acc1[h]), E = vreinterpretq_f64_f32(acc1[h + 1]);
            if (o10) vst1q_f32(o10 + 2 * h, vreinterpretq_f32_f64(vzip1q_f64(C, E)));
            if (o11) vst1q_f32(o11 + 2 * h, vreinterpretq_f32_f64(vzip2q_f64(C, E)));
        }
    }
}

// mxd for 1 or 2 row pairs (nrows <= 4), the frontier decode shape: no scratch. Each 4-column x4
// block is decoded in registers and used at once by the (at most two) row pairs, one x4 group of
// columns at a time. Same per-lane fold as k131_mx_pairs.
static inline void k131_mxd_small(int n, int nc, const void * W, const k131_pp * panel, int nrows, float * const * out, int flags) {
    const int nb = n / 32, np = (nrows + 1) / 2;
    static const int8_t k131_fp4s[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};   // == kvalues_mxfp4
    const int8x16_t kv = vld1q_s8(k131_fp4s);
    const k131_mx4 * w = (const k131_mx4 *) W;
    const k131_pp * P0 = panel, * P1 = np > 1 ? panel + nb : 0;
    for (int x = 0; x < nc; x += 4) {
        const k131_mx4 * B = w + (size_t) (x / 4) * nb;
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
        for (int l = 0; l < nb; l++) {
            k131_dec D;   // colpairs 0 and 1 only
            k131_mx_dec4(B + l, &D, 0, kv, x == 0 && l == 0 && (flags & K131_F_NIB), x == 0 && l == 0 && (flags & K131_F_E));
            const int8x16_t x00 = vld1q_s8(P0[l].qs), x01 = vld1q_s8(P0[l].qs + 16), x02 = vld1q_s8(P0[l].qs + 32), x03 = vld1q_s8(P0[l].qs + 48);
            const float32x4_t av0 = vld1q_f32(P0[l].a);
            int32x4_t t00 = vdupq_n_s32(0), t01 = vdupq_n_s32(0);
            t00 = vmmlaq_s32(t00, x00, D.w[0][0]); t01 = vmmlaq_s32(t01, x00, D.w[1][0]);
            t00 = vmmlaq_s32(t00, x01, D.w[0][1]); t01 = vmmlaq_s32(t01, x01, D.w[1][1]);
            t00 = vmmlaq_s32(t00, x02, D.w[0][2]); t01 = vmmlaq_s32(t01, x02, D.w[1][2]);
            t00 = vmmlaq_s32(t00, x03, D.w[0][3]); t01 = vmmlaq_s32(t01, x03, D.w[1][3]);
            K131_MX_FOLD(a00, t00, av0, D.b[0]);
            K131_MX_FOLD(a01, t01, av0, D.b[1]);
            if (P1) {
                const int8x16_t x10 = vld1q_s8(P1[l].qs), x11 = vld1q_s8(P1[l].qs + 16), x12 = vld1q_s8(P1[l].qs + 32), x13 = vld1q_s8(P1[l].qs + 48);
                const float32x4_t av1 = vld1q_f32(P1[l].a);
                int32x4_t t10 = vdupq_n_s32(0), t11 = vdupq_n_s32(0);
                t10 = vmmlaq_s32(t10, x10, D.w[0][0]); t11 = vmmlaq_s32(t11, x10, D.w[1][0]);
                t10 = vmmlaq_s32(t10, x11, D.w[0][1]); t11 = vmmlaq_s32(t11, x11, D.w[1][1]);
                t10 = vmmlaq_s32(t10, x12, D.w[0][2]); t11 = vmmlaq_s32(t11, x12, D.w[1][2]);
                t10 = vmmlaq_s32(t10, x13, D.w[0][3]); t11 = vmmlaq_s32(t11, x13, D.w[1][3]);
                K131_MX_FOLD(a10, t10, av1, D.b[0]);
                K131_MX_FOLD(a11, t11, av1, D.b[1]);
            }
        }
        const float64x2_t A = vreinterpretq_f64_f32(a00), Bq = vreinterpretq_f64_f32(a01);
        vst1q_f32(out[0] + x, vreinterpretq_f32_f64(vzip1q_f64(A, Bq)));
        if (nrows > 1) vst1q_f32(out[1] + x, vreinterpretq_f32_f64(vzip2q_f64(A, Bq)));
        if (P1) {
            const float64x2_t C = vreinterpretq_f64_f32(a10), E = vreinterpretq_f64_f32(a11);
            vst1q_f32(out[2] + x, vreinterpretq_f32_f64(vzip1q_f64(C, E)));
            if (nrows > 3) vst1q_f32(out[3] + x, vreinterpretq_f32_f64(vzip2q_f64(C, E)));
        }
    }
}

// mxd: nrows (>= 1) panel rows against columns [0, nc) of the repacked weights W (nc/4 x4 groups,
// group stride nb blocks). out[r] points at column 0 of row r's output slice. dec: scratch of nb
// k131_dec (320 B each), 16-byte aligned.
static inline void k131_mxd_big(int n, int nc, const void * W, const k131_pp * panel, int nrows, float * const * out,
                                k131_dec * dec, int flags) {
    const int nb = n / 32, np = (nrows + 1) / 2;
    static const int8_t k131_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};   // == kvalues_mxfp4
    const int8x16_t kv = vld1q_s8(k131_fp4);
    const k131_mx4 * w = (const k131_mx4 *) W;
    for (int x = 0; x < nc; x += 8) {
        const int nq = x + 8 <= nc ? 4 : 2;
        for (int l = 0; l < nb; l++) {
            const int f0 = x == 0 && l == 0;
            k131_mx_dec4(w + (size_t) (x / 4) * nb + l, dec + l, 0, kv, f0 && (flags & K131_F_NIB), f0 && (flags & K131_F_E));
            if (nq == 4) k131_mx_dec4(w + (size_t) (x / 4 + 1) * nb + l, dec + l, 2, kv, 0, 0);
        }
        int p = 0;
        for (; p + 2 <= np; p += 2) {
            const int r = 2 * p;
            k131_mx_pairs(dec, panel + (size_t) p * nb, panel + (size_t) (p + 1) * nb, nb, nq,
                          out[r] + x, r + 1 < nrows ? out[r + 1] + x : 0, out[r + 2] + x, r + 3 < nrows ? out[r + 3] + x : 0);
        }
        if (p < np) {
            const int r = 2 * p;
            k131_mx_pairs(dec, panel + (size_t) p * nb, 0, nb, nq, out[r] + x, r + 1 < nrows ? out[r + 1] + x : 0, 0, 0);
        }
    }
}

// mxd dispatch: the fused register path for 1 to 4 rows (one or two row pairs), the decode-once
// scratch path above that. Both give the stock bytes.
static inline void k131_mxd(int n, int nc, const void * W, const k131_pp * panel, int nrows, float * const * out,
                            k131_dec * dec, int flags) {
    if (nrows <= 4) k131_mxd_small(n, nc, W, panel, nrows, out, flags);
    else k131_mxd_big(n, nc, W, panel, nrows, out, dec, flags);
}

// ------------------------------------------------------------------------------------------ q8t
// Drop-in for ggml_gemm_q8_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc): nr % 4 == 0, nc % 4 == 0.
static inline void k131_q8t(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, int flags) {
    const int nb = n / 32;
    const k131_q80x4 * wb = (const k131_q80x4 *) vx;
    for (int y = 0; y < nr; y += 4) {
        const k131_q80x4 * ab = (const k131_q80x4 *) vy + (size_t) (y / 4) * nb;
        int x = 0;
        for (; x + 8 <= nc; x += 8) {
            const k131_q80x4 * b0 = wb + (size_t) (x / 4) * nb, * b1 = b0 + nb;
            float32x4_t acc[8];   // [pair p][group g][colpair h] = acc[p*4 + g*2 + h]
            for (int i = 0; i < 8; i++) acc[i] = vdupq_n_f32(0.0f);
            for (int l = 0; l < nb; l++) {
                int32x4_t t[8];
                for (int i = 0; i < 8; i++) t[i] = vdupq_n_s32(0);
                for (int c = 0; c < 4; c++) {
                    const int8x16_t a01 = vld1q_s8(ab[l].qs + 32 * c), a23 = vld1q_s8(ab[l].qs + 32 * c + 16);
                    int8x16_t w00 = vld1q_s8(b0[l].qs + 32 * c), w01 = vld1q_s8(b0[l].qs + 32 * c + 16);
                    const int8x16_t w10 = vld1q_s8(b1[l].qs + 32 * c), w11 = vld1q_s8(b1[l].qs + 32 * c + 16);
                    if ((flags & K131_F_Q8W) && x == 0 && l == 0 && c == 0) w00 = veorq_s8(w00, vsetq_lane_s8(1, vdupq_n_s8(0), 0));
                    t[0] = vmmlaq_s32(t[0], a01, w00); t[1] = vmmlaq_s32(t[1], a01, w01);
                    t[2] = vmmlaq_s32(t[2], a01, w10); t[3] = vmmlaq_s32(t[3], a01, w11);
                    t[4] = vmmlaq_s32(t[4], a23, w00); t[5] = vmmlaq_s32(t[5], a23, w01);
                    t[6] = vmmlaq_s32(t[6], a23, w10); t[7] = vmmlaq_s32(t[7], a23, w11);
                }
                const float32x4_t ad = vcvt_f32_f16(vld1_f16((const __fp16 *) ab[l].d));
                const float32x4_t av01 = vzip1q_f32(ad, ad), av23 = vzip2q_f32(ad, ad);   // {a0,a0,a1,a1}, {a2,a2,a3,a3}
                float32x4_t bd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) b0[l].d));
                const float32x4_t bd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) b1[l].d));
                if ((flags & K131_F_Q8D) && x == 0 && l == 0) bd0 = vsetq_lane_f32(vgetq_lane_f32(bd0, 1) * 2.0f, bd0, 1);
                const float32x4_t bv[4] = {vcombine_f32(vget_low_f32(bd0), vget_low_f32(bd0)), vcombine_f32(vget_high_f32(bd0), vget_high_f32(bd0)),
                                           vcombine_f32(vget_low_f32(bd1), vget_low_f32(bd1)), vcombine_f32(vget_high_f32(bd1), vget_high_f32(bd1))};
                for (int i = 0; i < 4; i++) {
                    acc[i]     = vfmaq_f32(acc[i],     vcvtq_f32_s32(t[i]),     vmulq_f32(bv[i], av01));
                    acc[4 + i] = vfmaq_f32(acc[4 + i], vcvtq_f32_s32(t[4 + i]), vmulq_f32(bv[i], av23));
                }
            }
            for (int p = 0; p < 2; p++) for (int g = 0; g < 2; g++) {
                const float64x2_t A = vreinterpretq_f64_f32(acc[p * 4 + g * 2]), B = vreinterpretq_f64_f32(acc[p * 4 + g * 2 + 1]);
                vst1q_f32(s + (size_t) (y + 2 * p) * bs + x + 4 * g, vreinterpretq_f32_f64(vzip1q_f64(A, B)));
                vst1q_f32(s + (size_t) (y + 2 * p + 1) * bs + x + 4 * g, vreinterpretq_f32_f64(vzip2q_f64(A, B)));
            }
        }
        for (; x < nc; x += 4) {   // 4-column tail: same fold, one weight group
            const k131_q80x4 * b0 = wb + (size_t) (x / 4) * nb;
            float32x4_t acc[4];
            for (int i = 0; i < 4; i++) acc[i] = vdupq_n_f32(0.0f);
            for (int l = 0; l < nb; l++) {
                int32x4_t t[4];
                for (int i = 0; i < 4; i++) t[i] = vdupq_n_s32(0);
                for (int c = 0; c < 4; c++) {
                    const int8x16_t a01 = vld1q_s8(ab[l].qs + 32 * c), a23 = vld1q_s8(ab[l].qs + 32 * c + 16);
                    const int8x16_t w00 = vld1q_s8(b0[l].qs + 32 * c), w01 = vld1q_s8(b0[l].qs + 32 * c + 16);
                    t[0] = vmmlaq_s32(t[0], a01, w00); t[1] = vmmlaq_s32(t[1], a01, w01);
                    t[2] = vmmlaq_s32(t[2], a23, w00); t[3] = vmmlaq_s32(t[3], a23, w01);
                }
                const float32x4_t ad = vcvt_f32_f16(vld1_f16((const __fp16 *) ab[l].d));
                const float32x4_t av01 = vzip1q_f32(ad, ad), av23 = vzip2q_f32(ad, ad);
                const float32x4_t bd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) b0[l].d));
                const float32x4_t bl = vcombine_f32(vget_low_f32(bd0), vget_low_f32(bd0)), bh = vcombine_f32(vget_high_f32(bd0), vget_high_f32(bd0));
                acc[0] = vfmaq_f32(acc[0], vcvtq_f32_s32(t[0]), vmulq_f32(bl, av01));
                acc[1] = vfmaq_f32(acc[1], vcvtq_f32_s32(t[1]), vmulq_f32(bh, av01));
                acc[2] = vfmaq_f32(acc[2], vcvtq_f32_s32(t[2]), vmulq_f32(bl, av23));
                acc[3] = vfmaq_f32(acc[3], vcvtq_f32_s32(t[3]), vmulq_f32(bh, av23));
            }
            for (int p = 0; p < 2; p++) {
                const float64x2_t A = vreinterpretq_f64_f32(acc[p * 2]), B = vreinterpretq_f64_f32(acc[p * 2 + 1]);
                vst1q_f32(s + (size_t) (y + 2 * p) * bs + x, vreinterpretq_f32_f64(vzip1q_f64(A, B)));
                vst1q_f32(s + (size_t) (y + 2 * p + 1) * bs + x, vreinterpretq_f32_f64(vzip2q_f64(A, B)));
            }
        }
    }
}
