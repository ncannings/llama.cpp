// Job 128 kernels, copied VERBATIM from the tested source of a standalone harness (not part of this repository) except
// for the type definitions, which ggml provides, and the include names. Do not edit here.
// Job 128 kernels: the Q6_K and TQ2_0 GEMMs at 64 users.
//
// Hypothesis tested: the shipped Q6_K (q6r8) and TQ2_0 GEMMs lose most of their cycles to work
// that is not SMMLA (unpacking, per-sub-block scale handling, spills, the per-block fold) and to
// re-streaming each weight byte from L2 once per activation panel pass; a kernel that decodes each
// weight superblock once into an L1 scratch and runs every activation panel against it removes
// both, with bit-identical output.
// Ablation: every kernel here is selected at run time by name, and the copies of the shipped
// kernels take compile-time flags that remove one piece of work each (see F_* below), so each
// ladder rung is the real kernel code with exactly one thing taken out. Hand-written NEON
// intrinsics, no framework, because the point is to control exactly which instructions run.
//
// Identity: every integer sum is exact (int32 arithmetic, no overflow for Q6_K: at most
// 16 x 32 x 128 x 128 x 16 = 1.3e8; TQ2_0: 256 x 2 x 128), so reordering integer additions or
// starting an accumulator at -bsum instead of subtracting bsum later gives the same integers.
// Each output's float sequence (scale product, conversion, multiply, add or fused multiply-add,
// superblock order b = 0..nb-1) is exactly the shipped kernel's; only the lane placement differs
// (2x2 SMMLA tile layout instead of row layout), which is data movement.
#pragma once
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

#ifndef QK_K
#define QK_K 256
typedef uint16_t ggml_half;
typedef struct { float d[4]; int8_t qs[QK_K * 4]; int16_t bsums[QK_K / 4]; } block_q8_Kx4;
#endif
// (in ggml, block_q6_Kx8, block_tq2_0x8 and block_q8_Kx4 come from repack.h, same layouts)
static_assert(sizeof(block_q6_Kx8) == 1680, "q6_Kx8 layout");
static_assert(sizeof(block_tq2_0x8) == 528, "tq2_0x8 layout");

// ablation flags (compile-time constants at every call site; the compiler specialises)
enum { F_ACT = 1,      // activations L1-resident: every panel and superblock reads panel 0 (1) block 0
       F_W = 2,        // weights L1-resident: every column block and superblock reads block (0, 0)
       F_UNPACK = 4,   // unpacking replaced by the raw loaded bytes (loads kept)
       F_SCALE = 8,    // Q6_K sub-block scale work removed: SMMLA straight into the accumulators
       F_FOLD = 16,    // per-superblock float fold removed: integer sums kept across blocks, folded once
       F_STORE = 32,   // final stores removed (values kept live by an empty asm)
       F_FAULT = 64,   // DELIBERATE FAULT for the identity test
       F_LDASM = 128,  // tqda/tqdab: the multi-register-load inner block (tqd_ld_asm.h) instead of tqd_asm.h
       F_PF = 256 };   // tqd/q6aa: software prefetch of the next panel's activation superblock (job 128c)

#define AI static inline __attribute__((always_inline))
#define KEEP(v) __asm__ volatile("" :: "w"(v))

// ============================================================ Q6_K: copy of the shipped r8 (job 124)
AI void q6c_unpack(const block_q6_Kx8 * q6, int half, int sb, int8x16_t w[4][4], const int fl) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f), mask_lo = vdupq_n_u8(0x03), mask_hi = vdupq_n_u8(0x30);
    const int8x16_t m32s = vdupq_n_s8(32);
    const uint8_t * ql_base = q6->ql + half * 512;
    const uint8_t * qh_base = q6->qh + half * 256;
    const int ql_off_base = sb * QK_K / 2, qh_off_base = (sb * QK_K / 2) & 255;
    for (int cp = 0; cp < 4; cp++) {
        const uint8x16_t l0 = vld1q_u8(ql_base + ql_off_base + 16 * cp), l1 = vld1q_u8(ql_base + ql_off_base + 64 + 16 * cp);
        uint8x16_t h0 = vld1q_u8(qh_base + qh_off_base + 16 * cp), h1 = vld1q_u8(qh_base + qh_off_base + 64 + 16 * cp);
        if (fl & F_UNPACK) {
            w[cp][0] = vreinterpretq_s8_u8(l0); w[cp][1] = vreinterpretq_s8_u8(l1);
            w[cp][2] = vreinterpretq_s8_u8(h0); w[cp][3] = vreinterpretq_s8_u8(h1);
            continue;
        }
        if (sb > 1) { h0 = vshrq_n_u8(h0, 2); h1 = vshrq_n_u8(h1, 2); }
        const uint8x16_t hh0 = vandq_u8(h0, mask_hi), hh1 = vandq_u8(h1, mask_hi);
        w[cp][0] = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l0, m4b), vandq_u8(h0, mask_lo), 4)), m32s);
        w[cp][1] = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l1, m4b), vandq_u8(h1, mask_lo), 4)), m32s);
        w[cp][2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), hh0)), m32s);
        w[cp][3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), hh1)), m32s);
    }
}
AI void q6c_panel(const block_q8_Kx4 * q8, int half, int sb, const int16_t * q6_scales, int8x16_t w[4][4], int32x4_t acc[8], const int fl) {
    const int8_t * q8_base_l = q8->qs + half * 512 + sb * 64;
    const int8_t * q8_base_h = q8->qs + half * 512 + 256 + sb * 64;
    int8x16_t l01[2], l23[2], h01[2], h23[2];
    for (int i = 0; i < 2; i++) {
        l01[i] = vld1q_s8(q8_base_l + i * 32); l23[i] = vld1q_s8(q8_base_l + i * 32 + 16);
        h01[i] = vld1q_s8(q8_base_h + i * 32); h23[i] = vld1q_s8(q8_base_h + i * 32 + 16);
    }
    for (int cp = 0; cp < 4; cp++) {
        if (fl & F_SCALE) {
            acc[cp] = vmmlaq_s32(acc[cp], w[cp][0], l01[0]); acc[cp] = vmmlaq_s32(acc[cp], w[cp][1], l01[1]);
            acc[cp] = vmmlaq_s32(acc[cp], w[cp][2], h01[0]); acc[cp] = vmmlaq_s32(acc[cp], w[cp][3], h01[1]);
            acc[cp + 4] = vmmlaq_s32(acc[cp + 4], w[cp][0], l23[0]); acc[cp + 4] = vmmlaq_s32(acc[cp + 4], w[cp][1], l23[1]);
            acc[cp + 4] = vmmlaq_s32(acc[cp + 4], w[cp][2], h23[0]); acc[cp + 4] = vmmlaq_s32(acc[cp + 4], w[cp][3], h23[1]);
            continue;
        }
        int32x4_t a0l = vmmlaq_s32(vdupq_n_s32(0), w[cp][0], l01[0]); a0l = vmmlaq_s32(a0l, w[cp][1], l01[1]);
        int32x4_t a0h = vmmlaq_s32(vdupq_n_s32(0), w[cp][2], h01[0]); a0h = vmmlaq_s32(a0h, w[cp][3], h01[1]);
        int32x4_t a1l = vmmlaq_s32(vdupq_n_s32(0), w[cp][0], l23[0]); a1l = vmmlaq_s32(a1l, w[cp][1], l23[1]);
        int32x4_t a1h = vmmlaq_s32(vdupq_n_s32(0), w[cp][2], h23[0]); a1h = vmmlaq_s32(a1h, w[cp][3], h23[1]);
        const int il = half * 8 + sb, ih = half * 8 + sb + 4;
        const int32x4_t sl = { q6_scales[il * 8 + cp * 2], q6_scales[il * 8 + cp * 2], q6_scales[il * 8 + cp * 2 + 1], q6_scales[il * 8 + cp * 2 + 1] };
        const int32x4_t sh = { q6_scales[ih * 8 + cp * 2], q6_scales[ih * 8 + cp * 2], q6_scales[ih * 8 + cp * 2 + 1], q6_scales[ih * 8 + cp * 2 + 1] };
        acc[cp]     = vmlaq_s32(acc[cp], a0l, sl);     acc[cp]     = vmlaq_s32(acc[cp], a0h, sh);
        acc[cp + 4] = vmlaq_s32(acc[cp + 4], a1l, sl); acc[cp + 4] = vmlaq_s32(acc[cp + 4], a1h, sh);
    }
}
AI void q6c_fold(const block_q6_Kx8 * q6, const block_q8_Kx4 * q8, int32x4_t acc[8], float32x4_t acc_f32[8]) {
    for (int i = 0; i < 8; i++) { int32x2x2_t aux = vzip_s32(vget_low_s32(acc[i]), vget_high_s32(acc[i])); acc[i] = vcombine_s32(aux.val[0], aux.val[1]); }
    int32x4_t r[8] = {
        vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1])),  vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3])),
        vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1])), vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3])),
        vcombine_s32(vget_low_s32(acc[4]), vget_low_s32(acc[5])),  vcombine_s32(vget_low_s32(acc[6]), vget_low_s32(acc[7])),
        vcombine_s32(vget_high_s32(acc[4]), vget_high_s32(acc[5])), vcombine_s32(vget_high_s32(acc[6]), vget_high_s32(acc[7])),
    };
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
        float32x4_t q8_d = vdupq_n_f32(q8->d[i]);
        float32x4_t q6_d = vcvt_f32_f16(vld1_f16((const __fp16 *) (q6->d + j * 4)));
        const float32x4_t scale = vmulq_f32(q6_d, q8_d);
        acc_f32[2 * i + j] = vmlaq_f32(acc_f32[2 * i + j], vcvtq_f32_s32(r[2 * i + j]), scale);   // as shipped (FMUL then FADD)
    }
}
AI void q6c_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    for (int y = 0; y < np; y += 2) {
        const int two = y + 1 < np;
        const block_q8_Kx4 * qa = (const block_q8_Kx4 *) vy + (size_t) ((fl & F_ACT) ? 0 : y) * nb;
        const block_q8_Kx4 * qb = two ? qa + nb : qa;
        for (int x = 0; x < nc / 8; x++) {
            const block_q6_Kx8 * q6 = (const block_q6_Kx8 *) vx + (size_t) ((fl & F_W) ? 0 : x) * nb;
            float32x4_t fa[8], fb[8];
            int32x4_t aa[8], ab[8];
            for (int i = 0; i < 8; i++) { fa[i] = vdupq_n_f32(0); fb[i] = vdupq_n_f32(0); aa[i] = vdupq_n_s32(0); ab[i] = vdupq_n_s32(0); }
            for (int b = 0; b < nb; b++) {
                const int bw = (fl & F_W) ? 0 : b, ba = (fl & F_ACT) ? 0 : b;
                if (!(fl & F_FOLD)) for (int i = 0; i < 8; i++) { aa[i] = vdupq_n_s32(0); ab[i] = vdupq_n_s32(0); }
                int16_t q6_scales[16 * 8];
                if (!(fl & F_SCALE)) for (int i = 0; i < 16; ++i) vst1q_s16(q6_scales + i * 8, vmovl_s8(vld1_s8(q6[bw].scales + i * 8)));
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < QK_K / 64; sb++) {
                    int8x16_t w[4][4];
                    q6c_unpack(&q6[bw], half, sb, w, fl);
                    q6c_panel(&qa[ba], half, sb, q6_scales, w, aa, fl);
                    if ((fl & F_FAULT) && two && x == 0 && b == 0 && half == 1 && sb == 3) w[2][1] = vaddq_s8(w[2][1], vdupq_n_s8(1));
                    if (two) q6c_panel(&qb[ba], half, sb, q6_scales, w, ab, fl);
                }
                if (!(fl & F_FOLD)) { q6c_fold(&q6[bw], &qa[ba], aa, fa); if (two) q6c_fold(&q6[bw], &qb[ba], ab, fb); }
            }
            if (fl & F_FOLD) { q6c_fold(&q6[0], &qa[0], aa, fa); if (two) q6c_fold(&q6[0], &qb[0], ab, fb); }
            for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
                if (fl & F_STORE) { KEEP(fa[2 * i + j]); if (two) KEEP(fb[2 * i + j]); continue; }
                vst1q_f32(s + (size_t) (y * 4 + i) * bs + x * 8 + j * 4, fa[2 * i + j]);
                if (two) vst1q_f32(s + (size_t) ((y + 1) * 4 + i) * bs + x * 8 + j * 4, fb[2 * i + j]);
            }
        }
    }
}

// ============================================================ TQ2_0: copy of the shipped 4-row kernel
AI int8x16_t tq_c0(uint8x16_t v, uint8x16_t m3) { return vreinterpretq_s8_u8(vandq_u8(v, m3)); }
AI int8x16_t tq_c2(uint8x16_t v, uint8x16_t m3) { return vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 2), m3)); }
AI int8x16_t tq_c4(uint8x16_t v, uint8x16_t m3) { return vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 4), m3)); }
AI int8x16_t tq_c6(uint8x16_t v) { return vreinterpretq_s8_u8(vshrq_n_u8(v, 6)); }
// the shipped per-token bsum totals (tq2_0_q8_Kx4_bsum), lanes = tokens 0..3
AI int32x4_t tq_bsum(const block_q8_Kx4 * q8) {
    int16x8_t lo = vld1q_s16(q8->bsums), hi = vld1q_s16(q8->bsums + 8);
    for (int g = 1; g < 4; g++) { lo = vaddq_s16(lo, vld1q_s16(q8->bsums + 16 * g)); hi = vaddq_s16(hi, vld1q_s16(q8->bsums + 16 * g + 8)); }
    return vpaddlq_s16(vpaddq_s16(lo, hi));
}
#define TQ_PLANE(CF, Q)                                                                      \
    { const int8x16_t q01 = vld1q_s8(q8_base + (Q) * 128), q23 = vld1q_s8(q8_base + (Q) * 128 + 16); \
      const int8x16_t c0 = (fl & F_UNPACK) ? vreinterpretq_s8_u8(w0) : CF(w0);                  \
      const int8x16_t c1 = (fl & F_UNPACK) ? vreinterpretq_s8_u8(w1) : CF(w1);                  \
      const int8x16_t c2 = (fl & F_UNPACK) ? vreinterpretq_s8_u8(w2) : CF(w2);                  \
      const int8x16_t c3 = (fl & F_UNPACK) ? vreinterpretq_s8_u8(w3) : CF(w3);                  \
      acc[0] = vmmlaq_s32(acc[0], c0, q01); acc[1] = vmmlaq_s32(acc[1], c1, q01);               \
      acc[2] = vmmlaq_s32(acc[2], c2, q01); acc[3] = vmmlaq_s32(acc[3], c3, q01);               \
      acc[4] = vmmlaq_s32(acc[4], c0, q23); acc[5] = vmmlaq_s32(acc[5], c1, q23);               \
      acc[6] = vmmlaq_s32(acc[6], c2, q23); acc[7] = vmmlaq_s32(acc[7], c3, q23); }
#define CF0(v) tq_c0(v, m3)
#define CF2(v) tq_c2(v, m3)
#define CF4(v) tq_c4(v, m3)
#define CF6(v) tq_c6(v)
AI void tqc_fold(const block_tq2_0x8 * tq, const block_q8_Kx4 * q8, int32x4_t acc[8], float32x4_t acc_f32[8]) {
    for (int i = 0; i < 8; i++) { int32x2x2_t aux = vzip_s32(vget_low_s32(acc[i]), vget_high_s32(acc[i])); acc[i] = vcombine_s32(aux.val[0], aux.val[1]); }
    const int32x4_t sumi[8] = {
        vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1])), vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3])),
        vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1])), vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3])),
        vcombine_s32(vget_low_s32(acc[4]), vget_low_s32(acc[5])), vcombine_s32(vget_low_s32(acc[6]), vget_low_s32(acc[7])),
        vcombine_s32(vget_high_s32(acc[4]), vget_high_s32(acc[5])), vcombine_s32(vget_high_s32(acc[6]), vget_high_s32(acc[7])),
    };
    int32_t bsum[4]; vst1q_s32(bsum, tq_bsum(q8));
    const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const __fp16 *) tq->d)), d1 = vcvt_f32_f16(vld1_f16((const __fp16 *) tq->d + 4));
    for (int m = 0; m < 4; m++) {
        const float32x4_t q8_d = vdupq_n_f32(q8->d[m]); const int32x4_t bm = vdupq_n_s32(bsum[m]);
        acc_f32[2 * m]     = vfmaq_f32(acc_f32[2 * m],     vmulq_f32(d0, q8_d), vcvtq_f32_s32(vsubq_s32(sumi[2 * m], bm)));
        acc_f32[2 * m + 1] = vfmaq_f32(acc_f32[2 * m + 1], vmulq_f32(d1, q8_d), vcvtq_f32_s32(vsubq_s32(sumi[2 * m + 1], bm)));
    }
}
AI void tqc_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K;
    const uint8x16_t m3 = vdupq_n_u8(3);
    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * q8_ptr = (const block_q8_Kx4 *) vy + (size_t) ((fl & F_ACT) ? 0 : y) * nb;
        for (int x = 0; x < nc / 8; x++) {
            const block_tq2_0x8 * tq_ptr = (const block_tq2_0x8 *) vx + (size_t) ((fl & F_W) ? 0 : x) * nb;
            float32x4_t acc_f32[8]; int32x4_t acc[8];
            for (int i = 0; i < 8; i++) { acc_f32[i] = vdupq_n_f32(0); acc[i] = vdupq_n_s32(0); }
            for (int b = 0; b < nb; b++) {
                const int bw = (fl & F_W) ? 0 : b, ba = (fl & F_ACT) ? 0 : b;
                if (!(fl & F_FOLD)) for (int i = 0; i < 8; i++) acc[i] = vdupq_n_s32(0);
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const uint8_t * tq_base = tq_ptr[bw].qs + (h * 4 + k) * 64;
                    uint8x16_t w0 = vld1q_u8(tq_base), w1 = vld1q_u8(tq_base + 16), w2 = vld1q_u8(tq_base + 32), w3 = vld1q_u8(tq_base + 48);
                    if ((fl & F_FAULT) && y == 1 && x == 0 && b == 0 && h == 1 && k == 2) w1 = vaddq_u8(w1, vdupq_n_u8(1));
                    const int8_t * q8_base = q8_ptr[ba].qs + (h * 16 + k) * 32;
                    TQ_PLANE(CF0, 0) TQ_PLANE(CF2, 1) TQ_PLANE(CF4, 2) TQ_PLANE(CF6, 3)
                }
                if (!(fl & F_FOLD)) tqc_fold(&tq_ptr[bw], &q8_ptr[ba], acc, acc_f32);
            }
            if (fl & F_FOLD) tqc_fold(&tq_ptr[0], &q8_ptr[0], acc, acc_f32);
            for (int m = 0; m < 4; m++) {
                if (fl & F_STORE) { KEEP(acc_f32[2 * m]); KEEP(acc_f32[2 * m + 1]); continue; }
                float * dst = s + (size_t) (y * 4 + m) * bs + x * 8;
                vst1q_f32(dst, acc_f32[2 * m]); vst1q_f32(dst + 4, acc_f32[2 * m + 1]);
            }
        }
    }
}

// ============================================================ shared: tile-layout helpers
// A 2x2 SMMLA tile vmmlaq_s32(acc, W, Q) with W = column pair (c0, c1) and Q = row pair (r0, r1)
// holds lanes (c0 r0, c0 r1, c1 r0, c1 r1). Column scale tiles are (d c0, d c0, d c1, d c1);
// row scale tiles are (d r0, d r1, d r0, d r1).
AI void col_tiles(const ggml_half * d, float32x4_t t[4]) {
    const float32x4_t lo = vcvt_f32_f16(vld1_f16((const __fp16 *) d)), hi = vcvt_f32_f16(vld1_f16((const __fp16 *) d + 4));
    t[0] = vzip1q_f32(lo, lo); t[1] = vzip2q_f32(lo, lo); t[2] = vzip1q_f32(hi, hi); t[3] = vzip2q_f32(hi, hi);
}
AI void row_tiles(const float * d4, float32x4_t t[2]) {
    const float32x4_t d = vld1q_f32(d4);
    t[0] = vcombine_f32(vget_low_f32(d), vget_low_f32(d)); t[1] = vcombine_f32(vget_high_f32(d), vget_high_f32(d));
}
// store the float tiles of one 4-row panel: f[cp * 2 + rp]
AI void store_tiles(float * s, size_t bs, int row0, int x, const float32x4_t f[8]) {
    for (int rp = 0; rp < 2; rp++) {
        float * r0 = s + (size_t) (row0 + 2 * rp) * bs + x * 8, * r1 = r0 + bs;
        vst1q_f32(r0,     vuzp1q_f32(f[0 * 2 + rp], f[1 * 2 + rp])); vst1q_f32(r0 + 4, vuzp1q_f32(f[2 * 2 + rp], f[3 * 2 + rp]));
        vst1q_f32(r1,     vuzp2q_f32(f[0 * 2 + rp], f[1 * 2 + rp])); vst1q_f32(r1 + 4, vuzp2q_f32(f[2 * 2 + rp], f[3 * 2 + rp]));
    }
}

// ============================================================ Q6_K decode-once (q6d)
// Loop nest: column block x outside, superblock b, then every 4-row activation panel p inside.
// Each (x, b) weight superblock is decoded ONCE (the shipped unpack, so identical int8 values)
// into a 2 KB L1 scratch together with a 1 KB int32 scale-tile table, and all nr/4 panels run
// against it: the weights cross from L2 once per matmul instead of once per panel pair, and the
// unpack is paid once per 64 rows instead of once per 8. Float partials for every panel of this
// column block sit in an L1 scratch between superblocks, in superblock order.
AI void q6d_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    float32x4_t rt[np > 0 ? np * nb * 2 : 1];                 // row scale tiles, per panel and superblock
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) row_tiles(q8[(size_t) p * nb + b].d, &rt[(p * nb + b) * 2]);
    float32x4_t facc[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][4][16];                   // [half][sb][cp][j][16]
    alignas(64) int32_t stab[16][4][4];                       // [sub][cp][lane]
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_q6_Kx8 * q6 = (const block_q6_Kx8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                int8x16_t w[4][4]; q6c_unpack(&q6[b], half, sb, w, 0);
                for (int cp = 0; cp < 4; cp++) for (int j = 0; j < 4; j++) vst1q_s8(wsc[half][sb][cp][j], w[cp][j]);
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[1][3][2][1][5] += 1;
            for (int sub = 0; sub < 16; sub++) {
                const int16x8_t s16 = vmovl_s8(vld1_s8(q6[b].scales + sub * 8));
                const int32x4_t lo = vmovl_s16(vget_low_s16(s16)), hi = vmovl_s16(vget_high_s16(s16));
                vst1q_s32(stab[sub][0], vzip1q_s32(lo, lo)); vst1q_s32(stab[sub][1], vzip2q_s32(lo, lo));
                vst1q_s32(stab[sub][2], vzip1q_s32(hi, hi)); vst1q_s32(stab[sub][3], vzip2q_s32(hi, hi));
            }
            float32x4_t ct[4]; col_tiles(q6[b].d, ct);
            for (int p = 0; p < np; p++) {
                const block_q8_Kx4 * qp = q8 + (size_t) p * nb + b;
                int32x4_t acc[8];                             // acc[cp] rows 0,1; acc[cp + 4] rows 2,3
                for (int i = 0; i < 8; i++) acc[i] = vdupq_n_s32(0);
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                    const int8_t * bl = qp->qs + half * 512 + sb * 64, * bh = bl + 256;
                    const int8x16_t l01_0 = vld1q_s8(bl), l23_0 = vld1q_s8(bl + 16), l01_1 = vld1q_s8(bl + 32), l23_1 = vld1q_s8(bl + 48);
                    const int8x16_t h01_0 = vld1q_s8(bh), h23_0 = vld1q_s8(bh + 16), h01_1 = vld1q_s8(bh + 32), h23_1 = vld1q_s8(bh + 48);
                    const int il = half * 8 + sb, ih = il + 4;
                    for (int cp = 0; cp < 4; cp++) {
                        const int8x16_t w0 = vld1q_s8(wsc[half][sb][cp][0]), w1 = vld1q_s8(wsc[half][sb][cp][1]);
                        const int8x16_t w2 = vld1q_s8(wsc[half][sb][cp][2]), w3 = vld1q_s8(wsc[half][sb][cp][3]);
                        const int32x4_t sl = vld1q_s32(stab[il][cp]), sh = vld1q_s32(stab[ih][cp]);
                        int32x4_t a0l = vmmlaq_s32(vdupq_n_s32(0), w0, l01_0); a0l = vmmlaq_s32(a0l, w1, l01_1);
                        int32x4_t a0h = vmmlaq_s32(vdupq_n_s32(0), w2, h01_0); a0h = vmmlaq_s32(a0h, w3, h01_1);
                        int32x4_t a1l = vmmlaq_s32(vdupq_n_s32(0), w0, l23_0); a1l = vmmlaq_s32(a1l, w1, l23_1);
                        int32x4_t a1h = vmmlaq_s32(vdupq_n_s32(0), w2, h23_0); a1h = vmmlaq_s32(a1h, w3, h23_1);
                        acc[cp]     = vmlaq_s32(vmlaq_s32(acc[cp], a0l, sl), a0h, sh);
                        acc[cp + 4] = vmlaq_s32(vmlaq_s32(acc[cp + 4], a1l, sl), a1h, sh);
                    }
                }
                const float32x4_t * r2 = &rt[(p * nb + b) * 2];
                for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++) {
                    const float32x4_t scale = vmulq_f32(ct[cp], r2[rp]);
                    float32x4_t * f = &facc[p * 8 + cp * 2 + rp];
                    *f = vmlaq_f32(*f, vcvtq_f32_s32(acc[cp + 4 * rp]), scale);   // the shipped intrinsic: GCC emits FMUL then FADD, never fused
                }
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}

// ============================================================ TQ2_0 r8: shipped loop nest, two panels share the unpack
// 16 independent accumulators (two 4-row panels), accumulators start at -bsum (tile layout),
// fold in tile layout. Weight bytes still cross from L2 once per panel PAIR (8 times at 64 rows).
AI void tq_nbs(const block_q8_Kx4 * q8, int32x4_t t[2]) {       // -bsum as row tiles
    const int32x4_t nb4 = vnegq_s32(tq_bsum(q8));
    t[0] = vcombine_s32(vget_low_s32(nb4), vget_low_s32(nb4)); t[1] = vcombine_s32(vget_high_s32(nb4), vget_high_s32(nb4));
}
#define TQ2_PLANE(CF, Q)                                                                     \
    { const int8x16_t c0 = CF(w0), c1 = CF(w1), c2 = CF(w2), c3 = CF(w3);                        \
      const int8x16_t a01 = vld1q_s8(qa_base + (Q) * 128), a23 = vld1q_s8(qa_base + (Q) * 128 + 16); \
      A[0] = vmmlaq_s32(A[0], c0, a01); A[1] = vmmlaq_s32(A[1], c1, a01); A[2] = vmmlaq_s32(A[2], c2, a01); A[3] = vmmlaq_s32(A[3], c3, a01); \
      A[4] = vmmlaq_s32(A[4], c0, a23); A[5] = vmmlaq_s32(A[5], c1, a23); A[6] = vmmlaq_s32(A[6], c2, a23); A[7] = vmmlaq_s32(A[7], c3, a23); \
      if (two) { const int8x16_t b01 = vld1q_s8(qb_base + (Q) * 128), b23 = vld1q_s8(qb_base + (Q) * 128 + 16); \
      B[0] = vmmlaq_s32(B[0], c0, b01); B[1] = vmmlaq_s32(B[1], c1, b01); B[2] = vmmlaq_s32(B[2], c2, b01); B[3] = vmmlaq_s32(B[3], c3, b01); \
      B[4] = vmmlaq_s32(B[4], c0, b23); B[5] = vmmlaq_s32(B[5], c1, b23); B[6] = vmmlaq_s32(B[6], c2, b23); B[7] = vmmlaq_s32(B[7], c3, b23); } }
// fold one panel's tile accumulators A[cp + 4 rp] into f[cp * 2 + rp]
AI void tq_fold_tiles(const int32x4_t A[8], const float32x4_t ct[4], const float32x4_t rt[2], float32x4_t f[8]) {
    for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++)
        f[cp * 2 + rp] = vfmaq_f32(f[cp * 2 + rp], vmulq_f32(ct[cp], rt[rp]), vcvtq_f32_s32(A[cp + 4 * rp]));
}
AI void tqr8_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    for (int y = 0; y < np; y += 2) {
        const int two = y + 1 < np;
        const block_q8_Kx4 * qa = q8 + (size_t) y * nb, * qb = two ? qa + nb : qa;
        int32x4_t nbs[nb * 4]; float32x4_t rts[nb * 4];         // per superblock: panel a (2), panel b (2)
        for (int b = 0; b < nb; b++) { tq_nbs(&qa[b], &nbs[b * 4]); tq_nbs(&qb[b], &nbs[b * 4 + 2]); row_tiles(qa[b].d, &rts[b * 4]); row_tiles(qb[b].d, &rts[b * 4 + 2]); }
        for (int x = 0; x < nc / 8; x++) {
            const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + (size_t) x * nb;
            float32x4_t fa[8], fb[8];
            for (int i = 0; i < 8; i++) { fa[i] = vdupq_n_f32(0); fb[i] = vdupq_n_f32(0); }
            for (int b = 0; b < nb; b++) {
                int32x4_t A[8], B[8];
                for (int i = 0; i < 8; i++) { A[i] = nbs[b * 4 + (i >> 2)]; B[i] = nbs[b * 4 + 2 + (i >> 2)]; }
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const uint8_t * tb = tq[b].qs + (h * 4 + k) * 64;
                    uint8x16_t w0 = vld1q_u8(tb), w1 = vld1q_u8(tb + 16), w2 = vld1q_u8(tb + 32), w3 = vld1q_u8(tb + 48);
                    if ((fl & F_FAULT) && two && x == 0 && b == 0 && h == 1 && k == 2) w1 = vaddq_u8(w1, vdupq_n_u8(1));
                    const int8_t * qa_base = qa[b].qs + (h * 16 + k) * 32, * qb_base = qb[b].qs + (h * 16 + k) * 32;
                    TQ2_PLANE(CF0, 0) TQ2_PLANE(CF2, 1) TQ2_PLANE(CF4, 2) TQ2_PLANE(CF6, 3)
                }
                float32x4_t ct[4]; col_tiles(tq[b].d, ct);
                tq_fold_tiles(A, ct, &rts[b * 4], fa);
                if (two) tq_fold_tiles(B, ct, &rts[b * 4 + 2], fb);
            }
            store_tiles(s, bs, y * 4, x, fa);
            if (two) store_tiles(s, bs, (y + 1) * 4, x, fb);
        }
    }
}

// ============================================================ TQ2_0 decode-once (tqd)
// Loop nest as q6d: column block x outside, superblock b, then panel pairs inside. Each (x, b)
// superblock's codes are unpacked ONCE (the shipped shift-and-mask, identical int8 codes 0..2)
// into a 2 KB L1 scratch; every panel pair then runs pure load + SMMLA against it, 16 accumulators.
#define TQD_PLANE(PL)                                                                        \
    { const int8_t * wc = wsc[h][k][PL];                                                     \
      const int8x16_t c0 = vld1q_s8(wc), c1 = vld1q_s8(wc + 16), c2 = vld1q_s8(wc + 32), c3 = vld1q_s8(wc + 48); \
      const int8x16_t a01 = vld1q_s8(qa_base + (PL) * 128), a23 = vld1q_s8(qa_base + (PL) * 128 + 16); \
      A[0] = vmmlaq_s32(A[0], c0, a01); A[1] = vmmlaq_s32(A[1], c1, a01); A[2] = vmmlaq_s32(A[2], c2, a01); A[3] = vmmlaq_s32(A[3], c3, a01); \
      A[4] = vmmlaq_s32(A[4], c0, a23); A[5] = vmmlaq_s32(A[5], c1, a23); A[6] = vmmlaq_s32(A[6], c2, a23); A[7] = vmmlaq_s32(A[7], c3, a23); \
      if (two) { const int8x16_t b01 = vld1q_s8(qb_base + (PL) * 128), b23 = vld1q_s8(qb_base + (PL) * 128 + 16); \
      B[0] = vmmlaq_s32(B[0], c0, b01); B[1] = vmmlaq_s32(B[1], c1, b01); B[2] = vmmlaq_s32(B[2], c2, b01); B[3] = vmmlaq_s32(B[3], c3, b01); \
      B[4] = vmmlaq_s32(B[4], c0, b23); B[5] = vmmlaq_s32(B[5], c1, b23); B[6] = vmmlaq_s32(B[6], c2, b23); B[7] = vmmlaq_s32(B[7], c3, b23); } }
AI void tqd_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    int32x4_t nbs[np > 0 ? np * nb * 2 : 1]; float32x4_t rts[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) { tq_nbs(&q8[(size_t) p * nb + b], &nbs[(p * nb + b) * 2]); row_tiles(q8[(size_t) p * nb + b].d, &rts[(p * nb + b) * 2]); }
    float32x4_t facc[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][64];                      // [h][k][plane][cp * 16]
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            // ladder bound F_UNPACK: decode only the first superblock of the call (weights and unpacking removed)
            if (!(fl & F_UNPACK) || (x == 0 && b == 0)) for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                const uint8_t * tb = tq[b].qs + (h * 4 + k) * 64;
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w = vld1q_u8(tb + 16 * cp);
                    vst1q_s8(wsc[h][k][0] + 16 * cp, tq_c0(w, m3)); vst1q_s8(wsc[h][k][1] + 16 * cp, tq_c2(w, m3));
                    vst1q_s8(wsc[h][k][2] + 16 * cp, tq_c4(w, m3)); vst1q_s8(wsc[h][k][3] + 16 * cp, tq_c6(w));
                }
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[1][2][1][21] += 1;
            float32x4_t ct[4]; col_tiles(tq[b].d, ct);
            for (int p = 0; p < np; p += 2) {
                const int two = p + 1 < np;
                const block_q8_Kx4 * qa = (fl & F_ACT) ? q8 : q8 + (size_t) p * nb + b, * qb = two ? qa + nb : qa;   // F_ACT: panel pair 0, block 0
                int32x4_t A[8], B[8];
                if ((fl & F_PF) && p + 2 < np) {                  // the next pair's two activation superblocks
                    const char * n0 = (const char *) (q8 + (size_t) (p + 2) * nb + b), * n1 = (const char *) (q8 + (size_t) (p + 3 < np ? p + 3 : p + 2) * nb + b);
                    for (int o = 0; o < (int) sizeof(block_q8_Kx4); o += 64) { __builtin_prefetch(n0 + o); __builtin_prefetch(n1 + o); }
                }
                const int32x4_t * na = &nbs[(p * nb + b) * 2], * nbb = &nbs[((two ? p + 1 : p) * nb + b) * 2];
                for (int i = 0; i < 8; i++) { A[i] = na[i >> 2]; B[i] = nbb[i >> 2]; }
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const int8_t * qa_base = qa->qs + (h * 16 + k) * 32, * qb_base = qb->qs + (h * 16 + k) * 32;
                    TQD_PLANE(0) TQD_PLANE(1) TQD_PLANE(2) TQD_PLANE(3)
                }
                if (fl & F_FOLD) { for (int i = 0; i < 8; i++) { KEEP(A[i]); KEEP(B[i]); } continue; }   // ladder bound: fold removed
                tq_fold_tiles(A, ct, &rts[(p * nb + b) * 2], &facc[p * 8]);
                if (two) tq_fold_tiles(B, ct, &rts[((p + 1) * nb + b) * 2], &facc[(p + 1) * 8]);
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}

// ============================================================ TQ2_0 decode-once, hand-scheduled inner block (tqda)
// tqd with the panel-pair inner loop replaced by generated asm (gen128.py -> tqd_asm.h): 16
// accumulators in v0-v15, no spills, next step's loads issued under this step's SMMLAs.
// 512 SMMLA and 256 loads per panel pair and superblock (plus 16 accumulator loads and stores).
#include "j128-tqd_asm.h"
#include "j128-tqd_ld_asm.h"
AI void tqda_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    int32x4_t nbs[np > 0 ? np * nb * 2 : 1]; float32x4_t rts[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) { tq_nbs(&q8[(size_t) p * nb + b], &nbs[(p * nb + b) * 2]); row_tiles(q8[(size_t) p * nb + b].d, &rts[(p * nb + b) * 2]); }
    float32x4_t facc[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][64];
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                const uint8_t * tb = tq[b].qs + (h * 4 + k) * 64;
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w = vld1q_u8(tb + 16 * cp);
                    vst1q_s8(wsc[h][k][0] + 16 * cp, tq_c0(w, m3)); vst1q_s8(wsc[h][k][1] + 16 * cp, tq_c2(w, m3));
                    vst1q_s8(wsc[h][k][2] + 16 * cp, tq_c4(w, m3)); vst1q_s8(wsc[h][k][3] + 16 * cp, tq_c6(w));
                }
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[0][3][2][37] += 1;
            float32x4_t ct[4]; col_tiles(tq[b].d, ct);
            int p = 0;
            for (; p + 1 < np; p += 2) {
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = qa + nb;
                alignas(16) int32x4_t ain[16], aout[16];
                const int32x4_t * na = &nbs[(p * nb + b) * 2], * nbb = &nbs[((p + 1) * nb + b) * 2];
                for (int i = 0; i < 8; i++) { ain[i] = na[i >> 2]; ain[8 + i] = nbb[i >> 2]; }
                if (fl & F_LDASM) tqd_pair_ld_asm(&wsc[0][0][0][0], qa->qs, qb->qs, ain, aout);
                else              tqd_pair_asm(&wsc[0][0][0][0], qa->qs, qb->qs, ain, aout);
                tq_fold_tiles(aout, ct, &rts[(p * nb + b) * 2], &facc[p * 8]);
                tq_fold_tiles(aout + 8, ct, &rts[((p + 1) * nb + b) * 2], &facc[(p + 1) * 8]);
            }
            if (p < np) {                                     // odd trailing panel: the C path
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = qa; const int two = 0;
                int32x4_t A[8], B[8]; const int32x4_t * na = &nbs[(p * nb + b) * 2];
                for (int i = 0; i < 8; i++) { A[i] = na[i >> 2]; B[i] = A[i]; }
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const int8_t * qa_base = qa->qs + (h * 16 + k) * 32, * qb_base = qb->qs + (h * 16 + k) * 32;
                    TQD_PLANE(0) TQD_PLANE(1) TQD_PLANE(2) TQD_PLANE(3)
                }
                (void) B; tq_fold_tiles(A, ct, &rts[(p * nb + b) * 2], &facc[p * 8]);
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}

// ============================================================ superblock-outer variants (q6db, tqdab)
// The same kernels with the loop nest turned: superblock b outside, then every column block x of
// the chunk, then every panel. The activation slice of superblock b for all rows (18.7 KB at 64
// rows) stays in L1 across the whole chunk and each weight superblock is still decoded once and
// read from L2 once; the float partials of the whole chunk (nc/8 x panels x 8 tiles, 78 KB for a
// 304-column chunk) live in a heap scratch between superblocks. Each output's float sequence is
// unchanged (superblock order 0..nb-1).
#include <cstdlib>
AI void q6db_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4, nx = nc / 8;
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    float32x4_t * facc = (float32x4_t *) aligned_alloc(64, sizeof(float32x4_t) * (size_t) (nx * np * 8 > 0 ? nx * np * 8 : 1));
    for (size_t i = 0; i < (size_t) nx * np * 8; i++) facc[i] = vdupq_n_f32(0);
    alignas(64) int8_t wsc[2][4][4][4][16];
    alignas(64) int32_t stab[16][4][4];
    for (int b = 0; b < nb; b++) {
        float32x4_t rt[np > 0 ? np * 2 : 1];
        for (int p = 0; p < np; p++) row_tiles(q8[(size_t) p * nb + b].d, &rt[p * 2]);
        for (int x = 0; x < nx; x++) {
            const block_q6_Kx8 * q6 = (const block_q6_Kx8 *) vx + (size_t) x * nb + b;
            for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                int8x16_t w[4][4]; q6c_unpack(q6, half, sb, w, 0);
                for (int cp = 0; cp < 4; cp++) for (int j = 0; j < 4; j++) vst1q_s8(wsc[half][sb][cp][j], w[cp][j]);
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[0][2][1][3][9] += 1;
            for (int sub = 0; sub < 16; sub++) {
                const int16x8_t s16 = vmovl_s8(vld1_s8(q6->scales + sub * 8));
                const int32x4_t lo = vmovl_s16(vget_low_s16(s16)), hi = vmovl_s16(vget_high_s16(s16));
                vst1q_s32(stab[sub][0], vzip1q_s32(lo, lo)); vst1q_s32(stab[sub][1], vzip2q_s32(lo, lo));
                vst1q_s32(stab[sub][2], vzip1q_s32(hi, hi)); vst1q_s32(stab[sub][3], vzip2q_s32(hi, hi));
            }
            float32x4_t ct[4]; col_tiles(q6->d, ct);
            for (int p = 0; p < np; p++) {
                const block_q8_Kx4 * qp = q8 + (size_t) p * nb + b;
                int32x4_t acc[8];
                for (int i = 0; i < 8; i++) acc[i] = vdupq_n_s32(0);
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                    const int8_t * bl = qp->qs + half * 512 + sb * 64, * bh = bl + 256;
                    const int8x16_t l01_0 = vld1q_s8(bl), l23_0 = vld1q_s8(bl + 16), l01_1 = vld1q_s8(bl + 32), l23_1 = vld1q_s8(bl + 48);
                    const int8x16_t h01_0 = vld1q_s8(bh), h23_0 = vld1q_s8(bh + 16), h01_1 = vld1q_s8(bh + 32), h23_1 = vld1q_s8(bh + 48);
                    const int il = half * 8 + sb, ih = il + 4;
                    for (int cp = 0; cp < 4; cp++) {
                        const int8x16_t w0 = vld1q_s8(wsc[half][sb][cp][0]), w1 = vld1q_s8(wsc[half][sb][cp][1]);
                        const int8x16_t w2 = vld1q_s8(wsc[half][sb][cp][2]), w3 = vld1q_s8(wsc[half][sb][cp][3]);
                        const int32x4_t sl = vld1q_s32(stab[il][cp]), sh = vld1q_s32(stab[ih][cp]);
                        int32x4_t a0l = vmmlaq_s32(vdupq_n_s32(0), w0, l01_0); a0l = vmmlaq_s32(a0l, w1, l01_1);
                        int32x4_t a0h = vmmlaq_s32(vdupq_n_s32(0), w2, h01_0); a0h = vmmlaq_s32(a0h, w3, h01_1);
                        int32x4_t a1l = vmmlaq_s32(vdupq_n_s32(0), w0, l23_0); a1l = vmmlaq_s32(a1l, w1, l23_1);
                        int32x4_t a1h = vmmlaq_s32(vdupq_n_s32(0), w2, h23_0); a1h = vmmlaq_s32(a1h, w3, h23_1);
                        acc[cp]     = vmlaq_s32(vmlaq_s32(acc[cp], a0l, sl), a0h, sh);
                        acc[cp + 4] = vmlaq_s32(vmlaq_s32(acc[cp + 4], a1l, sl), a1h, sh);
                    }
                }
                for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++) {
                    const float32x4_t scale = vmulq_f32(ct[cp], rt[p * 2 + rp]);
                    float32x4_t * f = &facc[((size_t) x * np + p) * 8 + cp * 2 + rp];
                    *f = vmlaq_f32(*f, vcvtq_f32_s32(acc[cp + 4 * rp]), scale);   // the shipped intrinsic: GCC emits FMUL then FADD, never fused
                }
            }
        }
    }
    for (int x = 0; x < nx; x++) for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[((size_t) x * np + p) * 8]);
    free(facc);
}
AI void tqdab_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4, nx = nc / 8;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    float32x4_t * facc = (float32x4_t *) aligned_alloc(64, sizeof(float32x4_t) * (size_t) (nx * np * 8 > 0 ? nx * np * 8 : 1));
    for (size_t i = 0; i < (size_t) nx * np * 8; i++) facc[i] = vdupq_n_f32(0);
    alignas(64) int8_t wsc[2][4][4][64];
    for (int b = 0; b < nb; b++) {
        int32x4_t nbs[np > 0 ? np * 2 : 1]; float32x4_t rts[np > 0 ? np * 2 : 1];
        for (int p = 0; p < np; p++) { tq_nbs(&q8[(size_t) p * nb + b], &nbs[p * 2]); row_tiles(q8[(size_t) p * nb + b].d, &rts[p * 2]); }
        for (int x = 0; x < nx; x++) {
            const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + (size_t) x * nb + b;
            for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                const uint8_t * tb = tq->qs + (h * 4 + k) * 64;
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w = vld1q_u8(tb + 16 * cp);
                    vst1q_s8(wsc[h][k][0] + 16 * cp, tq_c0(w, m3)); vst1q_s8(wsc[h][k][1] + 16 * cp, tq_c2(w, m3));
                    vst1q_s8(wsc[h][k][2] + 16 * cp, tq_c4(w, m3)); vst1q_s8(wsc[h][k][3] + 16 * cp, tq_c6(w));
                }
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[1][0][3][50] += 1;
            float32x4_t ct[4]; col_tiles(tq->d, ct);
            float32x4_t * fx = &facc[(size_t) x * np * 8];
            int p = 0;
            for (; p + 1 < np; p += 2) {
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = qa + nb;
                alignas(16) int32x4_t ain[16], aout[16];
                for (int i = 0; i < 8; i++) { ain[i] = nbs[p * 2 + (i >> 2)]; ain[8 + i] = nbs[(p + 1) * 2 + (i >> 2)]; }
                if (fl & F_LDASM) tqd_pair_ld_asm(&wsc[0][0][0][0], qa->qs, qb->qs, ain, aout);
                else              tqd_pair_asm(&wsc[0][0][0][0], qa->qs, qb->qs, ain, aout);
                tq_fold_tiles(aout, ct, &rts[p * 2], &fx[p * 8]);
                tq_fold_tiles(aout + 8, ct, &rts[(p + 1) * 2], &fx[(p + 1) * 8]);
            }
            if (p < np) {
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = qa; const int two = 0;
                int32x4_t A[8], B[8];
                for (int i = 0; i < 8; i++) { A[i] = nbs[p * 2 + (i >> 2)]; B[i] = A[i]; }
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const int8_t * qa_base = qa->qs + (h * 16 + k) * 32, * qb_base = qb->qs + (h * 16 + k) * 32;
                    TQD_PLANE(0) TQD_PLANE(1) TQD_PLANE(2) TQD_PLANE(3)
                }
                (void) B; tq_fold_tiles(A, ct, &rts[p * 2], &fx[p * 8]);
            }
        }
    }
    for (int x = 0; x < nx; x++) for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[((size_t) x * np + p) * 8]);
    free(facc);
}

// ============================================================ Q6_K decode-once with summation by parts (q6a)
// The shipped Q6_K accumulation, per output tile and superblock, is acc = sum_k s_k t_k over the
// 16 sub-blocks (t_k = two SMMLAs from a zeroed temporary, s_k the sub-block scale). Summation by
// parts gives the same integer with no zeroing: keep ONE running SMMLA accumulator T per tile
// (T_k = t_1 + ... + t_k) and add d_k T_k after each sub-block, with d_k = s_k - s_(k+1) and
// s_17 = 0. Then sum_k d_k T_k = sum_j t_j sum_(k >= j) (s_k - s_(k+1)) = sum_j s_j t_j. Every
// step is int32 arithmetic mod 2^32 and the true sum fits in int32 (see the top of this file), so
// the result is the same integer even where an intermediate wraps. Per two SMMLAs: one MLA and no
// MOVI (the shipped structure spends a MOVI and an MLA). The d_k tiles are built once per (x, b)
// with the decoded weights and shared by every panel.
AI void q6a_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    float32x4_t rt[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) row_tiles(q8[(size_t) p * nb + b].d, &rt[(p * nb + b) * 2]);
    float32x4_t facc[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][4][16];                   // [half][sb][cp][j][16]
    alignas(64) int32_t dtab[16][4][4];                       // [k][cp][lane], k in processing order
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_q6_Kx8 * q6 = (const block_q6_Kx8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                int8x16_t w[4][4]; q6c_unpack(&q6[b], half, sb, w, 0);
                for (int cp = 0; cp < 4; cp++) for (int j = 0; j < 4; j++) vst1q_s8(wsc[half][sb][cp][j], w[cp][j]);
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[1][1][0][2][11] += 1;
            {   // scale tiles in processing order: k = 2 (half * 4 + sb) is sub il, k + 1 is sub ih
                int32x4_t st[16][4];
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                    const int k = 2 * (half * 4 + sb), il = half * 8 + sb, ih = il + 4;
                    const int subs[2] = {il, ih};
                    for (int e = 0; e < 2; e++) {
                        const int16x8_t s16 = vmovl_s8(vld1_s8(q6[b].scales + subs[e] * 8));
                        const int32x4_t lo = vmovl_s16(vget_low_s16(s16)), hi = vmovl_s16(vget_high_s16(s16));
                        st[k + e][0] = vzip1q_s32(lo, lo); st[k + e][1] = vzip2q_s32(lo, lo);
                        st[k + e][2] = vzip1q_s32(hi, hi); st[k + e][3] = vzip2q_s32(hi, hi);
                    }
                }
                for (int k = 0; k < 16; k++) for (int cp = 0; cp < 4; cp++)
                    vst1q_s32(dtab[k][cp], k < 15 ? vsubq_s32(st[k][cp], st[k + 1][cp]) : st[k][cp]);
            }
            float32x4_t ct[4]; col_tiles(q6[b].d, ct);
            for (int p = 0; p < np; p++) {
                const block_q8_Kx4 * qp = q8 + (size_t) p * nb + b;
                int32x4_t T[8], acc[8];                       // tile (cp, rp) at [cp + 4 rp]
                for (int i = 0; i < 8; i++) { T[i] = vdupq_n_s32(0); acc[i] = vdupq_n_s32(0); }
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                    const int8_t * bl = qp->qs + half * 512 + sb * 64, * bh = bl + 256;
                    const int8x16_t l01_0 = vld1q_s8(bl), l23_0 = vld1q_s8(bl + 16), l01_1 = vld1q_s8(bl + 32), l23_1 = vld1q_s8(bl + 48);
                    const int8x16_t h01_0 = vld1q_s8(bh), h23_0 = vld1q_s8(bh + 16), h01_1 = vld1q_s8(bh + 32), h23_1 = vld1q_s8(bh + 48);
                    const int k = 2 * (half * 4 + sb);
                    for (int cp = 0; cp < 4; cp++) {
                        const int8x16_t w0 = vld1q_s8(wsc[half][sb][cp][0]), w1 = vld1q_s8(wsc[half][sb][cp][1]);
                        const int8x16_t w2 = vld1q_s8(wsc[half][sb][cp][2]), w3 = vld1q_s8(wsc[half][sb][cp][3]);
                        const int32x4_t dl = vld1q_s32(dtab[k][cp]), dh = vld1q_s32(dtab[k + 1][cp]);
                        T[cp]     = vmmlaq_s32(vmmlaq_s32(T[cp], w0, l01_0), w1, l01_1);
                        T[cp + 4] = vmmlaq_s32(vmmlaq_s32(T[cp + 4], w0, l23_0), w1, l23_1);
                        acc[cp] = vmlaq_s32(acc[cp], T[cp], dl); acc[cp + 4] = vmlaq_s32(acc[cp + 4], T[cp + 4], dl);
                        T[cp]     = vmmlaq_s32(vmmlaq_s32(T[cp], w2, h01_0), w3, h01_1);
                        T[cp + 4] = vmmlaq_s32(vmmlaq_s32(T[cp + 4], w2, h23_0), w3, h23_1);
                        acc[cp] = vmlaq_s32(acc[cp], T[cp], dh); acc[cp + 4] = vmlaq_s32(acc[cp + 4], T[cp + 4], dh);
                    }
                }
                const float32x4_t * r2 = &rt[(p * nb + b) * 2];
                for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++) {
                    const float32x4_t scale = vmulq_f32(ct[cp], r2[rp]);
                    float32x4_t * f = &facc[p * 8 + cp * 2 + rp];
                    *f = vmlaq_f32(*f, vcvtq_f32_s32(acc[cp + 4 * rp]), scale);
                }
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}

// ============================================================ q6a with the panel block in hand-written asm (q6aa)
// Same arithmetic as q6a; the panel block is gen128.py's q6a_asm.h (no register moves: the running
// tiles T stay in v0-v7 and the MLAs read them in place). Scale differences are stored per step
// and column pair as [dl, dh] so one LDP fetches both.
#include "j128-q6a_asm.h"
AI void q6aa_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    float32x4_t rt[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) row_tiles(q8[(size_t) p * nb + b].d, &rt[(p * nb + b) * 2]);
    float32x4_t facc[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][4][16];                   // [half][sb][cp][j][16]
    alignas(64) int32_t dt2[8][4][2][4];                      // [step][cp][l, h][lane]
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_q6_Kx8 * q6 = (const block_q6_Kx8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            // ladder bound F_UNPACK: decode (and the scale-difference table) only for the call's first superblock
            if (!(fl & F_UNPACK) || (x == 0 && b == 0)) for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                int8x16_t w[4][4]; q6c_unpack(&q6[b], half, sb, w, 0);
                for (int cp = 0; cp < 4; cp++) for (int j = 0; j < 4; j++) vst1q_s8(wsc[half][sb][cp][j], w[cp][j]);
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[0][1][3][0][7] += 1;
            if (!(fl & F_UNPACK) || (x == 0 && b == 0)) {
                int32x4_t st[16][4];
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                    const int k = 2 * (half * 4 + sb), il = half * 8 + sb, ih = il + 4;
                    const int subs[2] = {il, ih};
                    for (int e = 0; e < 2; e++) {
                        const int16x8_t s16 = vmovl_s8(vld1_s8(q6[b].scales + subs[e] * 8));
                        const int32x4_t lo = vmovl_s16(vget_low_s16(s16)), hi = vmovl_s16(vget_high_s16(s16));
                        st[k + e][0] = vzip1q_s32(lo, lo); st[k + e][1] = vzip2q_s32(lo, lo);
                        st[k + e][2] = vzip1q_s32(hi, hi); st[k + e][3] = vzip2q_s32(hi, hi);
                    }
                }
                for (int k = 0; k < 16; k++) for (int cp = 0; cp < 4; cp++)
                    vst1q_s32(dt2[k >> 1][cp][k & 1], k < 15 ? vsubq_s32(st[k][cp], st[k + 1][cp]) : st[k][cp]);
            }
            float32x4_t ct[4]; col_tiles(q6[b].d, ct);
            for (int p = 0; p < np; p++) {
                alignas(16) int32x4_t acc[8];
                if ((fl & F_PF) && p + 1 < np) {                  // the next panel's activation superblock
                    const char * n0 = (const char *) (q8 + (size_t) (p + 1) * nb + b);
                    for (int o = 0; o < (int) sizeof(block_q8_Kx4); o += 64) __builtin_prefetch(n0 + o);
                }
                q6a_panel_asm(&wsc[0][0][0][0][0], &dt2[0][0][0][0], q8[(fl & F_ACT) ? 0 : (size_t) p * nb + b].qs, acc);
                if (fl & F_FOLD) { for (int i = 0; i < 8; i++) KEEP(acc[i]); continue; }   // ladder bound: fold removed
                const float32x4_t * r2 = &rt[(p * nb + b) * 2];
                for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++) {
                    const float32x4_t scale = vmulq_f32(ct[cp], r2[rp]);
                    float32x4_t * f = &facc[p * 8 + cp * 2 + rp];
                    *f = vmlaq_f32(*f, vcvtq_f32_s32(acc[cp + 4 * rp]), scale);
                }
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}

// ============================================================ job 128d: batched folds and a cheaper decode (q6ab, tqdf)
// The 128c budgets put the per-superblock float fold at 16 percent of tqd and 6 percent of q6aa,
// and the decode at 16 percent of q6aa. Two changes, both leaving every integer and every float
// operation of each output unchanged:
//  - BATCHED FOLD: the integer tiles of all panels of one (column block, superblock) are written to
//    an L1 buffer, and folded in one loop afterwards, so the fold's conversions and multiplies no
//    longer sit on the tail of each panel's SMMLA chains.
//  - CHEAPER Q6_K DECODE (q6ab): the same int8 values with 12 instead of 16 vector operations per
//    column pair: w0 = ((l0 SLI h0, 4) AND 0x3F) - 32 [SLI keeps l0's low nibble and inserts h0's
//    bits 0-3 above it; the AND keeps h0's bits 0-1], w2 = ((l0 >> 4) BIT (h0 AND 0x30)) - 32, and
//    one ST1 of four registers per column pair.
AI void q6ab_unpack_store(const block_q6_Kx8 * q6, int half, int sb, int8_t * dst /* 4 cp x 64 B */) {
    const uint8x16_t m3f = vdupq_n_u8(0x3f), m30 = vdupq_n_u8(0x30);
    const int8x16_t m32s = vdupq_n_s8(32);
    const uint8_t * ql_base = q6->ql + half * 512, * qh_base = q6->qh + half * 256;
    const int ql_off_base = sb * QK_K / 2, qh_off_base = (sb * QK_K / 2) & 255;
    for (int cp = 0; cp < 4; cp++) {
        const uint8x16_t l0 = vld1q_u8(ql_base + ql_off_base + 16 * cp), l1 = vld1q_u8(ql_base + ql_off_base + 64 + 16 * cp);
        uint8x16_t h0 = vld1q_u8(qh_base + qh_off_base + 16 * cp), h1 = vld1q_u8(qh_base + qh_off_base + 64 + 16 * cp);
        if (sb > 1) { h0 = vshrq_n_u8(h0, 2); h1 = vshrq_n_u8(h1, 2); }
        int8x16x4_t w;
        w.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(l0, h0, 4), m3f)), m32s);
        w.val[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(l1, h1, 4), m3f)), m32s);
        w.val[2] = vsubq_s8(vreinterpretq_s8_u8(vbslq_u8(m30, h0, vshrq_n_u8(l0, 4))), m32s);
        w.val[3] = vsubq_s8(vreinterpretq_s8_u8(vbslq_u8(m30, h1, vshrq_n_u8(l1, 4))), m32s);
        vst1q_s8_x4(dst + 64 * cp, w);
    }
}
AI void q6ab_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    float32x4_t rt[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) row_tiles(q8[(size_t) p * nb + b].d, &rt[(p * nb + b) * 2]);
    float32x4_t facc[np > 0 ? np * 8 : 1];
    int32x4_t ib[np > 0 ? np * 8 : 1];                        // integer tiles of every panel, one (x, b)
    alignas(64) int8_t wsc[2][4][4][4][16];
    alignas(64) int32_t dt2[8][4][2][4];
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_q6_Kx8 * q6 = (const block_q6_Kx8 *) vx + (size_t) ((fl & F_W) ? 0 : x) * nb;   // F_W: ladder bound, weights L1-resident
        for (int b = 0; b < nb; b++) {
            if (fl & F_PF) {                                  // software prefetch of the next superblock's weights (next column block after the last)
                const char * nx = (const char *) ((b + 1 < nb) ? &q6[b + 1] : (x + 1 < nc / 8 ? &q6[nb] : &q6[b]));
                for (int o = 0; o < (int) sizeof(block_q6_Kx8); o += 64) __builtin_prefetch(nx + o);
            }
            const int bw = (fl & F_W) ? 0 : b;
            for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) q6ab_unpack_store(&q6[bw], half, sb, &wsc[half][sb][0][0][0]);
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[1][0][1][3][4] += 1;
            {
                int32x4_t st[16][4];
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                    const int k = 2 * (half * 4 + sb), il = half * 8 + sb, ih = il + 4;
                    const int subs[2] = {il, ih};
                    for (int e = 0; e < 2; e++) {
                        const int16x8_t s16 = vmovl_s8(vld1_s8(q6[b].scales + subs[e] * 8));
                        const int32x4_t lo = vmovl_s16(vget_low_s16(s16)), hi = vmovl_s16(vget_high_s16(s16));
                        st[k + e][0] = vzip1q_s32(lo, lo); st[k + e][1] = vzip2q_s32(lo, lo);
                        st[k + e][2] = vzip1q_s32(hi, hi); st[k + e][3] = vzip2q_s32(hi, hi);
                    }
                }
                for (int k = 0; k < 16; k++) for (int cp = 0; cp < 4; cp++)
                    vst1q_s32(dt2[k >> 1][cp][k & 1], k < 15 ? vsubq_s32(st[k][cp], st[k + 1][cp]) : st[k][cp]);
            }
            for (int p = 0; p < np; p++) q6a_panel_asm(&wsc[0][0][0][0][0], &dt2[0][0][0][0], q8[(size_t) p * nb + b].qs, &ib[p * 8]);
            float32x4_t ct[4]; col_tiles(q6[b].d, ct);
            for (int p = 0; p < np; p++) {                    // the batched fold, same operations per output
                const float32x4_t * r2 = &rt[(p * nb + b) * 2];
                for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++) {
                    const float32x4_t scale = vmulq_f32(ct[cp], r2[rp]);
                    float32x4_t * f = &facc[p * 8 + cp * 2 + rp];
                    *f = vmlaq_f32(*f, vcvtq_f32_s32(ib[p * 8 + cp + 4 * rp]), scale);
                }
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}
AI void tqdf_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    int32x4_t nbs[np > 0 ? np * nb * 2 : 1]; float32x4_t rts[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) { tq_nbs(&q8[(size_t) p * nb + b], &nbs[(p * nb + b) * 2]); row_tiles(q8[(size_t) p * nb + b].d, &rts[(p * nb + b) * 2]); }
    float32x4_t facc[np > 0 ? np * 8 : 1];
    int32x4_t ib[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][64];
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                const uint8_t * tb = tq[b].qs + (h * 4 + k) * 64;
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w = vld1q_u8(tb + 16 * cp);
                    vst1q_s8(wsc[h][k][0] + 16 * cp, tq_c0(w, m3)); vst1q_s8(wsc[h][k][1] + 16 * cp, tq_c2(w, m3));
                    vst1q_s8(wsc[h][k][2] + 16 * cp, tq_c4(w, m3)); vst1q_s8(wsc[h][k][3] + 16 * cp, tq_c6(w));
                }
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[0][1][3][44] += 1;
            for (int p = 0; p < np; p += 2) {
                const int two = p + 1 < np;
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = two ? qa + nb : qa;
                int32x4_t A[8], B[8];
                const int32x4_t * na = &nbs[(p * nb + b) * 2], * nbb = &nbs[((two ? p + 1 : p) * nb + b) * 2];
                for (int i = 0; i < 8; i++) { A[i] = na[i >> 2]; B[i] = nbb[i >> 2]; }
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const int8_t * qa_base = qa->qs + (h * 16 + k) * 32, * qb_base = qb->qs + (h * 16 + k) * 32;
                    TQD_PLANE(0) TQD_PLANE(1) TQD_PLANE(2) TQD_PLANE(3)
                }
                for (int i = 0; i < 8; i++) { ib[p * 8 + i] = A[i]; if (two) ib[(p + 1) * 8 + i] = B[i]; }
            }
            float32x4_t ct[4]; col_tiles(tq[b].d, ct);
            for (int p = 0; p < np; p++) tq_fold_tiles(&ib[p * 8], ct, &rts[(p * nb + b) * 2], &facc[p * 8]);   // the batched fold
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}

// ============================================================ Q6_K, 16 chains, partial sums in L1 (q6s)
// Pass 1 (q6s_asm.h) runs 16 independent running sums per panel (T_l, T_h per tile) and stores all 16
// after every step; pass 2 forms acc = sum_j dl_j T_l,j + sum_j dh_j T_h,j with dl_j = sl_j - sl_(j+1)
// over the low sub-blocks (sl_8 = 0) and likewise dh over the high ones. Summation by parts on each
// subsequence separately: the same integer mod 2^32 as the shipped sum_k s_k t_k.
#include "j128-q6s_asm.h"
AI void q6s_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    float32x4_t rt[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) row_tiles(q8[(size_t) p * nb + b].d, &rt[(p * nb + b) * 2]);
    float32x4_t facc[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][4][16];
    alignas(64) int32_t dl[8][4][4], dh[8][4][4];             // [step][cp][lane]
    alignas(64) int32x4_t snap[8][16];                        // [step][T_l tiles 0-7, T_h tiles 0-7]
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_q6_Kx8 * q6 = (const block_q6_Kx8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) q6ab_unpack_store(&q6[b], half, sb, &wsc[half][sb][0][0][0]);
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[0][3][2][1][13] += 1;
            {
                int32x4_t sl[8][4], sh[8][4];
                for (int half = 0; half < 2; half++) for (int sb = 0; sb < 4; sb++) {
                    const int j = half * 4 + sb, il = half * 8 + sb, ih = il + 4;
                    for (int e = 0; e < 2; e++) {
                        const int16x8_t s16 = vmovl_s8(vld1_s8(q6[b].scales + (e ? ih : il) * 8));
                        const int32x4_t lo = vmovl_s16(vget_low_s16(s16)), hi = vmovl_s16(vget_high_s16(s16));
                        int32x4_t * d = e ? sh[j] : sl[j];
                        d[0] = vzip1q_s32(lo, lo); d[1] = vzip2q_s32(lo, lo); d[2] = vzip1q_s32(hi, hi); d[3] = vzip2q_s32(hi, hi);
                    }
                }
                for (int j = 0; j < 8; j++) for (int cp = 0; cp < 4; cp++) {
                    vst1q_s32(dl[j][cp], j < 7 ? vsubq_s32(sl[j][cp], sl[j + 1][cp]) : sl[j][cp]);
                    vst1q_s32(dh[j][cp], j < 7 ? vsubq_s32(sh[j][cp], sh[j + 1][cp]) : sh[j][cp]);
                }
            }
            float32x4_t ct[4]; col_tiles(q6[b].d, ct);
            for (int p = 0; p < np; p++) {
                q6s_pass1_asm(&wsc[0][0][0][0][0], q8[(size_t) p * nb + b].qs, &snap[0][0]);
                int32x4_t al[8], ah[8];
                for (int t = 0; t < 8; t++) { al[t] = vdupq_n_s32(0); ah[t] = vdupq_n_s32(0); }
                for (int j = 0; j < 8; j++) for (int t = 0; t < 8; t++) {
                    al[t] = vmlaq_s32(al[t], snap[j][t], vld1q_s32(dl[j][t & 3]));
                    ah[t] = vmlaq_s32(ah[t], snap[j][8 + t], vld1q_s32(dh[j][t & 3]));
                }
                const float32x4_t * r2 = &rt[(p * nb + b) * 2];
                for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++) {
                    const float32x4_t scale = vmulq_f32(ct[cp], r2[rp]);
                    float32x4_t * f = &facc[p * 8 + cp * 2 + rp];
                    *f = vmlaq_f32(*f, vcvtq_f32_s32(vaddq_s32(al[cp + 4 * rp], ah[cp + 4 * rp])), scale);
                }
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}

// ============================================================ row groups of at most 64 rows (job 128f)
// 128b2: at 512 rows (prefill) the column-block-outside kernels re-stream every panel's activations per
// column block, beyond L2 (BitNet pp512 0.95x). Running them on row groups of at most 64 rows bounds
// the activation working set at 64 rows' worth (187 KB at K 2560) whatever the batch. Each output
// depends only on its own row, so every output is the same computation as before: identical.
AI void q6abpg_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K;
    for (int r0 = 0; r0 < nr; r0 += 64) {
        const int g = nr - r0 < 64 ? nr - r0 : 64;
        q6ab_gemm(n, s + (size_t) r0 * bs, bs, vx, (const block_q8_Kx4 *) vy + (size_t) (r0 / 4) * nb, g, nc, fl | F_PF);
    }
}
AI void tqdfg_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K;
    for (int r0 = 0; r0 < nr; r0 += 64) {
        const int g = nr - r0 < 64 ? nr - r0 : 64;
        tqdf_gemm(n, s + (size_t) r0 * bs, bs, vx, (const block_q8_Kx4 *) vy + (size_t) (r0 / 4) * nb, g, nc, fl);
    }
}

// ============================================================ NON-IDENTICAL TERNARY TRACK (tqpr)
// NOT BIT-IDENTICAL TO STOCK. Per-token int8 activations (one scale per row) and a per-row TQ2_0
// weight scale (for tensors whose every row carries one fp16 scale in every block, which is 99.99
// percent of BitNet 2B4T's rows): each output's integer sum is accumulated exactly over all of K and
// rounded ONCE, out = fl(fl(d_w * d_a) * fl(sum)), instead of stock's rounding per superblock.
static inline int j128_nearest_int(float fval) { float val = fval + 12582912.f; int i; memcpy(&i, &val, sizeof(int)); return (i & 0x007fffff) - 0x00400000; }
// the q8_K 4x8 interleaved layout of ggml_quantize_mat_q8_K_4x8, with ONE scale per row (the row's
// absolute maximum over all of K, the same rounding rule); d is written to every block
static void j128_quantize_mat_q8_K_4x8_pertoken(const float * x, void * vy, int64_t k) {
    const int nb = (int) (k / QK_K);
    block_q8_Kx4 * y = (block_q8_Kx4 *) vy;
    float iscale[4], dsc[4];
    for (int r = 0; r < 4; r++) {
        float amax = 0.0f, max = 0.0f;
        for (int64_t j = 0; j < k; j++) { const float v = x[r * k + j]; if (amax < fabsf(v)) { amax = fabsf(v); max = v; } }
        iscale[r] = amax ? -127.f / max : 0; dsc[r] = amax ? 1 / iscale[r] : 0;
    }
    for (int i = 0; i < nb; i++) {
        for (int r = 0; r < 4; r++) y[i].d[r] = dsc[r];
        for (int j = 0; j < QK_K / 4; j++) y[i].bsums[j] = 0;
        for (int j = 0; j < QK_K * 4; j++) {
            int src_offset = (j / (4 * 8)) * 8; const int src_id = (j % (4 * 8)) / 8; src_offset += (j % 8);
            const int index = (((j & 31) >> 3) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);
            y[i].qs[j] = (int8_t) j128_nearest_int(x[src_id * k + i * QK_K + src_offset] * iscale[src_id]);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}
AI void tqpr_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    int32x4_t nbt[np > 0 ? np * 2 : 1]; float32x4_t rtt[np > 0 ? np * 2 : 1];   // -(total bsum) and d_a, row tiles, per panel
    for (int p = 0; p < np; p++) {
        int32x4_t tot = vdupq_n_s32(0);
        for (int b = 0; b < nb; b++) tot = vaddq_s32(tot, tq_bsum(&q8[(size_t) p * nb + b]));
        const int32x4_t neg = vnegq_s32(tot);
        nbt[p * 2] = vcombine_s32(vget_low_s32(neg), vget_low_s32(neg)); nbt[p * 2 + 1] = vcombine_s32(vget_high_s32(neg), vget_high_s32(neg));
        row_tiles(q8[(size_t) p * nb].d, &rtt[p * 2]);
    }
    int32x4_t ib[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][64];
    for (int x = 0; x < nc / 8; x++) {
        for (int p = 0; p < np; p++) for (int i = 0; i < 8; i++) ib[p * 8 + i] = nbt[p * 2 + (i >> 2)];
        const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                const uint8_t * tb = tq[b].qs + (h * 4 + k) * 64;
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w = vld1q_u8(tb + 16 * cp);
                    vst1q_s8(wsc[h][k][0] + 16 * cp, tq_c0(w, m3)); vst1q_s8(wsc[h][k][1] + 16 * cp, tq_c2(w, m3));
                    vst1q_s8(wsc[h][k][2] + 16 * cp, tq_c4(w, m3)); vst1q_s8(wsc[h][k][3] + 16 * cp, tq_c6(w));
                }
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[1][3][0][9] += 1;
            for (int p = 0; p < np; p += 2) {
                const int two = p + 1 < np;
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = two ? qa + nb : qa;
                int32x4_t A[8], B[8];
                for (int i = 0; i < 8; i++) { A[i] = ib[p * 8 + i]; B[i] = two ? ib[(p + 1) * 8 + i] : A[i]; }
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const int8_t * qa_base = qa->qs + (h * 16 + k) * 32, * qb_base = qb->qs + (h * 16 + k) * 32;
                    TQD_PLANE(0) TQD_PLANE(1) TQD_PLANE(2) TQD_PLANE(3)
                }
                for (int i = 0; i < 8; i++) { ib[p * 8 + i] = A[i]; if (two) ib[(p + 1) * 8 + i] = B[i]; }
            }
        }
        float32x4_t ct[4]; col_tiles(tq[0].d, ct);             // the per-row weight scale (uniform over blocks)
        for (int p = 0; p < np; p++) {
            float32x4_t f[8];
            for (int cp = 0; cp < 4; cp++) for (int rp = 0; rp < 2; rp++)
                f[cp * 2 + rp] = vmulq_f32(vmulq_f32(ct[cp], rtt[p * 2 + rp]), vcvtq_f32_s32(ib[p * 8 + cp + 4 * rp]));
            store_tiles(s, bs, p * 4, x, f);
        }
    }
}
// scalar reference for tqpr, the same float operations in the same order
static void tqpr_ref(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK_K;
    const block_tq2_0x8 * W = (const block_tq2_0x8 *) vx; const block_q8_Kx4 * Q = (const block_q8_Kx4 *) vy;
    for (int r = 0; r < nr; r++) for (int c = 0; c < nc; c++) {
        const int xb = c / 8, cc = c % 8, p = r / 4, rr = r % 4;
        int64_t sum = 0;
        for (int b = 0; b < nb; b++) {
            const block_tq2_0x8 * w = &W[(size_t) xb * nb + b]; const block_q8_Kx4 * q = &Q[(size_t) p * nb + b];
            for (int e = 0; e < QK_K; e++) {
                // element e of row cc: source byte sb = (e/128)*32 + e%32 at shift 2*((e%128)/32); interleaved 8 bytes per row
                const int sbyte = (e / 128) * 32 + e % 32, sh = (e % 128) / 32;
                const uint8_t byte = w->qs[(sbyte / 8) * 64 + cc * 8 + sbyte % 8];
                const int code = (byte >> (2 * sh)) & 3;
                // q8 interleave (4x8): element e of row rr is at ((e / 8) * 4 + rr) * 8 + e % 8
                const int qv = q->qs[((e / 8) * 4 + rr) * 8 + e % 8];
                sum += (int64_t) (code - 1) * qv;
            }
        }
        __fp16 dh; memcpy(&dh, &W[(size_t) xb * nb].d[cc], 2); const float dw = (float) dh, da = Q[(size_t) p * nb].d[rr];
        s[(size_t) r * bs + c] = (dw * da) * (float) (int32_t) sum;
    }
}

// ============================================================ column-block groups (tqdxg, job 128h)
// tqda and tqdl run the hand-scheduled inner block at the cell's rate only when its activations are
// in L1; with column blocks outside, every column block re-streams all panels' activations from L2
// (L1D stalls 0.19 to 0.22). Here G column blocks are decoded together (G x 2 KB scratch) and each
// panel pair's activation superblock is used by all G of them back to back, so it is read from L2
// once per G column blocks. Float partials for the group live in a G x panels x 8 scratch. Each
// output's operations and superblock order are unchanged: identical.
#define TQX_G 4
AI void tqdxg_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4, nx = nc / 8;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    int32x4_t nbs[np > 0 ? np * nb * 2 : 1]; float32x4_t rts[np > 0 ? np * nb * 2 : 1];
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) { tq_nbs(&q8[(size_t) p * nb + b], &nbs[(p * nb + b) * 2]); row_tiles(q8[(size_t) p * nb + b].d, &rts[(p * nb + b) * 2]); }
    float32x4_t facc[np > 0 ? TQX_G * np * 8 : 1];
    alignas(64) int8_t wsc[TQX_G][2][4][4][64];
    for (int x0 = 0; x0 < nx; x0 += TQX_G) {
        const int G = nx - x0 < TQX_G ? nx - x0 : TQX_G;
        for (int i = 0; i < G * np * 8; i++) facc[i] = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            float32x4_t ct[TQX_G][4];
            for (int g = 0; g < G; g++) {
                const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + ((fl & F_W) ? 0 : (size_t) (x0 + g) * nb + b);   // F_W: ladder bound, weights L1-resident
                // F_UNPACK: ladder bound, decode only the call's first superblock (decode and weight reads removed)
                if (!(fl & F_UNPACK) || (x0 == 0 && b == 0)) for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const uint8_t * tb = tq->qs + (h * 4 + k) * 64;
                    for (int cp = 0; cp < 4; cp++) {
                        const uint8x16_t w = vld1q_u8(tb + 16 * cp);
                        vst1q_s8(wsc[g][h][k][0] + 16 * cp, tq_c0(w, m3)); vst1q_s8(wsc[g][h][k][1] + 16 * cp, tq_c2(w, m3));
                        vst1q_s8(wsc[g][h][k][2] + 16 * cp, tq_c4(w, m3)); vst1q_s8(wsc[g][h][k][3] + 16 * cp, tq_c6(w));
                    }
                }
                col_tiles(tq->d, ct[g]);
            }
            if ((fl & F_FAULT) && x0 == 0 && b == 0) wsc[0][1][1][2][27] += 1;
            int p = 0;
            for (; p + 1 < np; p += 2) {
                const block_q8_Kx4 * qa = (fl & F_ACT) ? q8 : q8 + (size_t) p * nb + b, * qb = qa + nb;   // F_ACT: ladder bound, activations L1-resident
                for (int g = 0; g < G; g++) {
                    alignas(16) int32x4_t ain[16], aout[16];
                    const int32x4_t * na = &nbs[(p * nb + b) * 2], * nbb = &nbs[((p + 1) * nb + b) * 2];
                    for (int i = 0; i < 8; i++) { ain[i] = na[i >> 2]; ain[8 + i] = nbb[i >> 2]; }
                    if (fl & F_LDASM) tqd_pair_ld_asm(&wsc[g][0][0][0][0], qa->qs, qb->qs, ain, aout);
                    else              tqd_pair_asm(&wsc[g][0][0][0][0], qa->qs, qb->qs, ain, aout);
                    float32x4_t * fg = &facc[(size_t) g * np * 8];
                    if (fl & F_FOLD) { for (int i = 0; i < 16; i++) KEEP(aout[i]); continue; }   // ladder bound: fold removed
                    tq_fold_tiles(aout, ct[g], &rts[(p * nb + b) * 2], &fg[p * 8]);
                    tq_fold_tiles(aout + 8, ct[g], &rts[((p + 1) * nb + b) * 2], &fg[(p + 1) * 8]);
                }
            }
            if (p < np) for (int g = 0; g < G; g++) {                 // odd trailing panel: the C path
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = qa; const int two = 0;
                int32x4_t A[8], B[8]; const int32x4_t * na = &nbs[(p * nb + b) * 2];
                for (int i = 0; i < 8; i++) { A[i] = na[i >> 2]; B[i] = A[i]; }
                int8_t (*wsg)[4][4][64] = wsc[g];
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const int8_t * qa_base = qa->qs + (h * 16 + k) * 32, * qb_base = qb->qs + (h * 16 + k) * 32;
#define wsc wsg
                    TQD_PLANE(0) TQD_PLANE(1) TQD_PLANE(2) TQD_PLANE(3)
#undef wsc
                }
                (void) B; tq_fold_tiles(A, ct[g], &rts[(p * nb + b) * 2], &facc[(size_t) g * np * 8 + p * 8]);
            }
        }
        for (int g = 0; g < G; g++) for (int pp = 0; pp < np; pp++) store_tiles(s, bs, pp * 4, x0 + g, &facc[(size_t) g * np * 8 + pp * 8]);
    }
}

// ============================================================ the fused TQ2_0 body (tqf, job 128n)
// tqd's structure (column block outside, superblock, decode once into the 2 KB scratch) with the whole
// panel-pair loop, accumulator initialisation and fold in ONE asm body (tqf_asm.h), so the accumulators
// never leave v0-v15. The float sequence per output is the shipped one: scale = col tile x row tile
// (FMUL), SCVTF of the integer sum (which started at -bsum), FMLA into the partial, superblock order.
#include "j128-tqf_asm.h"
AI void tqf_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {
    const int nb = n / QK_K, np = nr / 4;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const block_q8_Kx4 * q8 = (const block_q8_Kx4 *) vy;
    int32_t nbp[np > 0 ? nb * np * 4 : 1];                    // [b][p][row]: -bsum, panels contiguous per superblock
    for (int p = 0; p < np; p++) for (int b = 0; b < nb; b++) vst1q_s32(&nbp[((size_t) b * np + p) * 4], vnegq_s32(tq_bsum(&q8[(size_t) p * nb + b])));
    float32x4_t facc[np > 0 ? np * 8 : 1];
    alignas(64) int8_t wsc[2][4][4][64];
    alignas(16) float32x4_t ctm[4];
    for (int x = 0; x < nc / 8; x++) {
        for (int i = 0; i < np * 8; i++) facc[i] = vdupq_n_f32(0);
        const block_tq2_0x8 * tq = (const block_tq2_0x8 *) vx + (size_t) x * nb;
        for (int b = 0; b < nb; b++) {
            for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                const uint8_t * tb = tq[b].qs + (h * 4 + k) * 64;
                for (int cp = 0; cp < 4; cp++) {
                    const uint8x16_t w = vld1q_u8(tb + 16 * cp);
                    vst1q_s8(wsc[h][k][0] + 16 * cp, tq_c0(w, m3)); vst1q_s8(wsc[h][k][1] + 16 * cp, tq_c2(w, m3));
                    vst1q_s8(wsc[h][k][2] + 16 * cp, tq_c4(w, m3)); vst1q_s8(wsc[h][k][3] + 16 * cp, tq_c6(w));
                }
            }
            if ((fl & F_FAULT) && x == 0 && b == 0) wsc[1][0][2][40] += 1;
            col_tiles(tq[b].d, ctm);
            const int npair = np / 2;
            tqf_pairs_asm(&wsc[0][0][0][0], &q8[b], (uint64_t) nb * sizeof(block_q8_Kx4), &nbp[(size_t) b * np * 4], (const float *) ctm, (float *) facc, (uint64_t) npair);
            if (np & 1) {                                     // odd trailing panel: the C path
                const int p = np - 1, two = 0;
                const block_q8_Kx4 * qa = q8 + (size_t) p * nb + b, * qb = qa;
                int32x4_t A[8], B[8];
                const int32x4_t neg = vld1q_s32(&nbp[((size_t) b * np + p) * 4]);
                const int32x4_t t01 = vcombine_s32(vget_low_s32(neg), vget_low_s32(neg)), t23 = vcombine_s32(vget_high_s32(neg), vget_high_s32(neg));
                for (int i = 0; i < 8; i++) { A[i] = i < 4 ? t01 : t23; B[i] = A[i]; }
                for (int h = 0; h < 2; h++) for (int k = 0; k < 4; k++) {
                    const int8_t * qa_base = qa->qs + (h * 16 + k) * 32, * qb_base = qb->qs + (h * 16 + k) * 32;
                    TQD_PLANE(0) TQD_PLANE(1) TQD_PLANE(2) TQD_PLANE(3)
                }
                float32x4_t rt[2]; row_tiles(qa->d, rt);
                (void) B; tq_fold_tiles(A, ctm, rt, &facc[p * 8]);
            }
        }
        for (int p = 0; p < np; p++) store_tiles(s, bs, p * 4, x, &facc[p * 8]);
    }
}
AI void tqfg_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc, const int fl) {   // row groups of <= 64
    const int nb = n / QK_K;
    for (int r0 = 0; r0 < nr; r0 += 64) { const int g = nr - r0 < 64 ? nr - r0 : 64; tqf_gemm(n, s + (size_t) r0 * bs, bs, vx, (const block_q8_Kx4 *) vy + (size_t) (r0 / 4) * nb, g, nc, fl); }
}
