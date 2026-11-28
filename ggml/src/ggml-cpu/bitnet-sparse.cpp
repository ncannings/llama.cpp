// Exact activation-sparse decode kernels for the BitNet b1.58 relu2 FFN (TQ2_0 weights).
//
// Hypothesis: with relu2, the FFN has two exact zero patterns at decode (one token):
//   (1) relu2(gate)[r] == 0  ->  ffn_up row r is not needed (0 * up == 0 whatever up is);
//   (2) the Q8_K code of the down input is 0 at column j  ->  ffn_down column j contributes 0.
// Skipping both reads fewer weight bytes per token and leaves every output bit-identical to
// the dense TQ2_0 kernels, because:
//   - the per-(row, 256-block) integer sum sum_j (code_j - 1) * y_j is exact in any order and
//     over any superset of the nonzero terms;
//   - the float fold over blocks is the dense one: s = fma(fp16(d_w) * d_y, (float) isum, s),
//     s starting at 0, blocks in order (ggml_gemv_tq2_0_8x{4,8}_q8_K).
// Rows the up kernel skips are written as +0; the dense value would have been 0 * up = +-0,
// and the sign of a zero is erased by the Q8_K quantisation of the down input.
//
// Ablation: unset LLAMA_BITNET_SPARSE (the graph then uses the dense mul_mats).
// Fault plant (for the identity check): GGML_BITNET_SPARSE_FAULT=1 adds one ulp to output
// row 0 of every down fold.

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

struct bitnet_sparse_down {
    int64_t       n_in;   // input features (columns), e.g. 6912
    int64_t       n_out;  // output rows, e.g. 2560
    int64_t       nb;     // n_in / QK_K
    uint8_t     * cm;     // [n_in][n_out / 4]: column j, byte 16 g + i, shift 2 sh -> row 64 g + 16 sh + i
    ggml_fp16_t * d;      // [nb][n_out]: the dense per-(row, block) scale, transposed
    int64_t       col_stride = 0;  // bytes between consecutive columns of cm (n_out / 4, or the bundle size)
    // row-column bundles (mode 5): unit j = [down column j codes][ffn_up row j, TQ2_0], col_stride bytes
    int64_t       up_off   = 0;    // offset of the up row inside a bundle
    int64_t       up_n_in  = 0;    // ffn_up row length (elements), e.g. 2560
};

constexpr int64_t BUNDLE_STRIDE = 1344;  // 640 + 660 = 1300 bytes, padded to 21 cache lines

// each 256-column block is split into DOWN_SPLIT work items of QK_K / DOWN_SPLIT columns; their int16
// partial sums are added (exactly, as integers) in the fold
constexpr int DOWN_SPLIT = 2;

std::atomic<uint64_t> g_ns_up{0}, g_ns_part{0}, g_ns_fold{0};
std::atomic<uint64_t> g_up_total{0}, g_up_live{0}, g_down_total{0}, g_down_live{0}, g_calls{0};

inline uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int env_int(const char * name, int dflt) {
    const char * e = getenv(name);
    return e ? atoi(e) : dflt;
}

// software prefetch distance, in live rows (up) and nonzero columns (down)
int pf_up()   { static const int v = env_int("GGML_BITNET_SPARSE_PF_UP", 8);    return v; }
int pf_bundle() { static const int v = env_int("GGML_BITNET_BUNDLE_PF", 6); return v; }
int pf_down() { static const int v = env_int("GGML_BITNET_SPARSE_PF_DOWN", 16); return v; }

inline void prefetch_bytes(const void * p, size_t n) {
    const char * c = (const char *) p;
    for (size_t off = 0; off < n; off += 64) __builtin_prefetch(c + off, 0, 3);
}

void * alloc_huge(size_t n) {
    void * p = ggml_aligned_malloc(n);
#if defined(__linux__)
    madvise(p, n, MADV_HUGEPAGE);
#endif
    return p;
}


// element e (0..255) of a TQ2_0 block lives in byte (e / 128) * 32 + e % 32 at shift 2 * ((e % 128) / 32)
inline int tq2_code(const block_tq2_0 * blk, int e) {
    const int byte = (e / 128) * 32 + e % 32;
    const int sh   = (e % 128) / 32;
    return (blk->qs[byte] >> (2 * sh)) & 3;
}

inline int32_t q8k_bsum(const block_q8_K * q) {
    int32_t s = 0;
    for (int i = 0; i < QK_K / 16; ++i) {
        s += q->bsums[i];
    }
    return s;
}

// one TQ2_0 row against a Q8_K vector: the dense fold, block by block
inline float tq2_row_dot(const block_tq2_0 * x, const block_q8_K * y, const int32_t * ybsum, int nb) {
    float s = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int32_t isum;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        const uint8x16_t m3 = vdupq_n_u8(3);
        int32x4_t sumi0 = vdupq_n_s32(0);
        int32x4_t sumi1 = vdupq_n_s32(0);
        for (int j = 0; j < 64; j += 32) {
            const uint8x16_t qx0 = vld1q_u8(x[i].qs + j);
            const uint8x16_t qx1 = vld1q_u8(x[i].qs + j + 16);
            const int8_t * qy = y[i].qs + j * 4;
            sumi0 = vdotq_s32(sumi0, vreinterpretq_s8_u8(vandq_u8(qx0, m3)),                vld1q_s8(qy +   0));
            sumi1 = vdotq_s32(sumi1, vreinterpretq_s8_u8(vandq_u8(qx1, m3)),                vld1q_s8(qy +  16));
            sumi0 = vdotq_s32(sumi0, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qx0, 2), m3)), vld1q_s8(qy +  32));
            sumi1 = vdotq_s32(sumi1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qx1, 2), m3)), vld1q_s8(qy +  48));
            sumi0 = vdotq_s32(sumi0, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qx0, 4), m3)), vld1q_s8(qy +  64));
            sumi1 = vdotq_s32(sumi1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qx1, 4), m3)), vld1q_s8(qy +  80));
            sumi0 = vdotq_s32(sumi0, vreinterpretq_s8_u8(vshrq_n_u8(qx0, 6)),               vld1q_s8(qy +  96));
            sumi1 = vdotq_s32(sumi1, vreinterpretq_s8_u8(vshrq_n_u8(qx1, 6)),               vld1q_s8(qy + 112));
        }
        isum = vaddvq_s32(vaddq_s32(sumi0, sumi1)) - ybsum[i];
#else
        isum = 0;
        for (int e = 0; e < QK_K; ++e) {
            isum += (tq2_code(&x[i], e) - 1) * y[i].qs[e];
        }
#endif
        const float scale = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        s = fmaf(scale, (float) isum, s);
    }
    return s;
}

} // namespace

extern "C" {

void * ggml_bitnet_sparse_prepare_down(const struct ggml_tensor * w) {
    GGML_ASSERT(w->type == GGML_TYPE_TQ2_0);
    GGML_ASSERT(w->extra == nullptr && "ffn_down must be in a plain CPU buffer (not repacked)");
    GGML_ASSERT(ggml_is_contiguous(w));
    auto * p  = new bitnet_sparse_down;
    p->n_in   = w->ne[0];
    p->n_out  = w->ne[1];
    p->nb     = p->n_in / QK_K;
    GGML_ASSERT(p->n_in % QK_K == 0);
    GGML_ASSERT(p->n_out % 64 == 0 && p->n_out <= 8192);
    const int64_t col_bytes = p->n_out / 4;
    p->cm = (uint8_t *)     alloc_huge(p->n_in * col_bytes);
    p->d  = (ggml_fp16_t *) alloc_huge(p->nb * p->n_out * sizeof(ggml_fp16_t));
    memset(p->cm, 0, p->n_in * col_bytes);
    p->col_stride = col_bytes;
    for (int64_t r = 0; r < p->n_out; ++r) {
        const block_tq2_0 * row = (const block_tq2_0 *) ((const char *) w->data + r * w->nb[1]);
        const int64_t g  = r / 64;
        const int64_t sh = (r % 64) / 16;
        const int64_t i  = r % 16;
        for (int64_t b = 0; b < p->nb; ++b) {
            p->d[b * p->n_out + r] = row[b].d;
            for (int e = 0; e < QK_K; ++e) {
                const int64_t j = b * QK_K + e;
                p->cm[j * col_bytes + 16 * g + i] |= (uint8_t) (tq2_code(&row[b], e) << (2 * sh));
            }
        }
    }
    return p;
}

void * ggml_bitnet_sparse_prepare_bundle(const struct ggml_tensor * up, const struct ggml_tensor * down) {
    GGML_ASSERT(up->type == GGML_TYPE_TQ2_0 && up->extra == nullptr && ggml_is_contiguous(up));
    GGML_ASSERT(down->type == GGML_TYPE_TQ2_0 && down->extra == nullptr && ggml_is_contiguous(down));
    GGML_ASSERT(up->ne[1] == down->ne[0]);  // units
    GGML_ASSERT(up->ne[0] == down->ne[1]);  // embedding
    auto * p  = new bitnet_sparse_down;
    p->n_in   = down->ne[0];
    p->n_out  = down->ne[1];
    p->nb     = p->n_in / QK_K;
    GGML_ASSERT(p->n_in % QK_K == 0 && up->ne[0] % QK_K == 0);
    GGML_ASSERT(p->n_out % 64 == 0 && p->n_out <= 8192);
    const int64_t col_bytes = p->n_out / 4;
    p->up_n_in    = up->ne[0];
    p->up_off     = col_bytes;
    p->col_stride = BUNDLE_STRIDE;
    GGML_ASSERT((int64_t) up->nb[1] + col_bytes <= BUNDLE_STRIDE);
    p->cm = (uint8_t *)     alloc_huge(p->n_in * BUNDLE_STRIDE);
    p->d  = (ggml_fp16_t *) alloc_huge(p->nb * p->n_out * sizeof(ggml_fp16_t));
    memset(p->cm, 0, p->n_in * BUNDLE_STRIDE);
    for (int64_t r = 0; r < p->n_out; ++r) {
        const block_tq2_0 * row = (const block_tq2_0 *) ((const char *) down->data + r * down->nb[1]);
        const int64_t g  = r / 64;
        const int64_t sh = (r % 64) / 16;
        const int64_t i  = r % 16;
        for (int64_t b = 0; b < p->nb; ++b) {
            p->d[b * p->n_out + r] = row[b].d;
            for (int e = 0; e < QK_K; ++e) {
                const int64_t j = b * QK_K + e;
                p->cm[j * BUNDLE_STRIDE + 16 * g + i] |= (uint8_t) (tq2_code(&row[b], e) << (2 * sh));
            }
        }
    }
    for (int64_t j = 0; j < p->n_in; ++j) {
        memcpy(p->cm + j * BUNDLE_STRIDE + p->up_off, (const char *) up->data + j * up->nb[1], up->nb[1]);
    }
    return p;
}

// Mode 5 up: dst F32 [units]; src[0] = x F32 [n_embd], src[1] = relu2(gate) F32 [units]; userdata = bundle prep.
// Units are split over threads exactly as the down partial op splits them (work item it = 128 units,
// it = ith, ith + nth, ...), so each thread later reads the down columns of the bundles it pulled into
// its own L2 here. Whole bundles are prefetched (PRFM PLDL2KEEP) a few live units ahead.
void ggml_bitnet_bundle_up_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const uint64_t t_start = ith == 0 ? now_ns() : 0;
    const auto * p = (const bitnet_sparse_down *) userdata;
    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * act = dst->src[1];
    GGML_ASSERT(p->col_stride == BUNDLE_STRIDE && p->up_n_in == x->ne[0] && act->ne[0] == p->n_in);
    GGML_ASSERT(x->ne[1] == 1 && act->ne[1] == 1);
    const int nbu = (int) (p->up_n_in / QK_K);

    thread_local std::vector<block_q8_K> qy;
    thread_local std::vector<int32_t>    qbs;
    thread_local std::vector<int32_t>    units;
    qy.resize(nbu);
    qbs.resize(nbu);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float((const float *) x->data, qy.data(), p->up_n_in);
    for (int b = 0; b < nbu; ++b) {
        qbs[b] = q8k_bsum(&qy[b]);
    }

    const float * a = (const float *) act->data;
    float       * o = (float *) dst->data;
    constexpr int CH = QK_K / DOWN_SPLIT;
    units.clear();
    for (int64_t it = ith; it < p->nb * DOWN_SPLIT; it += nth) {
        for (int64_t u = it * CH; u < (it + 1) * CH; ++u) {
            if (a[u] == 0.0f) {
                o[u] = 0.0f;
            } else {
                units.push_back((int32_t) u);
            }
        }
    }
    const int64_t nl = (int64_t) units.size();
    const int     D  = pf_bundle();
    auto pf = [&](int64_t k) {
        const uint8_t * c = p->cm + (int64_t) units[k] * BUNDLE_STRIDE;
        for (int64_t off = 0; off < BUNDLE_STRIDE; off += 64) {
#if defined(__aarch64__)
            __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(c + off));
#else
            __builtin_prefetch(c + off, 0, 2);
#endif
        }
    };
    for (int64_t k = 0; k < nl && k < D; ++k) pf(k);
    for (int64_t k = 0; k < nl; ++k) {
        if (k + D < nl) pf(k + D);
        const int64_t u = units[k];
        o[u] = tq2_row_dot((const block_tq2_0 *) (p->cm + u * BUNDLE_STRIDE + p->up_off), qy.data(), qbs.data(), nbu);
    }
    g_up_live  += (uint64_t) nl;
    if (ith == 0) {
        g_up_total += (uint64_t) p->n_in;
        g_ns_up += now_ns() - t_start;
    }
}

int64_t ggml_bitnet_sparse_down_partial_ne0(const void * prep) {
    const auto * p = (const bitnet_sparse_down *) prep;
    // int16 partial sums [nb * DOWN_SPLIT][n_out] followed by nb float activation scales
    return p->nb * DOWN_SPLIT * p->n_out / 2 + p->nb;
}

// dst F32 [n_out]; src[0] = x F32 [n_in] (ffn_norm output), src[1] = relu2(gate) F32 [n_out]; userdata = ffn_up (TQ2_0)
void ggml_bitnet_sparse_up_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const uint64_t t_start = ith == 0 ? now_ns() : 0;
    const ggml_tensor * w   = (const ggml_tensor *) userdata;
    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * act = dst->src[1];
    GGML_ASSERT(w->type == GGML_TYPE_TQ2_0 && w->extra == nullptr);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && act->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[1] == 1 && act->ne[1] == 1);
    const int64_t n_in  = w->ne[0];
    const int64_t n_out = w->ne[1];
    GGML_ASSERT(x->ne[0] == n_in && act->ne[0] == n_out && dst->ne[0] == n_out);
    const int nb = (int) (n_in / QK_K);

    thread_local std::vector<block_q8_K> qy;
    thread_local std::vector<int32_t>    qbs;
    qy.resize(nb);
    qbs.resize(nb);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float((const float *) x->data, qy.data(), n_in);
    for (int b = 0; b < nb; ++b) {
        qbs[b] = q8k_bsum(&qy[b]);
    }

    const float * a  = (const float *) act->data;
    float       * o  = (float *) dst->data;
    const int64_t r0 = n_out * ith / nth;
    const int64_t r1 = n_out * (ith + 1) / nth;
    const size_t  rb = w->nb[1];
    const char  * wd = (const char *) w->data;

    thread_local std::vector<int32_t> rows;
    rows.clear();
    for (int64_t r = r0; r < r1; ++r) {
        if (a[r] == 0.0f) {
            o[r] = 0.0f;
        } else {
            rows.push_back((int32_t) r);
        }
    }
    const int64_t nl = (int64_t) rows.size();
    const int     D  = pf_up();
    for (int64_t k = 0; k < nl && k < D; ++k) prefetch_bytes(wd + rows[k] * rb, rb);
    for (int64_t k = 0; k < nl; ++k) {
        if (k + D < nl) prefetch_bytes(wd + rows[k + D] * rb, rb);
        const int64_t r = rows[k];
        o[r] = tq2_row_dot((const block_tq2_0 *) (wd + r * rb), qy.data(), qbs.data(), nb);
    }
    const uint64_t live = (uint64_t) nl;
    g_up_total += (uint64_t) (r1 - r0);
    g_up_live  += live;
    if (ith == 0) g_ns_up += now_ns() - t_start;
}

// dst F32 [ggml_bitnet_sparse_down_partial_ne0]; src[0] = x F32 [n_in] (ffn_sub_norm output); userdata = prep
void ggml_bitnet_sparse_down_partial_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const uint64_t t_start = ith == 0 ? now_ns() : 0;
    const auto * p = (const bitnet_sparse_down *) userdata;
    const ggml_tensor * x = dst->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == p->n_in && x->ne[1] == 1);
    const int64_t n_out     = p->n_out;
    const int64_t col_bytes = n_out / 4;
    const int64_t cs        = p->col_stride;
    int16_t * part = (int16_t *) dst->data;
    float   * dx   = (float *) (part + p->nb * DOWN_SPLIT * n_out);

    alignas(64) thread_local int16_t acc[8192];
    uint64_t live = 0, total = 0;

    constexpr int CH = QK_K / DOWN_SPLIT;
    for (int64_t it = ith; it < p->nb * DOWN_SPLIT; it += nth) {
        const int64_t b = it / DOWN_SPLIT;
        const int     h = (int) (it % DOWN_SPLIT);
        block_q8_K q;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float((const float *) x->data + b * QK_K, &q, QK_K);
        if (h == 0) {
            dx[b] = q.d;
        }

        int     nz_j[QK_K];
        int8_t  nz_y[QK_K + 4];
        int     nnz = 0;
        for (int e = h * CH; e < (h + 1) * CH; ++e) {
            if (q.qs[e] != 0) {
                nz_j[nnz] = (int) (b * QK_K + e);
                nz_y[nnz] = q.qs[e];
                ++nnz;
            }
        }
        total += CH;
        live  += (uint64_t) nnz;

        memset(acc, 0, n_out * sizeof(int16_t));

#if defined(__ARM_NEON)
        const uint8x16_t m3  = vdupq_n_u8(3);
        const int8x16_t  one = vdupq_n_s8(1);
        const int D = pf_down();
        for (int kk = 0; kk < D && kk < nnz; ++kk) {
            prefetch_bytes(p->cm + (int64_t) nz_j[kk] * cs, col_bytes);
        }
        int k = 0;
        for (; k + 4 <= nnz; k += 4) {
            const uint8_t * c0 = p->cm + (int64_t) nz_j[k + 0] * cs;
            const uint8_t * c1 = p->cm + (int64_t) nz_j[k + 1] * cs;
            const uint8_t * c2 = p->cm + (int64_t) nz_j[k + 2] * cs;
            const uint8_t * c3 = p->cm + (int64_t) nz_j[k + 3] * cs;
            for (int kk = k + D; kk < k + D + 4 && kk < nnz; ++kk) {
                prefetch_bytes(p->cm + (int64_t) nz_j[kk] * cs, col_bytes);
            }
            const int8x8_t  y0 = vdup_n_s8(nz_y[k + 0]), y1 = vdup_n_s8(nz_y[k + 1]);
            const int8x8_t  y2 = vdup_n_s8(nz_y[k + 2]), y3 = vdup_n_s8(nz_y[k + 3]);
            const int8x16_t Y0 = vdupq_n_s8(nz_y[k + 0]), Y1 = vdupq_n_s8(nz_y[k + 1]);
            const int8x16_t Y2 = vdupq_n_s8(nz_y[k + 2]), Y3 = vdupq_n_s8(nz_y[k + 3]);
            for (int64_t g = 0; g < n_out / 64; ++g) {
                int16_t * ap = acc + 64 * g;
                int16x8_t a[8];
                for (int t = 0; t < 8; ++t) a[t] = vld1q_s16(ap + 8 * t);
#define BITNET_SPARSE_COL(C, YL, YH)                                                                        \
                {                                                                                           \
                    const uint8x16_t w = vld1q_u8((C) + 16 * g);                                            \
                    const int8x16_t s0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(w, m3)), one);               \
                    const int8x16_t s1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(w, 2), m3)), one); \
                    const int8x16_t s2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(w, 4), m3)), one); \
                    const int8x16_t s3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w, 6)), one);              \
                    a[0] = vmlal_s8(a[0], vget_low_s8(s0), YL); a[1] = vmlal_high_s8(a[1], s0, YH);         \
                    a[2] = vmlal_s8(a[2], vget_low_s8(s1), YL); a[3] = vmlal_high_s8(a[3], s1, YH);         \
                    a[4] = vmlal_s8(a[4], vget_low_s8(s2), YL); a[5] = vmlal_high_s8(a[5], s2, YH);         \
                    a[6] = vmlal_s8(a[6], vget_low_s8(s3), YL); a[7] = vmlal_high_s8(a[7], s3, YH);         \
                }
                BITNET_SPARSE_COL(c0, y0, Y0)
                BITNET_SPARSE_COL(c1, y1, Y1)
                BITNET_SPARSE_COL(c2, y2, Y2)
                BITNET_SPARSE_COL(c3, y3, Y3)
                for (int t = 0; t < 8; ++t) vst1q_s16(ap + 8 * t, a[t]);
            }
        }
        for (; k < nnz; ++k) {
            const uint8_t * c0 = p->cm + (int64_t) nz_j[k] * cs;
            const int8x8_t  y0 = vdup_n_s8(nz_y[k]);
            const int8x16_t Y0 = vdupq_n_s8(nz_y[k]);
            for (int64_t g = 0; g < n_out / 64; ++g) {
                int16_t * ap = acc + 64 * g;
                int16x8_t a[8];
                for (int t = 0; t < 8; ++t) a[t] = vld1q_s16(ap + 8 * t);
                BITNET_SPARSE_COL(c0, y0, Y0)
                for (int t = 0; t < 8; ++t) vst1q_s16(ap + 8 * t, a[t]);
            }
        }
#undef BITNET_SPARSE_COL
#else
        for (int k = 0; k < nnz; ++k) {
            const uint8_t * c = p->cm + (int64_t) nz_j[k] * cs;
            for (int64_t r = 0; r < n_out; ++r) {
                const int code = (c[16 * (r / 64) + r % 16] >> (2 * ((r % 64) / 16))) & 3;
                acc[r] += (int16_t) ((code - 1) * nz_y[k]);
            }
        }
#endif
        memcpy(part + it * n_out, acc, n_out * sizeof(int16_t));
    }
    g_down_total += total;
    g_down_live  += live;
    if (ith == 0) g_ns_part += now_ns() - t_start;
}

// dst F32 [n_out]; src[0] = the partial tensor; userdata = prep
void ggml_bitnet_sparse_down_fold_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const uint64_t t_start = ith == 0 ? now_ns() : 0;
    const auto * p = (const bitnet_sparse_down *) userdata;
    const int64_t n_out = p->n_out;
    const int16_t * part = (const int16_t *) dst->src[0]->data;
    const float   * dx   = (const float *) (part + p->nb * DOWN_SPLIT * n_out);
    float * o = (float *) dst->data;
    const int64_t n4 = n_out / 4;
    const int64_t r0 = 4 * (n4 * ith / nth);
    const int64_t r1 = 4 * (n4 * (ith + 1) / nth);
    for (int64_t r = r0; r < r1; r += 4) {
#if defined(__ARM_NEON)
        float32x4_t s = vdupq_n_f32(0.0f);
        for (int64_t b = 0; b < p->nb; ++b) {
            const float32x4_t dw    = vcvt_f32_f16(vld1_f16((const __fp16 *) (p->d + b * n_out + r)));
            const float32x4_t scale = vmulq_f32(dw, vdupq_n_f32(dx[b]));
            int32x4_t isum = vmovl_s16(vld1_s16(part + (b * DOWN_SPLIT) * n_out + r));
            for (int h = 1; h < DOWN_SPLIT; ++h) {
                isum = vaddq_s32(isum, vmovl_s16(vld1_s16(part + (b * DOWN_SPLIT + h) * n_out + r)));
            }
            s = vfmaq_f32(s, scale, vcvtq_f32_s32(isum));
        }
        vst1q_f32(o + r, s);
#else
        for (int t = 0; t < 4; ++t) {
            float s = 0.0f;
            for (int64_t b = 0; b < p->nb; ++b) {
                const float scale = GGML_CPU_FP16_TO_FP32(p->d[b * n_out + r + t]) * dx[b];
                int32_t isum = 0;
                for (int h = 0; h < DOWN_SPLIT; ++h) isum += part[(b * DOWN_SPLIT + h) * n_out + r + t];
                s = fmaf(scale, (float) isum, s);
            }
            o[r + t] = s;
        }
#endif
    }
    if (ith == 0) {
        g_calls++;
        g_ns_fold += now_ns() - t_start;
    }
}

void ggml_bitnet_sparse_stats(uint64_t * up_rows_total, uint64_t * up_rows_live,
                              uint64_t * down_cols_total, uint64_t * down_cols_live, uint64_t * calls) {
    *up_rows_total   = g_up_total.load();
    *up_rows_live    = g_up_live.load();
    *down_cols_total = g_down_total.load();
    *down_cols_live  = g_down_live.load();
    *calls           = g_calls.load();
    if (getenv("GGML_BITNET_SPARSE_PROF")) {
        fprintf(stderr, "bitnet-sparse thread-0 ns: up %llu  down_partial %llu  down_fold %llu\n",
                (unsigned long long) g_ns_up.load(), (unsigned long long) g_ns_part.load(), (unsigned long long) g_ns_fold.load());
    }
}

} // extern "C"
