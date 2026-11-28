#pragma once
// Job 127 t8pdtc for the Q4_K 8x8 i8mm GEMM at batched decode (bit-identical to the shipped kernel).
// Text between the "copied" markers is taken byte for byte from the tested bench sources
// (a standalone kernel bench, not part of this repository), which were
// identity-checked against the shipped kernel (five shapes, three seeds, extreme activations,
// faults caught) and timed in jobs 127g to 127i. Only the glue below the markers is new:
// the side table built at repack, its registry, the per-matmul activation preparation and the entry
// point, which reads d, dmin and the nibbles from the unchanged block_q4_Kx8 layout.
// Switch: GGML_CPU_Q4K_GEMM=t8pdtc (repack.cpp).
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <mutex>
#include <atomic>
#include <vector>
#include <algorithm>
static inline void keep_j127c(float32x4_t * acc) { for (int i = 0; i < 16; i++) __asm__ volatile("" : : "w"(acc[i])); }
// ---- copied: l121_part.h mindec ----
static void mindec(const uint8_t * sc, int scoff, int16_t out[8]) {   // GGML_Q4K88R8_MINDEC in C
    uint32_t w11, w13; memcpy(&w11, sc + scoff + 4, 4); memcpy(&w13, sc + scoff + 8, 4);
    uint32_t w12 = w11 & 0x3f3f3f3fu, w14 = (w11 >> 6) & 0x03030303u;
    uint32_t hi = ((w13 >> 4) & 0x0f0f0f0fu) | (w14 << 4);
    uint64_t x = (uint64_t) w12 | ((uint64_t) hi << 32);
    for (int i = 0; i < 8; i++) out[i] = (int16_t) ((x >> (8 * i)) & 0xff);
}

// ---- copied: kbench.c J127_TBL / j127_table_v1c ----
#define J127_TBL(I)                                          \
    "ldr   d31, [%[sc], #(8 * " I ")]\n"                     \
    "sxtl  v31.8h, v31.8b\n"                                 \
    "sxtl  v28.4s, v31.4h\n"                                 \
    "sxtl2 v29.4s, v31.8h\n"                                 \
    "zip1  v24.4s, v28.4s, v28.4s\n"                         \
    "zip2  v25.4s, v28.4s, v28.4s\n"                         \
    "zip1  v26.4s, v29.4s, v29.4s\n"                         \
    "zip2  v27.4s, v29.4s, v29.4s\n"                         \
    "stp   q24, q25, [%[tbl], #(64 * " I ")]\n"              \
    "stp   q26, q27, [%[tbl], #(64 * " I " + 32)]\n"
static inline void j127_table_v1c(const uint8_t * sc8, int32_t * tbl) {
    __asm__ volatile(J127_TBL("0") J127_TBL("1") J127_TBL("2") J127_TBL("3") J127_TBL("4") J127_TBL("5") J127_TBL("6") J127_TBL("7")
        : : [sc] "r"(sc8), [tbl] "r"(tbl) : "memory", "v24", "v25", "v26", "v27", "v28", "v29", "v31");
}

// ---- copied: j127d.h unpack, paired-load plane, t_act, raw quants ----
// the t8pd layout written plane by plane: per (it, h) the 8 raw registers a t8 plane loads (order
// 4 W + K, raw offsets 256 it + 32 h + 16 W + 64 K), masked into sub-block 2 it and shifted into
// 2 it + 1, each stored as 128 contiguous bytes (the same bytes as j127d_unpack(.., 0))
static inline void j127d_unpack_fast(const uint8_t * qs, int8_t * dec) {
    const uint8x16_t m = vdupq_n_u8(0x0f);
    for (int it = 0; it < 4; it++) for (int h = 0; h < 2; h++) {
        const uint8_t * r = qs + 256 * it + 32 * h;
        const uint8x16_t r0 = vld1q_u8(r),      r1 = vld1q_u8(r + 64),  r2 = vld1q_u8(r + 128), r3 = vld1q_u8(r + 192);
        const uint8x16_t r4 = vld1q_u8(r + 16), r5 = vld1q_u8(r + 80),  r6 = vld1q_u8(r + 144), r7 = vld1q_u8(r + 208);
        uint8_t * lo = (uint8_t *) dec + h * 1024 + (2 * it) * 128, * hi = lo + 128;
        vst1q_u8(lo, vandq_u8(r0, m)); vst1q_u8(lo + 16, vandq_u8(r1, m)); vst1q_u8(lo + 32, vandq_u8(r2, m)); vst1q_u8(lo + 48, vandq_u8(r3, m));
        vst1q_u8(lo + 64, vandq_u8(r4, m)); vst1q_u8(lo + 80, vandq_u8(r5, m)); vst1q_u8(lo + 96, vandq_u8(r6, m)); vst1q_u8(lo + 112, vandq_u8(r7, m));
        vst1q_u8(hi, vshrq_n_u8(r0, 4)); vst1q_u8(hi + 16, vshrq_n_u8(r1, 4)); vst1q_u8(hi + 32, vshrq_n_u8(r2, 4)); vst1q_u8(hi + 48, vshrq_n_u8(r3, 4));
        vst1q_u8(hi + 64, vshrq_n_u8(r4, 4)); vst1q_u8(hi + 80, vshrq_n_u8(r5, 4)); vst1q_u8(hi + 96, vshrq_n_u8(r6, 4)); vst1q_u8(hi + 112, vshrq_n_u8(r7, 4));
    }
}
#define J127D_PDL_K(K, WA, WB, BASE)                         \
    "ldp   q8,  q9,  [x15, #(" BASE " + 32 * " K ")]\n"      \
    "ldp   q10, q11, [x16, #(" BASE " + 32 * " K ")]\n"      \
    "smmla v24.4s, " WA ".16b, v8.16b\n"  "smmla v25.4s, " WA ".16b, v9.16b\n"    \
    "smmla v26.4s, " WB ".16b, v8.16b\n"  "smmla v27.4s, " WB ".16b, v9.16b\n"    \
    "smmla v28.4s, " WA ".16b, v10.16b\n" "smmla v29.4s, " WA ".16b, v11.16b\n"   \
    "smmla v30.4s, " WB ".16b, v10.16b\n" "smmla v31.4s, " WB ".16b, v11.16b\n"
#define J127D_PDL_PLANE(WOFF, SCOFF, BASE)                   \
    "ldp   q16, q17, [x9, #(" WOFF ")]\n"      "ldp   q18, q19, [x9, #(" WOFF " + 32)]\n"   \
    "ldp   q20, q21, [x9, #(" WOFF " + 64)]\n" "ldp   q22, q23, [x9, #(" WOFF " + 96)]\n"   \
    "ldp   q13, q14, [x10, #(" SCOFF ")]\n"                   \
    J127D_PDL_K("0", "v16", "v20", BASE) J127D_PDL_K("1", "v17", "v21", BASE)        \
    J127D_PDL_K("2", "v18", "v22", BASE) J127D_PDL_K("3", "v19", "v23", BASE)        \
    "mla   v0.4s, v24.4s, v13.4s\n" "mla   v2.4s, v25.4s, v13.4s\n"                  \
    "mla   v1.4s, v26.4s, v14.4s\n" "mla   v3.4s, v27.4s, v14.4s\n"                  \
    "mla   v4.4s, v28.4s, v13.4s\n" "mla   v6.4s, v29.4s, v13.4s\n"                  \
    "mla   v5.4s, v30.4s, v14.4s\n" "mla   v7.4s, v31.4s, v14.4s\n"
typedef struct { float32x4_t av[4]; int8_t bslo[64], bshi[64]; } t_act;           // per (row block, superblock)
typedef struct { int8_t dec[2048]; int32_t dt[128]; float32x4_t wdv[4], wmv[4]; int8_t minW[64]; } t_slot;
static const t_act * j127d_hoisted_ta = NULL;
static void t_prep_act(const block_q8_Kx4 * qa, const block_q8_Kx4 * qb, t_act * o) {
    for (int a = 0; a < 4; a++) {
        const block_q8_Kx4 * q = a < 2 ? qa : qb; const int rq0 = 2 * (a % 2);
        const float l[4] = {q->d[rq0], q->d[rq0 + 1], q->d[rq0], q->d[rq0 + 1]}; o->av[a] = vld1q_f32(l);
        for (int i = 0; i < 2; i++) for (int sidx = 0; sidx < 8; sidx++) {
            const int rr = rq0 + i, m = sidx / 2, h = sidx % 2, e = 2 * rr + h;         // the shipped ADDP lane (as prep_bs)
            const int v = q->bsums[16 * m + 2 * e] + q->bsums[16 * m + 2 * e + 1];
            const int hi = v >> 6, lo = v - 64 * hi;
            o->bslo[16 * a + 8 * i + sidx] = (int8_t) lo; o->bshi[16 * a + 8 * i + sidx] = (int8_t) hi;
        }
    }
}
static void t_prep_w(const block_q4_Kx8 * q, t_slot * sl) {
    uint8_t mn8[64];
    for (int m = 0; m < 4; m++) for (int h = 0; h < 2; h++) { int16_t t[8]; mindec(q->scales, 24 * m + 12 * h, t); for (int i = 0; i < 8; i++) mn8[16 * m + 8 * h + i] = (uint8_t) t[i]; }
    for (int h = 0; h < 2; h++) for (int W = 0; W < 2; W++) {
        float d[4], dm[4];
        for (int s2 = 0; s2 < 2; s2++) {
            const int c = 4 * h + 2 * W + s2; __fp16 dh, mh; memcpy(&dh, &q->d[c], 2); memcpy(&mh, &q->dmin[c], 2);
            d[2 * s2] = d[2 * s2 + 1] = (float) dh; dm[2 * s2] = dm[2 * s2 + 1] = (float) mh;
            for (int sidx = 0; sidx < 8; sidx++) sl->minW[16 * (2 * h + W) + 8 * s2 + sidx] = (int8_t) mn8[16 * (sidx / 2) + 8 * (sidx % 2) + c];
        }
        sl->wdv[2 * h + W] = vld1q_f32(d); sl->wmv[2 * h + W] = vld1q_f32(dm);
    }
}
// bound only: the same plane without its 8 MLAs (the running T chains are never read)
#define J127D_PDL_PLANE_NOMLA(WOFF, SCOFF, BASE)             \
    "ldp   q16, q17, [x9, #(" WOFF ")]\n"      "ldp   q18, q19, [x9, #(" WOFF " + 32)]\n"   \
    "ldp   q20, q21, [x9, #(" WOFF " + 64)]\n" "ldp   q22, q23, [x9, #(" WOFF " + 96)]\n"   \
    "ldp   q13, q14, [x10, #(" SCOFF ")]\n"                   \
    J127D_PDL_K("0", "v16", "v20", BASE) J127D_PDL_K("1", "v17", "v21", BASE)        \
    J127D_PDL_K("2", "v18", "v22", BASE) J127D_PDL_K("3", "v19", "v23", BASE)
static inline void j127d_quants_nomla(const int8_t * dec, const int32_t * dt, const int8_t * q8a, const int8_t * q8b, int32_t * tiles) {
    __asm__ volatile(
        "mov   x12, #0\n"
        "2:\n"
        "add   x9,  %[q4], x12, lsl #10\n" "add   x10, %[tbl], x12, lsl #5\n" "mov   x15, %[q8a]\n" "mov   x16, %[q8b]\n" "mov   x8,  #4\n"
        "movi  v24.4s, #0\n" "movi  v25.4s, #0\n" "movi  v26.4s, #0\n" "movi  v27.4s, #0\n"
        "movi  v28.4s, #0\n" "movi  v29.4s, #0\n" "movi  v30.4s, #0\n" "movi  v31.4s, #0\n"
        "1:\n"
        J127D_PDL_PLANE_NOMLA("0",   "0",  "0")
        J127D_PDL_PLANE_NOMLA("128", "64", "128")
        "add   x9,  x9,  #256\n" "add   x10, x10, #128\n" "add   x15, x15, #256\n" "add   x16, x16, #256\n"
        "subs  x8,  x8,  #1\n" "b.ne  1b\n"
        "add   x11, %[t], x12, lsl #7\n"
        "stp   q24, q25, [x11, #0]\n" "stp   q26, q27, [x11, #32]\n" "stp   q28, q29, [x11, #64]\n" "stp   q30, q31, [x11, #96]\n"
        "add   x12, x12, #1\n" "cmp   x12, #2\n" "b.ne  2b\n"
        :
        : [q4] "r"(dec), [tbl] "r"(dt), [q8a] "r"(q8a), [q8b] "r"(q8b), [t] "r"(tiles)
        : "memory", "cc", "x8", "x9", "x10", "x11", "x12", "x15", "x16",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
// both halves, finals stored raw: tiles + 32 h ints, tile j = 2 act + W (the shipped final order v0..v7)
static inline void j127d_quants_pdl_raw(const int8_t * dec, const int32_t * dt, const int8_t * q8a, const int8_t * q8b, int32_t * tiles) {
    __asm__ volatile(
        "mov   x12, #0\n"
        "2:\n"
        "add   x9,  %[q4], x12, lsl #10\n" "add   x10, %[tbl], x12, lsl #5\n" "mov   x15, %[q8a]\n" "mov   x16, %[q8b]\n" "mov   x8,  #4\n"
        "movi  v0.4s, #0\n" "movi  v1.4s, #0\n" "movi  v2.4s, #0\n" "movi  v3.4s, #0\n"
        "movi  v4.4s, #0\n" "movi  v5.4s, #0\n" "movi  v6.4s, #0\n" "movi  v7.4s, #0\n"
        "movi  v24.4s, #0\n" "movi  v25.4s, #0\n" "movi  v26.4s, #0\n" "movi  v27.4s, #0\n"
        "movi  v28.4s, #0\n" "movi  v29.4s, #0\n" "movi  v30.4s, #0\n" "movi  v31.4s, #0\n"
        "1:\n"
        J127D_PDL_PLANE("0",   "0",  "0")
        J127D_PDL_PLANE("128", "64", "128")
        "add   x9,  x9,  #256\n" "add   x10, x10, #128\n" "add   x15, x15, #256\n" "add   x16, x16, #256\n"
        "subs  x8,  x8,  #1\n" "b.ne  1b\n"
        "add   x11, %[t], x12, lsl #7\n"
        "stp   q0, q1, [x11, #0]\n" "stp   q2, q3, [x11, #32]\n" "stp   q4, q5, [x11, #64]\n" "stp   q6, q7, [x11, #96]\n"
        "add   x12, x12, #1\n" "cmp   x12, #2\n" "b.ne  2b\n"
        :
        : [q4] "r"(dec), [tbl] "r"(dt), [q8a] "r"(q8a), [q8b] "r"(q8b), [t] "r"(tiles)
        : "memory", "cc", "x8", "x9", "x10", "x11", "x12", "x15", "x16",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// ---- end of copied text ----

// ------------------------------------------------------------------ glue (new)
// Side table per (column block, superblock): t8pdtc's repack-side scale work. dsc8 = the scale
// DIFFERENCES as v1c's 8-byte groups (pack_v1c's decode, then pack_v1cp's s_g - s_(g+1)); minW = the
// mins in the SMMLA operand order (t_prep_w). Built once at load from the repacked block.
typedef struct { uint8_t dsc8[64]; int8_t minW[64]; } j127c_side;
static inline void j127c_build_side(const block_q4_Kx8 * b, j127c_side * o) {
    uint8_t sc8[64];
    for (int j = 0; j < 8; j++) {       // pack_v1c: GGML_Q4K88_DECODE(12 j)
        uint32_t w11, w13; memcpy(&w11, b->scales + 12 * j, 4); memcpy(&w13, b->scales + 12 * j + 8, 4);
        uint32_t lo = w11 & 0x3f3f3f3fu, w14 = (w11 >> 6) & 0x03030303u, hi = (w13 & 0x0f0f0f0fu) | (w14 << 4);
        memcpy(sc8 + 8 * j, &lo, 4); memcpy(sc8 + 8 * j + 4, &hi, 4);
    }
    memcpy(o->dsc8, sc8, 64);           // pack_v1cp: differences, the last group as is
    for (int I = 0; I < 7; I++) for (int j = 0; j < 8; j++) o->dsc8[8 * I + j] = (uint8_t) (int8_t) ((int) sc8[8 * I + j] - (int) sc8[8 * (I + 1) + j]);
    t_slot tmp; t_prep_w(b, &tmp); memcpy(o->minW, tmp.minW, 64);
}
// registry: repacked tensor data range -> its side table
struct j127c_reg { const char * lo; const char * hi; const j127c_side * side; int64_t nb; };
static std::mutex j127c_mu; static std::vector<j127c_reg> j127c_regs;
static std::atomic<unsigned> j127c_regs_gen{1};   // bumped on every registration: invalidates thread caches
static inline void j127c_register(const void * data, size_t bytes, const j127c_side * side, int64_t nb) {
    // a tensor repacked where an earlier one lived (buffers are freed and reused) supersedes it: every
    // entry overlapping the new range is dropped and its side table freed, so a lookup can never find
    // a stale table. Registration happens at load, never while a matmul reads the registry.
    std::lock_guard<std::mutex> g(j127c_mu);
    const char * lo = (const char *) data, * hi = lo + bytes;
    for (size_t i = 0; i < j127c_regs.size();) {
        if (j127c_regs[i].lo < hi && lo < j127c_regs[i].hi) { free((void *) j127c_regs[i].side); j127c_regs.erase(j127c_regs.begin() + i); }
        else i++;
    }
    j127c_regs.push_back({lo, hi, side, nb});
    j127c_regs_gen.fetch_add(1, std::memory_order_release);
}
// group-aware lookup (v2): keyed by the tensor's data pointer, never by what a thread last saw. The
// registry is filled at load and only read at compute; a thread_local one-entry cache of the last hit
// range (validated by the key on every call) avoids the mutex on the hot path.
static inline const j127c_side * j127c_side_of(const void * data, size_t bytes) {   // side of a WHOLE registered tensor, or NULL
    static thread_local const char * c_lo = NULL; static thread_local const char * c_hi = NULL; static thread_local const j127c_side * c_side = NULL;
    static thread_local unsigned c_gen = 0;
    const char * p = (const char *) data;
    const unsigned gen = j127c_regs_gen.load(std::memory_order_acquire);
    if (c_gen != gen || !(p >= c_lo && p + bytes <= c_hi)) {
        c_gen = gen;
        std::lock_guard<std::mutex> g(j127c_mu);
        c_lo = c_hi = NULL; c_side = NULL;
        for (const auto & r : j127c_regs) if (p >= r.lo && p < r.hi) { c_lo = r.lo; c_hi = r.hi; c_side = r.side; break; }
        if (!(p >= c_lo && p + bytes <= c_hi)) return NULL;
    }
    return c_side + (p - c_lo) / sizeof(block_q4_Kx8);
}
static inline const j127c_side * j127c_lookup(const void * p) {   // side entry of the block at p, or NULL
    std::lock_guard<std::mutex> g(j127c_mu);
    for (const auto & r : j127c_regs) if ((const char *) p >= r.lo && (const char *) p < r.hi)
        return r.side + ((const char *) p - r.lo) / sizeof(block_q4_Kx8);
    return NULL;
}
// engagement counter: every entry into the t8pdtc kernel counts; with GGML_J127C_COUNT set the total is
// printed to stderr at exit ("J127C t8pdtc calls=N"), so a gate can prove the path ran in the model
#include <atomic>
#include <cstdio>
static std::atomic<long> j127c_calls{0};
struct j127c_report { ~j127c_report() { if (getenv("GGML_J127C_COUNT")) fprintf(stderr, "J127C t8pdtc calls=%ld\n", j127c_calls.load()); } };
static j127c_report j127c_report_at_exit;
typedef struct { int8_t dec[2048]; int32_t dt[128]; float32x4_t wdv[4], wmv[4]; } j127c_slot;
// kern_pdtc (j127d.h) with d, dmin and the nibbles read from block_q4_Kx8 and dsc8/minW from the side table;
// columns [0, nxb) blocks of 8 from W/side (already offset to the chunk), rows nr (multiple of 8, at most 128)
static void j127c_gemm(int n, float * s, size_t bs, const block_q4_Kx8 * W, const j127c_side * SD, const block_q8_Kx4 * q8,
                       const t_act * TA, int nr, int nxb) {
    j127c_calls.fetch_add(1, std::memory_order_relaxed);
    const int nb = n / QK_K, ny = nr / 8, S = nb < 16 ? nb : 16;
    static thread_local std::vector<j127c_slot> slotv; if ((int) slotv.size() < S) slotv.resize(S);
    j127c_slot * slot = slotv.data();
    alignas(16) int32_t tiles[64];
    float32x4_t accs[16][16];
    for (int x = 0; x < nxb; x++) {
        for (int yi = 0; yi < ny; yi++) for (int i = 0; i < 16; i++) accs[yi][i] = vdupq_n_f32(0);
        for (int b0 = 0; b0 < nb; b0 += S) {
            const int b1 = b0 + S < nb ? b0 + S : nb;
            for (int b = b0; b < b1; b++) {
                const block_q4_Kx8 * q = W + (size_t) x * nb + b; const j127c_side * sd = SD + (size_t) x * nb + b; j127c_slot * sl = &slot[b - b0];
                j127_table_v1c(sd->dsc8, sl->dt);
                j127d_unpack_fast(q->qs, sl->dec);
                const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const __fp16 *) q->d)), d1 = vcvt_f32_f16(vld1_f16((const __fp16 *) q->d + 4));
                const float32x4_t m0 = vcvt_f32_f16(vld1_f16((const __fp16 *) q->dmin)), m1 = vcvt_f32_f16(vld1_f16((const __fp16 *) q->dmin + 4));
                sl->wdv[0] = vzip1q_f32(d0, d0); sl->wdv[1] = vzip2q_f32(d0, d0); sl->wdv[2] = vzip1q_f32(d1, d1); sl->wdv[3] = vzip2q_f32(d1, d1);
                sl->wmv[0] = vzip1q_f32(m0, m0); sl->wmv[1] = vzip2q_f32(m0, m0); sl->wmv[2] = vzip1q_f32(m1, m1); sl->wmv[3] = vzip2q_f32(m1, m1);
            }
            for (int yi = 0; yi < ny; yi++) {
                const block_q8_Kx4 * qa = q8 + (size_t) (2 * yi) * nb, * qb = q8 + (size_t) (2 * yi + 1) * nb;
                float32x4_t * acc = accs[yi];
                for (int b = b0; b < b1; b++) {
                    const j127c_slot * sl = &slot[b - b0]; const int8_t * minW = SD[(size_t) x * nb + b].minW;
                    j127d_quants_pdl_raw(sl->dec, sl->dt, qa[b].qs, qb[b].qs, tiles);
#if defined(GGML_J127C_FAULT)
                    tiles[0] ^= 0x1000;   // DELIBERATELY BROKEN BUILD for the gate check (every superblock, bit 12, so a
                                          // 2-chunk perplexity can show it). Never defined in a real build.
#endif
                    const t_act * ta = &TA[(size_t) yi * nb + b];
                    for (int h = 0; h < 2; h++) for (int j = 0; j < 8; j++) {
                        const int t = 8 * h + j, w = 2 * h + (j & 1), a = j >> 1;
                        const int8x16_t mw = vld1q_s8(minW + 16 * w);
                        const int32x4_t mlo = vmmlaq_s32(vdupq_n_s32(0), mw, vld1q_s8(ta->bslo + 16 * a));
                        const int32x4_t mhi = vmmlaq_s32(vdupq_n_s32(0), mw, vld1q_s8(ta->bshi + 16 * a));
                        const int32x4_t mins = vaddq_s32(mlo, vshlq_n_s32(mhi, 6));
                        acc[t] = vmlsq_f32(acc[t], vcvtq_f32_s32(mins), vmulq_f32(sl->wmv[w], ta->av[a]));
                        acc[t] = vmlaq_f32(acc[t], vcvtq_f32_s32(vld1q_s32(tiles + 4 * t)), vmulq_f32(sl->wdv[w], ta->av[a]));
                    }
                }
            }
        }
        for (int yi = 0; yi < ny; yi++) for (int h = 0; h < 2; h++) for (int a = 0; a < 4; a++) {
            const float32x4_t A = accs[yi][8 * h + 2 * a], B = accs[yi][8 * h + 2 * a + 1];
            vst1q_f32(s + (size_t) (8 * yi + 2 * a) * bs + x * 8 + 4 * h, vuzp1q_f32(A, B));
            vst1q_f32(s + (size_t) (8 * yi + 2 * a + 1) * bs + x * 8 + 4 * h, vuzp2q_f32(A, B));
        }
    }
}
