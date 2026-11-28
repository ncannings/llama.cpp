#pragma once
// Job 127 t8: the Q4_K 8x8 i8mm quants pass with eight SMMLA chains in flight instead of four.
// Bit-identical to ggml_q4_K_8x8x8_quants (the same temporaries times the same scales, added to
// the same finals in the same plane order). Text below the marker is copied byte for byte from
// a standalone tested bench source (not part of this repository), which was
// identity-checked on five shapes, three seeds and extreme activations, and timed in jobs 127b
// and 127c. Include after GGML_Q4K88R8_EPI is defined. Switch: GGML_CPU_Q4K_GEMM (q4k-bank.h).
// ---- copied from kbench.c ----
// The shipped plane runs its two row-pair sets (q8a rows, q8b rows) one after the other, each as
// 4 temporaries with 4 dependent SMMLAs. t8 runs both sets together, k-group by k-group: 8
// temporaries (v24-v31) in flight, activations loaded 4 per k-group (v8-v11), the nibble mask in
// v12 and the two column-pair scales in v13 and v14. Loads per plane stay 26, SMMLA 32, MLA 8.
// Every final (v0-v7, the shipped assignment) receives the same temporaries times the same scales
// in the same plane order as the shipped kernel, so the integer results and everything after them
// are bit-identical.
#define J127_T8_W(MN, ARG)                                   \
    "ldr   q16, [x9, #0]\n"   "ldr   q17, [x9, #64]\n"  "ldr   q18, [x9, #128]\n" "ldr   q19, [x9, #192]\n" \
    "ldr   q20, [x9, #16]\n"  "ldr   q21, [x9, #80]\n"  "ldr   q22, [x9, #144]\n" "ldr   q23, [x9, #208]\n" \
    MN "  v16.16b, v16.16b, " ARG "\n" MN "  v17.16b, v17.16b, " ARG "\n"   \
    MN "  v18.16b, v18.16b, " ARG "\n" MN "  v19.16b, v19.16b, " ARG "\n"   \
    MN "  v20.16b, v20.16b, " ARG "\n" MN "  v21.16b, v21.16b, " ARG "\n"   \
    MN "  v22.16b, v22.16b, " ARG "\n" MN "  v23.16b, v23.16b, " ARG "\n"
#define J127_T8_K(K, WA, WB, BASE)                           \
    "ldr   q8,  [x15, #(" BASE " + 32 * " K ")]\n"            \
    "ldr   q9,  [x15, #(" BASE " + 32 * " K " + 16)]\n"       \
    "ldr   q10, [x16, #(" BASE " + 32 * " K ")]\n"            \
    "ldr   q11, [x16, #(" BASE " + 32 * " K " + 16)]\n"       \
    "smmla v24.4s, " WA ".16b, v8.16b\n"  "smmla v25.4s, " WA ".16b, v9.16b\n"    \
    "smmla v26.4s, " WB ".16b, v8.16b\n"  "smmla v27.4s, " WB ".16b, v9.16b\n"    \
    "smmla v28.4s, " WA ".16b, v10.16b\n" "smmla v29.4s, " WA ".16b, v11.16b\n"   \
    "smmla v30.4s, " WB ".16b, v10.16b\n" "smmla v31.4s, " WB ".16b, v11.16b\n"
#define J127_T8_PLANE(MN, ARG, SCOFF, BASE)                  \
    J127_T8_W(MN, ARG)                                       \
    "ldr   q13, [x10, #(" SCOFF ")]\n" "ldr   q14, [x10, #(" SCOFF " + 16)]\n"   \
    "movi  v24.4s, #0\n" "movi  v25.4s, #0\n" "movi  v26.4s, #0\n" "movi  v27.4s, #0\n"   \
    "movi  v28.4s, #0\n" "movi  v29.4s, #0\n" "movi  v30.4s, #0\n" "movi  v31.4s, #0\n"   \
    J127_T8_K("0", "v16", "v20", BASE) J127_T8_K("1", "v17", "v21", BASE)            \
    J127_T8_K("2", "v18", "v22", BASE) J127_T8_K("3", "v19", "v23", BASE)            \
    "mla   v0.4s, v24.4s, v13.4s\n" "mla   v2.4s, v25.4s, v13.4s\n"                  \
    "mla   v1.4s, v26.4s, v14.4s\n" "mla   v3.4s, v27.4s, v14.4s\n"                  \
    "mla   v4.4s, v28.4s, v13.4s\n" "mla   v6.4s, v29.4s, v13.4s\n"                  \
    "mla   v5.4s, v30.4s, v14.4s\n" "mla   v7.4s, v31.4s, v14.4s\n"
static inline void j127_quants_t8(const uint8_t * q4_qs, const int32_t * tbl, const int8_t * q8a, const int8_t * q8b, int32_t * out) {
    __asm__ volatile(
        "mov   x9,  %[q4]\n" "mov   x10, %[tbl]\n" "mov   x15, %[q8a]\n" "mov   x16, %[q8b]\n" "mov   x8,  #4\n"
        "movi  v12.16b, #0x0f\n"
        "movi  v0.4s, #0\n" "movi  v1.4s, #0\n" "movi  v2.4s, #0\n" "movi  v3.4s, #0\n"
        "movi  v4.4s, #0\n" "movi  v5.4s, #0\n" "movi  v6.4s, #0\n" "movi  v7.4s, #0\n"
        "1:\n"
        J127_T8_PLANE("and ", "v12.16b", "0",  "0")
        J127_T8_PLANE("ushr", "#4",      "64", "128")
        "add   x9,  x9,  #256\n" "add   x10, x10, #128\n" "add   x15, x15, #256\n" "add   x16, x16, #256\n"
        "subs  x8,  x8,  #1\n" "b.ne  1b\n"
        GGML_Q4K88R8_EPI
        :
        : [q4] "r"(q4_qs), [tbl] "r"(tbl), [q8a] "r"(q8a), [q8b] "r"(q8b), [out] "r"(out)
        : "memory", "cc", "x8", "x9", "x10", "x15", "x16",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
