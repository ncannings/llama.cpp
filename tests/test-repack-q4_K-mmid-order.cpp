// Holds the q4_K MUL_MAT_ID expert GEMM to the per-row GEMV it replaces, BIT FOR BIT, and
// shows in the same run that the check CAN fail.
//
// Stock llama.cpp runs MUL_MAT_ID over a repacked weight one ggml_gemv_q4_K_8x8_q8_K per
// routed row. Our expert path batches four rows into a 4-row GEMM instead. The two are only
// interchangeable if they agree bit for bit, and the superblock-order GEMM does not: it
// keeps one int32 accumulator per output lane for a whole superblock and converts it to
// float once, where the GEMV converts each of the eight sub-block halves on its own and
// folds eight times, and it subtracts the mins before those folds rather than after. The
// integers are the same; the float rounding is not.
//
// Three kernels, one activation panel, one weight matrix:
//   reference  ggml_gemv_q4_K_8x8_q8_K, once per row, on the un-interleaved q8_K rows.
//   candidate  ggml_gemm_q4_K_8x8_q8_K_gemvorder, the kernel the expert path now uses.
//              MUST be identical to the reference. Max diff must be exactly 0.
//   control    ggml_gemm_q4_K_8x8_q8_K, the superblock-order GEMM the dense MUL_MAT path
//              keeps. MUST differ somewhere, or this test could not have failed and is no
//              evidence. The run reports both directions.
//
// The panel is built by permuting four already quantised q8_K rows exactly as
// forward_mul_mat_id's interleave_rows does, so the reference and the candidates are fed the
// same quantised activations and the only variable left is the kernel.
//
// Row counts 2, 3 and 4 are run: a short group is zero padded to four and the padded rows
// must not be able to move a real one, which is checked by comparing the real rows only.

#include "ggml.h"
#include "ggml-cpu.h"

#include "repack.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#    define TEST_Q4K_MMID_ACTIVE 1
#endif

#if defined(TEST_Q4K_MMID_ACTIVE)

int main(void) {
    const int K  = 2048;      // n, the reduction dimension
    const int NC = 1024;      // columns
    const int nb = K / QK_K;  // superblocks per row
    const int ng = NC / 8;    // interleaved column groups

    const int row_counts[] = { 2, 3, 4 };

    std::mt19937 rng(20260923);
    std::uniform_int_distribution<int>    byte_dist(0, 255);
    std::uniform_int_distribution<int>    q8_dist(-127, 127);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.01f);

    // Random q4_Kx8 weights. Every bit pattern is a legal repacked block: the 6-bit scales
    // and mins are carved out of scales[] by mask and shift, and qs[] is raw nibbles.
    std::vector<block_q4_Kx8> q4((size_t) ng * nb);
    for (auto & blk : q4) {
        for (int i = 0; i < 8; i++) {
            blk.d[i]    = ggml_fp32_to_fp16(d_dist(rng));
            blk.dmin[i] = ggml_fp32_to_fp16(d_dist(rng) * 0.25f);
        }
        for (int i = 0; i < 96; i++) {
            blk.scales[i] = (uint8_t) byte_dist(rng);
        }
        for (int i = 0; i < 1024; i++) {
            blk.qs[i] = (uint8_t) byte_dist(rng);
        }
    }

    int    fails        = 0;
    double worst        = 0.0;
    size_t bad_bits     = 0;
    size_t control_diff = 0;  // how many floats the superblock-order gemm moves

    for (const int nr_real : row_counts) {
        // four quantised activation rows, the last 4 - nr_real of them all zero, which is
        // what a zero padded source row quantises to
        std::vector<std::vector<block_q8_K>> rows(4, std::vector<block_q8_K>(nb));
        for (int r = 0; r < 4; r++) {
            for (int b = 0; b < nb; b++) {
                block_q8_K & x = rows[r][b];
                memset(&x, 0, sizeof(x));
                if (r >= nr_real) {
                    continue;
                }
                x.d = d_dist(rng) * 20.0f;
                for (int i = 0; i < QK_K; i++) {
                    x.qs[i] = (int8_t) q8_dist(rng);
                }
                for (int sb = 0; sb < QK_K / 16; sb++) {
                    int sum = 0;
                    for (int e = 0; e < 16; e++) {
                        sum += x.qs[sb * 16 + e];
                    }
                    x.bsums[sb] = (int16_t) sum;
                }
            }
        }

        // the same permutation forward_mul_mat_id's interleave_rows applies, blck_size 8
        std::vector<block_q8_Kx4> panel(nb);
        for (int b = 0; b < nb; b++) {
            block_q8_Kx4 & y = panel[b];
            memset(&y, 0, sizeof(y));
            for (int r = 0; r < 4; r++) {
                const block_q8_K & x = rows[r][b];
                y.d[r] = x.d;
                for (int c = 0; c < QK_K / 8; c++) {
                    memcpy(y.qs + c * 4 * 8 + r * 8, x.qs + c * 8, 8);
                }
                for (int sb = 0; sb < QK_K / 16; sb++) {
                    y.bsums[(sb >> 2) * 16 + r * 4 + (sb & 3)] = x.bsums[sb];
                }
            }
        }

        std::vector<float> out_ref((size_t) 4 * NC, 0.0f);
        std::vector<float> out_new((size_t) 4 * NC, 0.0f);
        std::vector<float> out_ctl((size_t) 4 * NC, 0.0f);

        for (int r = 0; r < nr_real; r++) {
            ggml_gemv_q4_K_8x8_q8_K(K, out_ref.data() + (size_t) r * NC, NC, q4.data(), rows[r].data(), 1, NC);
        }
        ggml_gemm_q4_K_8x8_q8_K_gemvorder(K, out_new.data(), NC, q4.data(), panel.data(), 4, NC);
        ggml_gemm_q4_K_8x8_q8_K(K, out_ctl.data(), NC, q4.data(), panel.data(), 4, NC);

        size_t differing = 0;
        size_t differing_ctl = 0;
        double maxdiff = 0.0;
        double maxdiff_ctl = 0.0;
        for (int r = 0; r < nr_real; r++) {  // only the real rows are the claim
            for (int c = 0; c < NC; c++) {
                const size_t idx = (size_t) r * NC + c;
                if (memcmp(&out_ref[idx], &out_new[idx], sizeof(float)) != 0) {
                    differing++;
                }
                const double d = std::fabs((double) out_ref[idx] - (double) out_new[idx]);
                if (d > maxdiff) {
                    maxdiff = d;
                }
                if (memcmp(&out_ref[idx], &out_ctl[idx], sizeof(float)) != 0) {
                    differing_ctl++;
                }
                const double dc = std::fabs((double) out_ref[idx] - (double) out_ctl[idx]);
                if (dc > maxdiff_ctl) {
                    maxdiff_ctl = dc;
                }
            }
        }
        if (maxdiff > worst) {
            worst = maxdiff;
        }
        bad_bits += differing;
        control_diff += differing_ctl;

        const bool ok = (maxdiff == 0.0 && differing == 0);
        printf("rows %d: gemv-order vs per-row gemv  max diff %.17g, differing %zu -> %s   "
               "| superblock-order gemm vs the same gemv  max diff %.17g, differing %zu\n",
               nr_real, maxdiff, differing, ok ? "IDENTICAL" : "DIFFER", maxdiff_ctl, differing_ctl);
        if (!ok) {
            fails++;
        }
    }

    // A check that cannot fail is not a check. The superblock-order gemm is the thing this
    // path used to run and it must be caught here.
    if (control_diff == 0) {
        printf("\nCONTROL FAILED: the superblock-order gemm agreed with the gemv everywhere, so this "
               "test could not have detected the difference it exists to detect\n");
        fails++;
    }

    printf("\nq4_K MUL_MAT_ID gemv-order gemm vs per-row gemv: %s (worst max diff %.17g, %zu differing floats; "
           "control moved %zu floats)\n",
           fails == 0 ? "PASS" : "FAIL", worst, bad_bits, control_diff);
    return fails == 0 ? 0 : 1;
}

#else

int main(void) {
    printf("q4_K MUL_MAT_ID gemm order test: skipped, needs aarch64 NEON\n");
    return 0;
}

#endif
