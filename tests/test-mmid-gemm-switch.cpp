// The MUL_MAT_ID batched expert GEMM must agree with the per-row GEMV it replaces THROUGH
// THE WHOLE OP, not only in the kernel: the same work partition, the same work stealing, the
// same short-group padding, the same threads.
//
// One graph, one set of weights, one routing, run twice in the same process with
// GGML_CPU_MMID_GEMM flipped between "off" (one GEMV per row, which is stock's dispatch for
// this op) and the default "safe" (batched wherever the GEMM is bit-identical to that GEMV).
// Every output float must match bit for bit.
//
//   Q4_K   batched in "safe", through ggml_gemm_q4_K_8x8_q8_K_gemvorder. The claim.
//   Q6_K   batched in "safe" through the ordinary GEMM, because for Q6_K the GEMM and the
//          GEMV both convert once per superblock and there is nothing to disagree about.
//          Carried here because a Q4_K_M MoE has Q6_K expert tensors as well, so that has
//          to be shown rather than assumed.
//   Q5_K   NOT batched in "safe": same fold mismatch as Q4_K and no gemv-order kernel was
//          written for it. Carried so that the exclusion is measured rather than asserted.
//   TQ2_0  batched in "safe" through its own exact GEMM. The arm that must not regress.
//
// Thread counts 1, 4 and 10 are all run: the thread count selects the work partition as well
// as the number of workers, and 88 routed rows carry more than 10 work items at every count.
// Row counts per expert cover every remainder of 4, with and without a preceding full group.
//
// "on" is also run, on Q4_K only, and must DIFFER somewhere. That is the pre-fix behaviour
// and a test that cannot fail is not a test.
//
// optplat campaign 1 (branch dsv4-j227-optplat-c1): "safe" runs whichever of the c1 paths
// GGML_CPU_OPTPLAT_C1 selects (grouped expert items, prefetch, kq4, kq6; all by default). The switch
// is read once per process, so run this test once per setting, for example unset, "off",
// "group,pf", "kq4" and "group,kq6,trace" (trace prints the item and kernel call counts at exit,
// which must be non-zero for the parts named).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "mmid-gemm.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static ggml_backend_buffer_type_t find_repack_buft(void) {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    auto * get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (get_extra_bufts == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_buffer_type_t * bufts = get_extra_bufts(dev);
    while (bufts && *bufts) {
        if (strcmp(ggml_backend_buft_name(*bufts), "CPU_REPACK") == 0) {
            return *bufts;
        }
        bufts++;
    }
    return nullptr;
}

static bool type_is_repacked(ggml_backend_buffer_type_t buft, ggml_type wtype, int64_t k, int64_t n) {
    ggml_init_params wp = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context * ctx_w = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_3d(ctx_w, wtype, k, n, 2);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    const bool repacked = buf_w != nullptr && w->extra != nullptr;
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return repacked;
}

static std::vector<int32_t> ids_from_counts(const int counts[4], int64_t n_as, int64_t n_slots) {
    std::vector<int> left(counts, counts + n_as);
    std::vector<int32_t> ids;
    ids.reserve(n_slots);
    while ((int64_t) ids.size() < n_slots) {
        for (int64_t e = 0; e < n_as; e++) {
            if (left[e] > 0 && (int64_t) ids.size() < n_slots) {
                ids.push_back((int32_t) e);
                left[e]--;
            }
        }
    }
    return ids;
}

static bool run_mul_mat_id(ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type wtype,
                           const std::vector<uint8_t> & w_q, int64_t K, int64_t N, int64_t n_as,
                           const std::vector<float> & x, int64_t n_used, int64_t n_tok,
                           const std::vector<int32_t> & ids_v, std::vector<float> & out) {
    ggml_init_params wp = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context * ctx_w = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_3d(ctx_w, wtype, K, N, n_as);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    if (buf_w == nullptr || w->extra == nullptr) {
        fprintf(stderr, "no repack variant for %s on this CPU\n", ggml_type_name(wtype));
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        return false;
    }
    ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());

    ggml_init_params cp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * xt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tok);
    ggml_tensor * idt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * y   = ggml_mul_mat_id(ctx, w, xt, idt);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(xt,  x.data(),     0, x.size() * sizeof(float));
    ggml_backend_tensor_set(idt, ids_v.data(), 0, ids_v.size() * sizeof(int32_t));

    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return ok;
}

static void set_arm(const char * v) {
    setenv("GGML_CPU_MMID_GEMM", v, 1);
    ggml_cpu_mmid_gemm_init();   // the switch is cached, so make it re-read
}

int main(void) {
    // fork: this test exercises fork code paths, so it turns on the switches they sit behind
    // (unless the caller set them)
    setenv("GGML_CPU_TQ2_REPACK", "on", 0);

    ggml_backend_load_all();

    ggml_backend_buffer_type_t buft = find_repack_buft();
    if (buft == nullptr) {
        printf("test-mmid-gemm-switch: SKIP (no CPU_REPACK buffer type in this build)\n");
        return 0;
    }

    const int64_t K    = 2048;
    const int64_t N    = 512;
    const int64_t n_as = 4;

    if (!type_is_repacked(buft, GGML_TYPE_Q4_K, K, N)) {
        printf("test-mmid-gemm-switch: SKIP (no Q4_K repack variant registered for this CPU)\n");
        return 0;
    }

    const ggml_type wtypes[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_TQ2_0 };
    const int       threads[] = { 1, 4, 10 };
    // rows per expert: every remainder of 4, with and without a preceding full group, plus
    // two routings big enough to carry more than 10 work items at every thread count
    // optplat c1: experts with no rows, and experts just above one 32-row grouped item. (ids_from_counts
    // deals round robin, so a routing whose last rows all go to one expert gives a token the same expert
    // twice, which no top-k router does; such routings differ by one row in every arm, base included.)
    const int routings[9][4] = { { 1, 1, 1, 1 }, { 2, 3, 4, 1 }, { 6, 7, 2, 3 },
                                 { 8, 8, 8, 8 }, { 40, 9, 23, 16 }, { 17, 31, 22, 18 },
                                 { 33, 33, 33, 1 }, { 0, 34, 33, 33 }, { 0, 1, 0, 1 } };

    std::mt19937 rng(20260923);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    int  fails      = 0;
    long checked    = 0;
    long fast_moved = 0;   // floats the pre-fix arm moves on Q4_K; must be > 0

    for (const ggml_type wtype : wtypes) {
        if (!type_is_repacked(buft, wtype, K, N)) {
            printf("  %-6s: no repack variant on this CPU, skipped\n", ggml_type_name(wtype));
            continue;
        }

        std::vector<float> w_f(K * N * n_as);
        for (auto & v : w_f) {
            v = dist(rng);
        }
        std::vector<uint8_t> w_q(ggml_row_size(wtype, K) * N * n_as);
        ggml_quantize_chunk(wtype, w_f.data(), w_q.data(), 0, N * n_as, K, nullptr);

        for (const int nth : threads) {
            ggml_backend_t backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(backend, nth);

            for (const auto & counts : routings) {
                const int64_t n_used = 2;
                const int64_t n_rows = counts[0] + counts[1] + counts[2] + counts[3];
                if (n_rows % n_used != 0) {
                    continue;
                }
                const int64_t n_tok = n_rows / n_used;

                std::vector<float> x(K * n_used * n_tok);
                for (auto & v : x) {
                    v = dist(rng);
                }
                const std::vector<int32_t> ids = ids_from_counts(counts, n_as, n_used * n_tok);

                std::vector<float> out_off, out_safe, out_on;

                set_arm("off");
                if (!run_mul_mat_id(backend, buft, wtype, w_q, K, N, n_as, x, n_used, n_tok, ids, out_off)) { return 1; }
                set_arm("safe");
                if (!run_mul_mat_id(backend, buft, wtype, w_q, K, N, n_as, x, n_used, n_tok, ids, out_safe)) { return 1; }
                set_arm("on");
                if (!run_mul_mat_id(backend, buft, wtype, w_q, K, N, n_as, x, n_used, n_tok, ids, out_on)) { return 1; }

                size_t d_safe = 0, d_on = 0;
                for (size_t i = 0; i < out_off.size(); i++) {
                    if (memcmp(&out_off[i], &out_safe[i], sizeof(float)) != 0) { d_safe++; }
                    if (memcmp(&out_off[i], &out_on[i],   sizeof(float)) != 0) { d_on++; }
                }
                checked += (long) out_off.size();
                if (wtype == GGML_TYPE_Q4_K) {
                    fast_moved += (long) d_on;
                }

                const bool ok = (d_safe == 0);
                printf("%-6s t=%2d rows=%d/%d/%d/%d  safe vs off: %zu differing -> %-9s | on vs off: %zu differing\n",
                       ggml_type_name(wtype), nth, counts[0], counts[1], counts[2], counts[3],
                       d_safe, ok ? "IDENTICAL" : "DIFFER", d_on);
                if (!ok) {
                    fails++;
                }
            }
            ggml_backend_free(backend);
        }
    }

    if (fast_moved == 0) {
        printf("\nCONTROL FAILED: GGML_CPU_MMID_GEMM=on changed nothing on Q4_K, so this test could not "
               "have detected the difference it exists to detect\n");
        fails++;
    }

    printf("\ntest-mmid-gemm-switch: %s (%ld floats compared, control moved %ld)\n",
           fails == 0 ? "PASS" : "FAIL", checked, fast_moved);
    return fails == 0 ? 0 : 1;
}
