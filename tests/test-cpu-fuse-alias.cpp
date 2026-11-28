// test-cpu-fuse-alias.cpp: the CPU fusions ADD + RMS_NORM + MUL and RMS_NORM + MUL must give the
// unfused answer when the graph allocator has placed the fused output over an input that dies
// inside the fused group, at an offset.
//
// Unfused, every node ends at a pool barrier, so the allocator may legally reuse the buffer of an
// input that is dead after node k for the output of node k + 1, at any offset. A fused kernel
// writes node k + 1's rows while it is still reading node k's inputs, so such a placement makes it
// overwrite rows it (or another thread) has not read yet. That is the fork fault that gave
// Qwen3-30B-A3B validation perplexity 132 instead of 9.11 at expert_used_count = 4: in the last
// layer the RMS_NORM/MUL output sat 65.5 rows into the ADD's freed second source.
//
// The test places the tensors by hand where the allocator may place them (the MUL output 1.5 rows
// above the start of the dying input, so the clobber hits rows not yet read whatever the thread
// timing), runs the real graph executor at 1 and 4 threads and compares every output row with a
// scalar reference. Control cases (disjoint output; output exactly in place over the input) must
// pass on any build; the offset cases fail on a build that fuses regardless of overlap.

#include "ggml.h"
#include <cstdlib>
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const int64_t NE0  = 256;
static const int64_t ROWS = 64;
static const float   EPS  = 1e-6f;

enum place { DISJOINT, EXACT, ABOVE };
static const char * place_name(place p) { return p == DISJOINT ? "disjoint" : p == EXACT ? "exact" : "above+1.5rows"; }

static float frand(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return ((s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

static void ref_norm(const float * z, const float * w, float * y) {
    double sum = 0.0;
    for (int64_t i = 0; i < NE0; i++) { sum += (double) z[i] * z[i]; }
    const float scale = 1.0f / sqrtf((float) (sum / NE0) + EPS);
    for (int64_t i = 0; i < NE0; i++) { y[i] = z[i] * scale * w[i]; }
}

static double max_rel_err(const float * got, const float * want, int64_t n) {
    double e = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double) got[i] - want[i]) / (fabs((double) want[i]) + 1e-3);
        if (!(d <= e)) { e = d; }   // NaN counts as an error
    }
    return e;
}

// with_add: ADD(a, b) -> RMS_NORM -> MUL(w); the dying input is b.
// otherwise: RMS_NORM(x) -> MUL(w); the dying input is x.
static bool run_case(bool with_add, place p, int nth) {
    const size_t row = NE0 * sizeof(float);
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    // one arena holds the dying input plus slack, so an output placed above it stays in bounds
    ggml_tensor * arena = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (ROWS + 4) * NE0);
    char * base = (char *) arena->data;

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE0, ROWS);
    ggml_tensor * d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NE0, ROWS);   // the dying input (b or x)
    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NE0);
    d->data = base;

    uint32_t s = 12345u + (with_add ? 1 : 0);
    std::vector<float> ha(ROWS * NE0), hd(ROWS * NE0), hw(NE0);
    for (auto & v : ha) { v = frand(s); }
    for (auto & v : hd) { v = frand(s); }
    for (auto & v : hw) { v = 0.5f + frand(s); }

    ggml_tensor * z   = with_add ? ggml_add(ctx, a, d) : nullptr;
    ggml_tensor * nrm = ggml_rms_norm(ctx, with_add ? z : d, EPS);
    ggml_tensor * y   = ggml_mul(ctx, nrm, w);

    if (p == EXACT) {
        y->data = d->data;
    } else if (p == ABOVE) {
        y->data = base + row + row / 2;
    }
    // the norm's own output: in the ADD case it may share the dying input's bytes too (it is
    // written after the ADD's barrier when unfused); in the norm-only case it must not overlap
    // its own live source, so it keeps its own buffer
    if (with_add) {
        nrm->data = y->data;
    }
    for (int64_t i = 0; i < ROWS * NE0; i++) { ((float *) y->data)[i] = NAN; }   // poison
    if (with_add) { for (int64_t i = 0; i < ROWS * NE0; i++) { ((float *) z->data)[i] = NAN; } }
    // inputs last: where the output overlaps the dying input, the input bytes win
    memcpy(a->data, ha.data(), ha.size() * sizeof(float));
    memcpy(d->data, hd.data(), hd.size() * sizeof(float));
    memcpy(w->data, hw.data(), hw.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, nth);

    std::vector<float> hz(ROWS * NE0), hy(ROWS * NE0);
    for (int64_t r = 0; r < ROWS; r++) {
        for (int64_t i = 0; i < NE0; i++) {
            hz[r * NE0 + i] = with_add ? ha[r * NE0 + i] + hd[r * NE0 + i] : hd[r * NE0 + i];
        }
        ref_norm(&hz[r * NE0], hw.data(), &hy[r * NE0]);
    }
    double ez = with_add ? max_rel_err((const float *) z->data, hz.data(), ROWS * NE0) : 0.0;
    double ey = max_rel_err((const float *) y->data, hy.data(), ROWS * NE0);
    const bool ok = ez <= 1e-5 && ey <= 1e-4;
    printf("%-4s %-15s nth=%d  add_err=%.3g  out_err=%.3g  %s\n", with_add ? "ADD" : "NORM", place_name(p), nth, ez, ey, ok ? "ok" : "FAIL");
    ggml_free(ctx);
    return ok;
}

int main(void) {
    // fork: this test exercises fork code paths, so it turns on the switches they sit behind
    // (unless the caller set them)
    setenv("GGML_CPU_ADDNORM", "on", 0);

    int fails = 0;
    for (int with_add = 1; with_add >= 0; with_add--) {
        for (place p : { DISJOINT, EXACT, ABOVE }) {
            for (int nth : { 1, 4 }) {
                fails += run_case(with_add != 0, p, nth) ? 0 : 1;
            }
        }
    }
    printf("%s (%d failing case%s)\n", fails ? "FAIL" : "PASS", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
