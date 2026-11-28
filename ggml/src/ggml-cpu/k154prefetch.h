// Job 154 (tier 1 by construction: no arithmetic change; GGML_CPU_XL_PREFETCH=on, default off): cross-layer weight
// prefetch for decode.
//
// Hypothesis: at one-user decode the matmuls stream their weights from DRAM while the non-matmul ops between them
// (attention, the indexer, norms, routing, the small elementwise ops) leave the memory system mostly idle. If, at the
// start of every non-matmul node, each thread issues PRFM PLDL2KEEP over the part of the NEXT matmul's weights its first
// chunk will read (static first-chunk ownership: chunk ith), that part is in L2 when the matmul starts, and the
// matmul's DRAM time shrinks by up to the share of its bytes the first chunks cover.
//
// What is prefetched (a hint only; the matmul's own schedule is unchanged, so a wrong guess costs bandwidth, never a
// byte of output):
//   MUL_MAT (src1 at most 8 tokens): rows [ith d, (ith + 1) d) of every src0 plane, d = ceil(nr0 / (nth C)) rounded up
//     to 8, C = ggml_tail_mm_chunks() for repacked weights (src0->extra set) and 1 on the generic path (which re-chunks
//     by thread at decode).
//   MUL_MAT_ID (at most 8 tokens): the column-steal deal at decode (jobs 134 and 151 give every active expert
//     per = ceil(4 nth / active) column chunks, dealt in ascending expert order): chunk ith. The routing ids must already
//     be computed: if their producer is the current node or later, the thread waits for a later node of the same gap.
//   At most 1 MB per thread and matmul (half a Neoverse V2 L2).
// Ablate: GGML_CPU_XL_PREFETCH unset or off. GGML_CPU_J154_STATS=1 prints at exit the bursts issued for MUL_MAT and for
// MUL_MAT_ID, the bursts deferred because the routing was not yet computed, and the bytes prefetched.
// -DGGML_BANK154_FAULT: when thread 0 issues a burst, it also adds 1.0 to the first float of the current node's computed
// F32 input (a one-ulp nudge was absorbed by the next matmul's activation quantisation) (the byte test must catch it; it proves the hook runs where the test looks).
#pragma once
#include <limits.h>
#include <stdatomic.h>

static atomic_int   k154_flag = -1;   // bit 0: switch on; bit 1: stats on
static atomic_llong k154_n_mm, k154_n_mmid, k154_n_defer, k154_bytes;
static void k154_report(void) {
    fprintf(stderr, "job154 stats: bursts MUL_MAT %lld, MUL_MAT_ID %lld, deferred %lld, bytes %lld\n",
            (long long) atomic_load(&k154_n_mm), (long long) atomic_load(&k154_n_mmid),
            (long long) atomic_load(&k154_n_defer), (long long) atomic_load(&k154_bytes));
}
static inline int k154_flags(void) {
    int v = atomic_load_explicit(&k154_flag, memory_order_relaxed);
    if (v < 0) {
        const char * e  = getenv("GGML_CPU_XL_PREFETCH");
        const char * st = getenv("GGML_CPU_J154_STATS");
        v = (e && strcmp(e, "on") == 0 ? 1 : 0) | (st && strcmp(st, "1") == 0 ? 2 : 0);
        int expected = -1;
        if (atomic_compare_exchange_strong(&k154_flag, &expected, v) && (v & 2)) { atexit(k154_report); }
        v = atomic_load(&k154_flag);
    }
    return v;
}

struct k154_state { int next_mm; int valid_until; int done_for; };
static inline void k154_state_init(struct k154_state * st) { st->next_mm = -1; st->valid_until = -1; st->done_for = -1; }

static inline bool k154_is_mm(const struct ggml_tensor * t) { return t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID; }
static inline const struct ggml_tensor * k154_base(const struct ggml_tensor * t) { while (t->view_src) { t = t->view_src; } return t; }

static inline size_t k154_prfm(const char * p, size_t n, size_t budget) {
    if (n > budget) { n = budget; }
#if defined(__aarch64__)
    for (size_t o = 0; o < n; o += 64) { __asm__ volatile("prfm pldl2keep, [%0]" : : "r"(p + o)); }
#else
    for (size_t o = 0; o < n; o += 64) { __builtin_prefetch(p + o, 0, 2); }
#endif
    return n;
}

static void k154_hook(const struct ggml_cgraph * g, int node_n, int ith, int nth, struct k154_state * st, int flags) {
    const struct ggml_tensor * node = g->nodes[node_n];
    if (k154_is_mm(node)) { return; }
    if (!(node_n < st->valid_until && (st->next_mm < 0 || node_n < st->next_mm))) {
        const int lim = MIN(g->n_nodes, node_n + 256);
        int m = -1;
        for (int j = node_n + 1; j < lim; j++) {
            const struct ggml_tensor * t = g->nodes[j];
            if (k154_is_mm(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE)) { m = j; break; }
        }
        st->next_mm = m; st->valid_until = m >= 0 ? m : lim;
    }
    const int m = st->next_mm;
    if (m < 0 || m == st->done_for) { return; }
    const struct ggml_tensor * mm = g->nodes[m];
    const struct ggml_tensor * s0 = mm->src[0], * s1 = mm->src[1];
    if (s0 == NULL || s1 == NULL || s0->data == NULL) { st->done_for = m; return; }
    const size_t budget0 = (size_t) 1 << 20;
    size_t done = 0;
    if (mm->op == GGML_OP_MUL_MAT) {
        if (s1->ne[1] > 8) { st->done_for = m; return; }   // decode only
        const int64_t nr0 = s0->ne[1];
        const int64_t C = s0->extra != NULL ? ggml_tail_mm_chunks() : 1;
        int64_t d = (nr0 + (int64_t) nth * C - 1) / ((int64_t) nth * C);
        d = (d + 7) / 8 * 8;
        const int64_t r0 = (int64_t) ith * d, r1 = MIN(nr0, r0 + d);
        if (r0 < r1) {
            for (int64_t i3 = 0; i3 < s0->ne[3]; i3++) {
                for (int64_t i2 = 0; i2 < s0->ne[2] && done < budget0; i2++) {
                    done += k154_prfm((const char *) s0->data + i3 * s0->nb[3] + i2 * s0->nb[2] + r0 * s0->nb[1],
                                      (size_t) (r1 - r0) * s0->nb[1], budget0 - done);
                }
            }
        }
        if (flags & 2) { atomic_fetch_add_explicit(&k154_n_mm, 1, memory_order_relaxed); }
    } else {
        if (s1->ne[2] > 8) { st->done_for = m; return; }   // decode only
        const struct ggml_tensor * ids = mm->src[2];
        const struct ggml_tensor * ib = k154_base(ids);
        for (int j = node_n; j < m; j++) {                  // routing not computed yet: try again at a later node
            const struct ggml_tensor * t = g->nodes[j];
            if (t == ids || k154_base(t) == ib) {
                if (flags & 2) { atomic_fetch_add_explicit(&k154_n_defer, 1, memory_order_relaxed); }
                return;
            }
        }
        const int64_t n_as = s0->ne[2];
        unsigned char seen[512];
        if (n_as > 512) { st->done_for = m; return; }
        memset(seen, 0, (size_t) n_as);
        for (int64_t t = 0; t < ids->ne[1]; t++) {
            for (int64_t u = 0; u < ids->ne[0]; u++) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + u * ids->nb[0]);
                if (e >= 0 && e < n_as) { seen[e] = 1; }
            }
        }
        int act[512]; int na = 0;
        for (int64_t e = 0; e < n_as; e++) { if (seen[e]) { act[na++] = (int) e; } }
        if (na > 0) {
            const int64_t per = MAX((int64_t) 1, ((int64_t) 4 * nth + na - 1) / na);
            const int64_t ne01 = s0->ne[1];
            int64_t We = (ne01 + per - 1) / per;
            We = (We + 7) / 8 * 8;
            const int64_t a = ith / per, j = ith % per;
            if (a < na && j * We < ne01) {
                const int64_t c1 = MIN(ne01, (j + 1) * We);
                done += k154_prfm((const char *) s0->data + act[a] * s0->nb[2] + j * We * s0->nb[1],
                                  (size_t) (c1 - j * We) * s0->nb[1], budget0);
            }
        }
        if (flags & 2) { atomic_fetch_add_explicit(&k154_n_mmid, 1, memory_order_relaxed); }
    }
    if (flags & 2) { atomic_fetch_add_explicit(&k154_bytes, (long long) done, memory_order_relaxed); }
#ifdef GGML_BANK154_FAULT
    {   // deliberately broken build: thread 0 adds 1.0 to the current node's first computed F32 input value
        const struct ggml_tensor * in = node->src[0];
        if (ith == 0 && in != NULL && k154_base(in)->op != GGML_OP_NONE && in->type == GGML_TYPE_F32 && in->data != NULL) {
            float * f = (float *) in->data; *f += 1.0f;
        }
    }
#endif
    st->done_for = m;
}
