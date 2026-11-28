#pragma once

// FORK NOTE: in this fork every switch below is OFF when its variable is unset (stock's code path).
// Where a setting is marked "(default)" or "the default" below, read "the setting the measurements used";
// it must now be set explicitly. A "kill switch" value is the same as leaving the variable unset.

// Job 129 switches (the time outside the matrix kernels), the same lazy-cached-environment shape
// as bank-switches.h. Each is on by default only if the identity gate passed with it on.
//
//   GGML_CPU_MM_GROUP=on   (default) consecutive dense repacked MUL_MATs that read the same src1
//                          with the same activation quantiser (Q, K and V; gate and up) run as one
//                          scheduler slot: src1 quantised once, one barrier, one work-stealing loop
//                          over every member's chunks. The llama graph builder also places Q, K and
//                          V next to each other (it reads the same variable). Bit-identical: each
//                          output element is the member's own chunk kernel on the same bytes.
//   GGML_CPU_MM_GROUP=off  the kill switch: one node per slot and the original node order.
//
//   GGML_CPU_MM_GUIDED=on  (default) the repacked dense MUL_MAT (and the groups above) hand out
//                          shrinking chunks: each is the remaining columns over (DIV x threads),
//                          aligned, at least MIN columns (GGML_CPU_MM_GUIDED_DIV, default 2;
//                          GGML_CPU_MM_GUIDED_MIN, default 32), so the op's tail is short. Job 138e:
//                          GGML_CPU_MM_GUIDED_COLS=N (default 0, off) keeps the guided schedule only
//                          when the op has at least N columns per thread, and otherwise takes the
//                          equal-chunk path (at 48 threads on DSV4's dense Q8_0 the guided list costs
//                          1.6 percent at one user). Which chunk computes a column changes; the
//                          column does not: bit-identical either way. Which
//                          thread computes a column changes, the column does not.
//   GGML_CPU_MM_GUIDED=off the kill switch: GGML_CPU_MM_CHUNKS equal chunks per thread, as before.
//
//   GGML_CPU_GLU_QUANT=on  (default) SWIGLU followed by the dense repacked MUL_MAT that reads it (the
//                          FFN down projection) run as one slot: each thread computes the SWIGLU
//                          values of exactly the spans it then quantises, with the stock row
//                          function on block-aligned spans (so the same vector lanes), and writes
//                          them to the GLU's destination as before. Bit-identical.
//   GGML_CPU_GLU_QUANT=off the kill switch.
//
//   GGML_CPU_ADDNORM=on    (default) ADD followed by RMS_NORM of its result and MUL by a weight
//                          (the residual add and the next norm) run as one slot, row by row: each
//                          thread adds its rows and normalises the same rows. Bit-identical: the
//                          same per-row functions on the same values.
//   GGML_CPU_ADDNORM=off   the kill switch.
//
//   GGML_CPU_NORM_ILP=on   (default) RMS_NORM + MUL (and the fused ADD + RMS_NORM + MUL) takes each
//                          row's sum of squares with four rows' serial chains in flight at once.
//                          Every chain keeps its own order and operations, so every sum is the same.
//   GGML_CPU_NORM_ILP=off  the kill switch: the stock row loop (the fused ADD path keeps the ILP sums).
//
//   GGML_CPU_FA_TILE_GEMM=on  (default) the tiled (prefill) flash attention's f32 GEMMs use a 4 x 4
//                          register block; upstream's aarch64 test (__ARM_NEON__) is never true on
//                          GCC, so it ran the 2 x 2 fallback, latency-bound. Same FMA sequence per
//                          element: bit-identical.
//   GGML_CPU_FA_TILE_GEMM=off the kill switch.
//
//   GGML_CPU_FA_KVOUTER=on (default) the tiled (prefill) flash attention walks KV tiles outside and all
//                          the chunk's query tiles of one KV head inside, so each K and V tile is
//                          converted once instead of once per query tile and head. Every query row's
//                          state evolves in the stock order (see ops.cpp): bit-identical.
//   GGML_CPU_FA_KVOUTER=off the kill switch (the stock query-outer loop).
//
//   GGML_CPU_EW_COLSPLIT=on (DEFAULT OFF since job 131a: within run-to-run variation) binary elementwise ops (ADD, SUB, MUL, DIV on equal, contiguous
//                          shapes) and SWIGLU split by columns when there are fewer rows than threads,
//                          so decode at 1 to 4 users does not run them on one thread. Same op per
//                          element; SWIGLU ranges start on multiples of 16 so vector lanes and the
//                          scalar tail fall where they do in the whole-row call. Bit-identical.
//   GGML_CPU_EW_COLSPLIT=off the kill switch.
//
//   GGML_CPU_MMID_COLSTEAL=on (default) the repacked MUL_MAT_ID, when it has fewer work items than
//                          threads (decode at 1 to 4 users), deals (active expert, column chunk) pairs
//                          from its counter instead of a fixed column slice per thread. Each output
//                          column is the same kernel over the same inputs. Bit-identical.
//   GGML_CPU_MMID_COLSTEAL=off the kill switch.
//   GGML_CPU_MMID_COLSTEAL_ROWS=on (job 134, default OFF) with COLSTEAL on, the same (active expert,
//                          column chunk) deal also when the row split has items but fewer than 4 x nth
//                          (decode at about 4 users): a thread's tail is then about half an item
//                          instead of a whole full-width GEMV. Same kernels over the same inputs per
//                          output column. Bit-identical.
//   GGML_CPU_MM_TAIL1=off|on|nobar|gen|nobar,gen (job 139, default OFF) one-row matmul tails:
//     nobar: repack dense matmul at one row, one plane, no GLU, ne10 <= GGML_CPU_MM_TAIL1_KMAX
//            (default 8192): every thread quantises the row itself into a private buffer (same
//            quantiser, same floats, so the same bytes) and chunks come from this path's own
//            per-slot counter, so the in-op pool barrier goes. The last claimer resets the counter.
//     gen:   generic ggml_compute_forward_mul_mat with ne11 odd: about 4 x nth chunks from the
//            counter instead of one static chunk per thread. With ne11 odd the one-row vec_dot is
//            always used, so each output is the same dot product whatever the chunk bounds.
//
//   GGML_CPU_MM_GROUP_N1=on (DEFAULT OFF since job 131a: within run-to-run variation) the matmul groups and the SWIGLU-into-quantisation fusion above
//                          also apply at one row (single-user decode): the row is quantised once,
//                          block by block across threads as before, with SWIGLU computed on each
//                          thread's own blocks. Bit-identical by the same arguments.
//   GGML_CPU_MM_GROUP_N1=off the kill switch (groups and the fusion need two rows or more).
//
//   GGML_CPU_FA_ALLHEADS=on (default) one-sequence (split-KV) decode attention walks each thread's KV
//                          slice in 256-position superblocks, every head group inside, each group's
//                          running state (M, S, f16 accumulator) carried across superblocks: rows are
//                          streamed once instead of once per KV head. Positions still reach each head
//                          in order with the stock operations: bit-identical. (Ported from mac-kern.)
//   GGML_CPU_FA_ALLHEADS=off the kill switch.
//
//   GGML_CPU_MM_SPLIT1=off (default) | mxfp4 | q8_0 | all (job 144) at one row (decode), a static contiguous
//                          per-thread column split for the named weight types, whatever the working set, and
//                          at MUL_MAT_ID with fewer items than threads the static per-expert column slice in
//                          place of COLSTEAL's counter (ik_llama.cpp's decode split). Only which thread computes
//                          which output columns changes: bit-identical. GGML_CPU_MM_SPLIT1_STATS=1 counts calls.
//
//   GGML_CPU_FA_TILEALIGN=on (default; job 136) with the KV-outer kernel, the tiled (prefill) path's work
//                          chunks are runs of whole 64-row query tiles instead of stock's row slices, which
//                          cut tiles into partial ones (294 tiles for 256 at a 512-token ubatch on ten
//                          threads). A row's result does not depend on which rows share its tile: for
//                          finite K and V, bit-identical (the argument is in ops.cpp).
//   GGML_CPU_FA_TILEALIGN=off the kill switch (stock's chunks).
//
//   GGML_CPU_FA_TILEGUIDED=on (default; job 138) with TILEALIGN, the tiles are handed out in a guided
//                          schedule (chunk k = max(1, ceil(remaining / (2 nth))) tiles) instead of equal
//                          chunks, so the last chunks are single tiles. Tiles stay whole: bit-identical
//                          for finite K and V, as TILEALIGN.
//   GGML_CPU_FA_TILEGUIDED=off the kill switch (equal chunks).
//
//   GGML_CPU_FA_FUSEDROW=on (default; job 137) the KV-outer prefill kernel scales each score row, applies
//                          the partial tile's -inf fill, converts and adds the mask and takes the row
//                          maximum in one pass (stock: four passes and a float mask buffer). The same
//                          operations per element, each rounded on its own: bit-identical.
//   GGML_CPU_FA_FUSEDROW=off the kill switch.
//
//   GGML_CPU_FA_BF16=on    NOT BIT-IDENTICAL. DEFAULT OFF. Prefill (tiled) attention's Q.K^T and P.V in
//                          bf16 with BFMMLA, f32 accumulation, softmax and state (job 132 track). Its
//                          output differs from stock; it is used only as a labelled precision trade.
//
//   GGML_CPU_FA_GQA=on     (default) flash attention at decode processes the query heads that share
//                          one KV head together, each with exactly the stock per-head arithmetic in
//                          the stock order; K and V rows are loaded once for the group.
//   GGML_CPU_FA_GQA=off    the kill switch: the stock one-head kernel.

#include <stdbool.h>
#include "ggml.h"   // job 144: enum ggml_type

#ifdef __cplusplus
extern "C" {
#endif

void ggml_cpu_outside_switches_init(void);
bool ggml_cpu_mm_group(void);
bool ggml_cpu_addnorm(void);
bool ggml_cpu_fa_gqa(void);
bool ggml_cpu_norm_ilp(void);
bool ggml_cpu_fa_tile_gemm(void);
bool ggml_cpu_fa_kvouter(void);
bool ggml_cpu_ew_colsplit(void);
bool ggml_cpu_mmid_colsteal(void);
bool ggml_cpu_mmid_colsteal_rows(void);
bool ggml_cpu_mm_tail1_nobar(void);   // job 139, default off
bool ggml_cpu_mm_tail1_gen(void);     // job 139, default off
int  ggml_cpu_mm_tail1_kmax(void);    // job 139, default 8192
bool ggml_cpu_mm_group_n1(void);
bool ggml_cpu_fa_allheads(void);
bool ggml_cpu_fa_bf16(void);   // NOT BIT-IDENTICAL, default off
bool ggml_cpu_fa_tilealign(void);
bool ggml_cpu_mm_split1(enum ggml_type t);   // job 144
void ggml_cpu_mm_split1_count(int mmid);
bool ggml_cpu_f16cvt_neon(void);   // job 145 (A), default off
bool ggml_cpu_bf16_nc(void);       // job 145 (B), default off
bool ggml_cpu_j145_stats(void);
void ggml_cpu_j145_count_bf16(long rows);
bool ggml_cpu_fa_fusedrow(void);
bool ggml_cpu_fa_tileguided(void);
bool ggml_cpu_mm_guided(void);
bool ggml_cpu_glu_quant(void);
int  ggml_cpu_mm_guided_min(void);
int  ggml_cpu_mm_guided_div(void);
bool ggml_cpu_mm_guided_for(long long ncols, int nth);   // job 138e: guided AND at least GGML_CPU_MM_GUIDED_COLS columns per thread

#ifdef __cplusplus
}
#endif
