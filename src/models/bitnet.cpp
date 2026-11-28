#include "models.h"

#include "ggml-cpu.h"

#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>

// LLAMA_BITNET_SPARSE=1 (implies relu2): at one token, skip ffn_up rows whose relu2(gate) is 0 and
// ffn_down columns whose Q8_K input code is 0. Bit-identical to the dense relu2 graph. The loader
// keeps ffn_up and ffn_down out of the repack buffer when this is set (llama-model-loader.cpp).
// Ablations: LLAMA_BITNET_SPARSE=2 skips in ffn_up only, =3 in ffn_down only, =4 skips nothing
// (dense relu2 graph with ffn_up/ffn_down in the plain, unrepacked layout).
static int bitnet_sparse_mode() {
    static const int m = [] { const char * e = getenv("LLAMA_BITNET_SPARSE"); return e ? atoi(e) : 0; }();
    return m;
}
static bool bitnet_sparse_on()      { return bitnet_sparse_mode() != 0; }
static bool bitnet_sparse_up_on()   { return bitnet_sparse_mode() == 1 || bitnet_sparse_mode() == 2 || bitnet_sparse_mode() == 5; }
static bool bitnet_sparse_down_on() { return bitnet_sparse_mode() == 1 || bitnet_sparse_mode() == 3 || bitnet_sparse_mode() == 5; }
// LLAMA_BITNET_SPARSE=5: as 1, but each unit's up row and down column are stored as one contiguous
// bundle (row-column bundling, "LLM in a flash"); the up op pulls whole live bundles into L2 and the
// down op then reads their columns from there.
static bool bitnet_sparse_bundle_on() { return bitnet_sparse_mode() == 5; }

// LLAMA_BITNET_RELU2=1: use the FFN activation BitNet b1.58 2B4T was trained with (config.json
// hidden_act = relu2). The default stays SiLU so the stock graph is unchanged.
static bool bitnet_relu2_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_BITNET_RELU2"); return e && atoi(e) != 0; }();
    return on || bitnet_sparse_on();
}

static void * bitnet_sparse_down_prep(const ggml_tensor * w) {
    static std::mutex mtx;
    static std::map<const ggml_tensor *, void *> prep;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = prep.find(w);
    if (it != prep.end()) {
        return it->second;
    }
    if (w->type != GGML_TYPE_TQ2_0 || w->extra != nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
        throw std::runtime_error("LLAMA_BITNET_SPARSE needs TQ2_0 ffn_up/ffn_down in a plain host CPU buffer");
    }
    void * p = ggml_bitnet_sparse_prepare_down(w);
    prep[w] = p;
    return p;
}

static void * bitnet_sparse_bundle_prep(const ggml_tensor * up, const ggml_tensor * down) {
    static std::mutex mtx;
    static std::map<const ggml_tensor *, void *> prep;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = prep.find(down);
    if (it != prep.end()) {
        return it->second;
    }
    for (const ggml_tensor * w : { up, down }) {
        if (w->type != GGML_TYPE_TQ2_0 || w->extra != nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
            throw std::runtime_error("LLAMA_BITNET_SPARSE=5 needs TQ2_0 ffn_up/ffn_down in a plain host CPU buffer");
        }
    }
    void * p = ggml_bitnet_sparse_prepare_bundle(up, down);
    prep[down] = p;
    return p;
}

void llama_model_bitnet::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 26: type = LLM_TYPE_3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_bitnet::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sub_norm = create_tensor(tn(LLM_TENSOR_ATTN_SUB_NORM, "weight", i), {n_embd}, 0);

        layer.wq       = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd}, 0);
        layer.wq_s     = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "scale",  i), {1}, TENSOR_NOT_REQUIRED);
        layer.wk       = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_embd_gqa}, 0);
        layer.wk_s     = create_tensor(tn(LLM_TENSOR_ATTN_K,   "scale",  i), {1}, TENSOR_NOT_REQUIRED);
        layer.wv       = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_embd_gqa}, 0);
        layer.wv_s     = create_tensor(tn(LLM_TENSOR_ATTN_V,   "scale",  i), {1}, TENSOR_NOT_REQUIRED);
        layer.wo       = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        layer.wo_s     = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale",  i), {1}, TENSOR_NOT_REQUIRED);

        layer.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        layer.ffn_sub_norm = create_tensor(tn(LLM_TENSOR_FFN_SUB_NORM, "weight", i), {n_ff}, 0);

        layer.ffn_gate       = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_gate_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "scale",  i), {1}, TENSOR_NOT_REQUIRED);
        layer.ffn_down       = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_down_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale",  i), {1}, TENSOR_NOT_REQUIRED);
        layer.ffn_up         = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up_s   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "scale",  i), {1}, TENSOR_NOT_REQUIRED);
    }
}

std::unique_ptr<llm_graph_context> llama_model_bitnet::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_bitnet::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    NULL, NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);

            cur = build_norm(cur,
                    model.layers[il].attn_sub_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(cur, "attn_sub_norm", il);

            cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
            if (model.layers[il].wo_b) {
                cur = ggml_add(ctx0, cur, model.layers[il].wo_b);
            }
            cb(cur, "attn_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward forward
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // one decode token on the relu2 graph: exact sparse up and down (see bitnet_sparse_on)
        // a model loaded without weight data (the memory-fit dry run of common_fit_params) builds the
        // dense relu2 graph instead: the sparse kernels' preparation reads the weights
        const bool sparse      = bitnet_sparse_on() && n_tokens == 1 &&
                                 model.layers[il].ffn_up->data != nullptr && model.layers[il].ffn_down->data != nullptr;
        const bool sparse_up   = sparse && bitnet_sparse_up_on();
        const bool sparse_down = sparse && bitnet_sparse_down_on();

        if (!sparse_up) {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
                    model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                    NULL,                      NULL, NULL,
                    NULL,
                    bitnet_relu2_on() ? LLM_FFN_RELU_SQR : LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            // same elementwise ops as build_ffn (RELU_SQR, PAR); gate first so up can see which rows are live
            if (model.layers[il].ffn_up->type != GGML_TYPE_TQ2_0 || model.layers[il].ffn_up->extra != nullptr) {
                throw std::runtime_error("LLAMA_BITNET_SPARSE needs TQ2_0 ffn_up in a plain CPU buffer");
            }
            ggml_tensor * x = cur;
            ggml_tensor * g = build_lora_mm(model.layers[il].ffn_gate, x);
            cb(g, "ffn_gate", il);
            if (model.layers[il].ffn_gate_s) {
                g = ggml_mul(ctx0, g, model.layers[il].ffn_gate_s);
            }
            g = ggml_relu(ctx0, g);
            cb(g, "ffn_relu", il);
            g = ggml_sqr(ctx0, g);
            cb(g, "ffn_sqr(relu)", il);

            ggml_tensor * args_up[2] = { x, g };
            ggml_tensor * u = bitnet_sparse_bundle_on()
                ? ggml_custom_4d(ctx0, GGML_TYPE_F32, model.layers[il].ffn_up->ne[1], 1, 1, 1,
                        args_up, 2, ggml_bitnet_bundle_up_op, GGML_N_TASKS_MAX,
                        bitnet_sparse_bundle_prep(model.layers[il].ffn_up, model.layers[il].ffn_down))
                : ggml_custom_4d(ctx0, GGML_TYPE_F32, model.layers[il].ffn_up->ne[1], 1, 1, 1,
                        args_up, 2, ggml_bitnet_sparse_up_op, GGML_N_TASKS_MAX, (void *) model.layers[il].ffn_up);
            cb(u, "ffn_up", il);
            if (model.layers[il].ffn_up_s) {
                u = ggml_mul(ctx0, u, model.layers[il].ffn_up_s);
            }
            cur = ggml_mul(ctx0, g, u);
        }
        cb(cur, "ffn_sub_out", il);

        cur = build_norm(cur,
                model.layers[il].ffn_sub_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_sub_norm", il);

        if (!sparse_down) {
            cur = build_lora_mm(model.layers[il].ffn_down, cur, model.layers[il].ffn_down_s);
        } else {
            void * prep = bitnet_sparse_bundle_on()
                ? bitnet_sparse_bundle_prep(model.layers[il].ffn_up, model.layers[il].ffn_down)
                : bitnet_sparse_down_prep(model.layers[il].ffn_down);
            ggml_tensor * args_d[1] = { cur };
            ggml_tensor * part = ggml_custom_4d(ctx0, GGML_TYPE_F32, ggml_bitnet_sparse_down_partial_ne0(prep), 1, 1, 1,
                    args_d, 1, ggml_bitnet_sparse_down_partial_op, GGML_N_TASKS_MAX, prep);
            cb(part, "ffn_down_part", il);
            ggml_tensor * args_f[1] = { part };
            cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, model.layers[il].ffn_down->ne[1], 1, 1, 1,
                    args_f, 1, ggml_bitnet_sparse_down_fold_op, GGML_N_TASKS_MAX, prep);
            if (model.layers[il].ffn_down_s) {
                cur = ggml_mul(ctx0, cur, model.layers[il].ffn_down_s);
            }
        }
        cb(cur, "ffn_down", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "l_out", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    // FIXME: do not use model.tok_embd directly, duplicate as model.output
    cur = build_lora_mm(model.tok_embd, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
