// transformer.cpp: the forward pass of a Llama-style transformer.
//
// For each token we keep a vector x of `dim` numbers (the "residual stream").
// Every layer reads x, computes a change, and adds it back:
//     x = x + Attention(RMSNorm(x))      tokens look at earlier tokens
//     x = x + FeedForward(RMSNorm(x))    each token "thinks" on its own
// At the end, one more RMSNorm and a big matmul turn x into logits.

#include "transformer.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "ops.h"

namespace diaphane {

namespace {

using Matrix = std::vector<std::vector<float>>;  // a list of vectors

// Attention for one layer, for all positions at once.
// q:    [T][dim]     queries (already rotated by RoPE)
// k, v: [T][kv_dim]  keys (rotated) and values
// out:  [T][dim]     result, before the output matrix wo
void attention(Matrix& out, const Matrix& q, const Matrix& k, const Matrix& v,
               const Config& c) {
    int T = static_cast<int>(q.size());
    int hd = c.head_dim();
    // With grouped-query attention, several query heads share one kv head.
    int group = c.n_heads / c.n_kv_heads;
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> scores(T);

    for (int t = 0; t < T; t++) {              // each token...
        for (int h = 0; h < c.n_heads; h++) {  // ...in each head
            const float* qh = q[t].data() + h * hd;
            int kv_h = h / group;

            // 1. Score: how well does this query match each earlier key?
            //    Only positions 0..t: a token may not look at the future.
            for (int s = 0; s <= t; s++) {
                const float* kh = k[s].data() + kv_h * hd;
                float dot = 0.0f;
                for (int i = 0; i < hd; i++) dot += qh[i] * kh[i];
                scores[s] = dot * scale;
            }
            // 2. Turn scores into weights that add up to 1.
            softmax(scores.data(), t + 1);

            // 3. Output = weighted average of the earlier values.
            float* oh = out[t].data() + h * hd;
            for (int i = 0; i < hd; i++) oh[i] = 0.0f;
            for (int s = 0; s <= t; s++) {
                const float* vh = v[s].data() + kv_h * hd;
                for (int i = 0; i < hd; i++) oh[i] += scores[s] * vh[i];
            }
        }
    }
}

}  // namespace

Matrix forward(const Model& model, const std::vector<int>& tokens) {
    const Config& c = model.config;
    int T = static_cast<int>(tokens.size());
    if (T == 0) throw std::runtime_error("forward() needs at least one token");
    if (T > c.max_seq_len) throw std::runtime_error("text is too long");

    // Make a T x n matrix filled with zeros.
    auto make = [T](int n) { return Matrix(T, std::vector<float>(n, 0.0f)); };

    // Start: each token's vector is its row of the embedding table.
    Matrix x = make(c.dim);
    for (int t = 0; t < T; t++) {
        int id = tokens[t];
        if (id < 0 || id >= c.vocab_size) {
            throw std::runtime_error("token id out of range");
        }
        const float* row = model.token_embedding.data() +
                           static_cast<std::size_t>(id) * c.dim;
        for (int i = 0; i < c.dim; i++) x[t][i] = row[i];
    }

    // Scratch space, reused by every layer.
    Matrix xb = make(c.dim);       // normalized x
    Matrix q = make(c.dim);
    Matrix k = make(c.kv_dim());
    Matrix v = make(c.kv_dim());
    Matrix att = make(c.dim);      // attention output
    std::vector<float> tmp(c.dim);
    std::vector<float> gate(c.hidden_dim), up(c.hidden_dim);

    for (const Layer& L : model.layers) {
        // ---- Attention block ----
        for (int t = 0; t < T; t++) {
            rmsnorm(xb[t].data(), x[t].data(), L.attn_norm.data(), c.dim,
                    c.rms_eps);
            matmul(q[t].data(), xb[t].data(), L.wq.data(), c.dim, c.dim);
            matmul(k[t].data(), xb[t].data(), L.wk.data(), c.kv_dim(), c.dim);
            matmul(v[t].data(), xb[t].data(), L.wv.data(), c.kv_dim(), c.dim);
            rope(q[t].data(), c.n_heads, c.head_dim(), t, c.rope_theta);
            rope(k[t].data(), c.n_kv_heads, c.head_dim(), t, c.rope_theta);
        }
        attention(att, q, k, v, c);
        for (int t = 0; t < T; t++) {
            matmul(tmp.data(), att[t].data(), L.wo.data(), c.dim, c.dim);
            for (int i = 0; i < c.dim; i++) x[t][i] += tmp[i];  // residual
        }

        // ---- Feed-forward block (SwiGLU) ----
        for (int t = 0; t < T; t++) {
            rmsnorm(xb[t].data(), x[t].data(), L.ffn_norm.data(), c.dim,
                    c.rms_eps);
            matmul(gate.data(), xb[t].data(), L.w_gate.data(), c.hidden_dim,
                   c.dim);
            matmul(up.data(), xb[t].data(), L.w_up.data(), c.hidden_dim,
                   c.dim);
            // The gate decides how much of each "up" number gets through.
            for (int i = 0; i < c.hidden_dim; i++) gate[i] = silu(gate[i]) * up[i];
            matmul(tmp.data(), gate.data(), L.w_down.data(), c.dim,
                   c.hidden_dim);
            for (int i = 0; i < c.dim; i++) x[t][i] += tmp[i];  // residual
        }
    }

    // Final norm, then score every word in the vocabulary.
    Matrix logits = make(c.vocab_size);
    for (int t = 0; t < T; t++) {
        rmsnorm(xb[t].data(), x[t].data(), model.final_norm.data(), c.dim,
                c.rms_eps);
        matmul(logits[t].data(), xb[t].data(), model.lm_head.data(),
               c.vocab_size, c.dim);
    }
    return logits;
}

std::vector<float> forward_step(const Model& model, KVCache& cache, int token,
                                StepTrace* trace) {
    const Config& c = model.config;
    const int pos = cache.pos;  // where this token goes
    const int hd = c.head_dim();
    const int group = c.n_heads / c.n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    if (cache.full()) throw std::runtime_error("text is too long");
    if (token < 0 || token >= c.vocab_size) {
        throw std::runtime_error("token id out of range");
    }

    // The same steps as forward(), but for one vector instead of T of them.
    std::vector<float> x(model.token_embedding.begin() +
                             static_cast<std::ptrdiff_t>(token) * c.dim,
                         model.token_embedding.begin() +
                             static_cast<std::ptrdiff_t>(token + 1) * c.dim);
    std::vector<float> xb(c.dim), q(c.dim), att(c.dim), tmp(c.dim);
    std::vector<float> gate(c.hidden_dim), up(c.hidden_dim);
    std::vector<float> scores(pos + 1);

    // Glass box: get the trace ready. Skipped entirely when trace is null.
    Stopwatch total, part;
    if (trace) {
        total.start();
        trace->pos = pos;
        trace->token = token;
        trace->attention.assign(c.n_layers,
                                std::vector<std::vector<float>>(c.n_heads));
        trace->attention_ms.assign(c.n_layers, 0.0);
        trace->ffn_ms.assign(c.n_layers, 0.0);
        part.start();  // setting up the trace is not model time
    }

    for (int l = 0; l < c.n_layers; l++) {
        const Layer& L = model.layers[l];
        // This token's key and value are written straight into the cache.
        float* k = cache.key(l, pos);
        float* v = cache.value(l, pos);

        // ---- Attention block ----
        rmsnorm(xb.data(), x.data(), L.attn_norm.data(), c.dim, c.rms_eps);
        matmul(q.data(), xb.data(), L.wq.data(), c.dim, c.dim);
        matmul(k, xb.data(), L.wk.data(), c.kv_dim(), c.dim);
        matmul(v, xb.data(), L.wv.data(), c.kv_dim(), c.dim);
        rope(q.data(), c.n_heads, hd, pos, c.rope_theta);
        rope(k, c.n_kv_heads, hd, pos, c.rope_theta);

        for (int h = 0; h < c.n_heads; h++) {
            const float* qh = q.data() + h * hd;
            int kv_h = h / group;
            // Score against every key so far: positions 0..pos, all from
            // the cache (the newest one was just written above).
            for (int s = 0; s <= pos; s++) {
                const float* kh = cache.key(l, s) + kv_h * hd;
                float dot = 0.0f;
                for (int i = 0; i < hd; i++) dot += qh[i] * kh[i];
                scores[s] = dot * scale;
            }
            softmax(scores.data(), pos + 1);
            // Glass box: save where this head looked.
            if (trace) {
                trace->attention[l][h].assign(scores.begin(),
                                              scores.begin() + pos + 1);
            }
            float* oh = att.data() + h * hd;
            for (int i = 0; i < hd; i++) oh[i] = 0.0f;
            for (int s = 0; s <= pos; s++) {
                const float* vh = cache.value(l, s) + kv_h * hd;
                for (int i = 0; i < hd; i++) oh[i] += scores[s] * vh[i];
            }
        }
        matmul(tmp.data(), att.data(), L.wo.data(), c.dim, c.dim);
        for (int i = 0; i < c.dim; i++) x[i] += tmp[i];  // residual
        if (trace) trace->attention_ms[l] = part.ms();

        // ---- Feed-forward block (SwiGLU) ----
        rmsnorm(xb.data(), x.data(), L.ffn_norm.data(), c.dim, c.rms_eps);
        matmul(gate.data(), xb.data(), L.w_gate.data(), c.hidden_dim, c.dim);
        matmul(up.data(), xb.data(), L.w_up.data(), c.hidden_dim, c.dim);
        for (int i = 0; i < c.hidden_dim; i++) gate[i] = silu(gate[i]) * up[i];
        matmul(tmp.data(), gate.data(), L.w_down.data(), c.dim, c.hidden_dim);
        for (int i = 0; i < c.dim; i++) x[i] += tmp[i];  // residual
        if (trace) trace->ffn_ms[l] = part.ms();
    }

    rmsnorm(xb.data(), x.data(), model.final_norm.data(), c.dim, c.rms_eps);
    std::vector<float> logits(c.vocab_size);
    matmul(logits.data(), xb.data(), model.lm_head.data(), c.vocab_size, c.dim);
    if (trace) {
        trace->output_ms = part.ms();
        trace->total_ms = total.ms();
    }

    cache.pos++;  // this token is now stored
    return logits;
}

}  // namespace diaphane
