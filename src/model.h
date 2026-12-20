// model.h: what a model is made of, and how to load one from disk.

#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "quant.h"

namespace diaphane {

// The shape of the model. These numbers come from the model file header.
struct Config {
    int dim = 0;          // size of each token's vector ("hidden size")
    int hidden_dim = 0;   // size inside the feed-forward block
    int n_layers = 0;     // how many transformer layers are stacked
    int n_heads = 0;      // attention heads for queries
    int n_kv_heads = 0;   // attention heads for keys/values (can be fewer)
    int vocab_size = 0;   // how many different tokens exist
    int max_seq_len = 0;  // longest text the model was trained on
    float rms_eps = 1e-5f;      // tiny number used inside RMSNorm
    float rope_theta = 10000.f; // base speed of the RoPE rotations

    int head_dim() const { return dim / n_heads; }
    int kv_dim() const { return n_kv_heads * head_dim(); }
};

// One weight matrix ("linear layer"): rows x cols, stored row after row.
// It holds floats, or after quantize_model() int8 (see quant.h). Only one of
// the two is filled at a time.
struct Linear {
    int rows = 0;
    int cols = 0;
    std::vector<float> w;  // float version (empty when int8)
    QMatrix q;             // int8 version (empty when float)

    Linear() = default;
    Linear(std::vector<float> weights, int r, int c)
        : rows(r), cols(c), w(std::move(weights)) {}
    bool is_int8() const { return !q.q.empty(); }
};

// The learned numbers of one transformer layer.
struct Layer {
    std::vector<float> attn_norm;  // [dim]
    Linear wq;                     // [dim, dim]      makes queries
    Linear wk;                     // [kv_dim, dim]   makes keys
    Linear wv;                     // [kv_dim, dim]   makes values
    Linear wo;                     // [dim, dim]      mixes heads back together
    std::vector<float> ffn_norm;   // [dim]
    Linear w_gate;                 // [hidden_dim, dim]
    Linear w_up;                   // [hidden_dim, dim]
    Linear w_down;                 // [dim, hidden_dim]
};

struct Model {
    Config config;
    std::vector<float> token_embedding;  // [vocab_size, dim], always float
    std::vector<Layer> layers;
    std::vector<float> final_norm;       // [dim]
    Linear lm_head;                      // [vocab_size, dim]
    bool shared_head = false;  // lm_head started as a copy of the embedding
};

// Read a model file: version 1 (float32, written by tools/export_model.py)
// or version 2 (int8, written by save_model_int8).
// Throws std::runtime_error with a readable message if anything is wrong.
Model load_model(const std::string& path);

// Switch every weight matrix from float to int8 (4x less memory). The
// norms and the embedding table stay float: they are small, and the
// embedding is only looked up, never multiplied.
void quantize_model(Model& model);

// Write the model as a version 2 file: every matrix (and the embedding
// table) as int8. About 4x smaller, so the browser demo downloads faster.
// The model must already be quantized (quantize_model).
void save_model_int8(const Model& model, const std::string& path);

// How many bytes the weights take in memory right now.
std::size_t weight_bytes(const Model& model);

}  // namespace diaphane
