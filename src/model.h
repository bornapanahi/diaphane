// model.h: what a model is made of, and how to load one from disk.

#pragma once

#include <string>
#include <vector>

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

// The learned numbers of one transformer layer.
// Matrices are stored row after row (see matmul in ops.h).
struct Layer {
    std::vector<float> attn_norm;  // [dim]
    std::vector<float> wq;         // [dim, dim]      makes queries
    std::vector<float> wk;         // [kv_dim, dim]   makes keys
    std::vector<float> wv;         // [kv_dim, dim]   makes values
    std::vector<float> wo;         // [dim, dim]      mixes heads back together
    std::vector<float> ffn_norm;   // [dim]
    std::vector<float> w_gate;     // [hidden_dim, dim]
    std::vector<float> w_up;       // [hidden_dim, dim]
    std::vector<float> w_down;     // [dim, hidden_dim]
};

struct Model {
    Config config;
    std::vector<float> token_embedding;  // [vocab_size, dim]
    std::vector<Layer> layers;
    std::vector<float> final_norm;       // [dim]
    std::vector<float> lm_head;          // [vocab_size, dim]
};

// Read a .bin file written by tools/export_model.py.
// Throws std::runtime_error with a readable message if anything is wrong.
Model load_model(const std::string& path);

}  // namespace diaphane
