// model.cpp: read the model file written by tools/export_model.py.
//
// File layout (all numbers little-endian):
//   4 bytes   magic "DIAP"
//   int32     format version (1)
//   int32 x7  dim, hidden_dim, n_layers, n_heads, n_kv_heads,
//             vocab_size, max_seq_len
//   float x2  rms_eps, rope_theta
//   int32     shared_head (1 = lm_head is the same as token_embedding)
//   then float32 arrays in this order:
//     token_embedding
//     for each layer: attn_norm, wq, wk, wv, wo, ffn_norm, w_gate, w_up, w_down
//     final_norm
//     lm_head (only if shared_head == 0)

#include "model.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace diaphane {

namespace {  // helpers only this file can see

// Read one plain value (an int or a float) straight from the file.
template <typename T>
T read_value(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("model file ended too early");
    return value;
}

// Read `count` floats into a new vector.
std::vector<float> read_floats(std::ifstream& in, std::size_t count) {
    std::vector<float> data(count);
    in.read(reinterpret_cast<char*>(data.data()),
            static_cast<std::streamsize>(count * sizeof(float)));
    if (!in) throw std::runtime_error("model file ended too early");
    return data;
}

}  // namespace

Model load_model(const std::string& path) {
    // std::ios::binary: read raw bytes, don't touch line endings (Windows!).
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open model file: " + path);

    char magic[4];
    in.read(magic, 4);
    if (!in || std::memcmp(magic, "DIAP", 4) != 0) {
        throw std::runtime_error("not a Diaphane model file: " + path);
    }
    int version = read_value<std::int32_t>(in);
    if (version != 1) {
        throw std::runtime_error("unsupported model file version");
    }

    Model m;
    Config& c = m.config;
    c.dim = read_value<std::int32_t>(in);
    c.hidden_dim = read_value<std::int32_t>(in);
    c.n_layers = read_value<std::int32_t>(in);
    c.n_heads = read_value<std::int32_t>(in);
    c.n_kv_heads = read_value<std::int32_t>(in);
    c.vocab_size = read_value<std::int32_t>(in);
    c.max_seq_len = read_value<std::int32_t>(in);
    c.rms_eps = read_value<float>(in);
    c.rope_theta = read_value<float>(in);
    bool shared_head = read_value<std::int32_t>(in) != 0;

    // std::size_t is a big unsigned integer, so these sizes can't overflow.
    std::size_t dim = c.dim;
    std::size_t hidden = c.hidden_dim;
    std::size_t kv_dim = c.kv_dim();
    std::size_t vocab = c.vocab_size;

    m.token_embedding = read_floats(in, vocab * dim);
    m.layers.resize(c.n_layers);
    int d = c.dim, h = c.hidden_dim, kv = c.kv_dim();
    for (Layer& l : m.layers) {
        l.attn_norm = read_floats(in, dim);
        l.wq = Linear(read_floats(in, dim * dim), d, d);
        l.wk = Linear(read_floats(in, kv_dim * dim), kv, d);
        l.wv = Linear(read_floats(in, kv_dim * dim), kv, d);
        l.wo = Linear(read_floats(in, dim * dim), d, d);
        l.ffn_norm = read_floats(in, dim);
        l.w_gate = Linear(read_floats(in, hidden * dim), h, d);
        l.w_up = Linear(read_floats(in, hidden * dim), h, d);
        l.w_down = Linear(read_floats(in, dim * hidden), d, h);
    }
    m.final_norm = read_floats(in, dim);
    m.lm_head = Linear(shared_head ? m.token_embedding
                                   : read_floats(in, vocab * dim),
                       c.vocab_size, d);
    return m;
}

}  // namespace diaphane

namespace diaphane {

namespace {

void quantize_linear(Linear& L) {
    if (L.is_int8()) return;
    L.q = quantize_matrix(L.w, L.rows, L.cols);
    // Give the float memory back: assigning an empty vector frees it.
    L.w = std::vector<float>();
}

std::size_t linear_bytes(const Linear& L) {
    return L.w.size() * sizeof(float) + L.q.q.size() +
           L.q.scale.size() * sizeof(float);
}

}  // namespace

void quantize_model(Model& model) {
    for (Layer& l : model.layers) {
        for (Linear* L : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up,
                          &l.w_down}) {
            quantize_linear(*L);
        }
    }
    quantize_linear(model.lm_head);
}

std::size_t weight_bytes(const Model& model) {
    std::size_t floats = model.token_embedding.size() + model.final_norm.size();
    std::size_t bytes = linear_bytes(model.lm_head);
    for (const Layer& l : model.layers) {
        floats += l.attn_norm.size() + l.ffn_norm.size();
        for (const Linear* L : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up,
                                &l.w_down}) {
            bytes += linear_bytes(*L);
        }
    }
    return bytes + floats * sizeof(float);
}

}  // namespace diaphane
