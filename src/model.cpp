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
    for (Layer& l : m.layers) {
        l.attn_norm = read_floats(in, dim);
        l.wq = read_floats(in, dim * dim);
        l.wk = read_floats(in, kv_dim * dim);
        l.wv = read_floats(in, kv_dim * dim);
        l.wo = read_floats(in, dim * dim);
        l.ffn_norm = read_floats(in, dim);
        l.w_gate = read_floats(in, hidden * dim);
        l.w_up = read_floats(in, hidden * dim);
        l.w_down = read_floats(in, dim * hidden);
    }
    m.final_norm = read_floats(in, dim);
    m.lm_head = shared_head ? m.token_embedding : read_floats(in, vocab * dim);
    return m;
}

}  // namespace diaphane
