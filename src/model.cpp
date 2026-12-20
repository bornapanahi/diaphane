// model.cpp: read and write model files.
//
// File layout (all numbers little-endian):
//   4 bytes   magic "DIAP"
//   int32     format version: 1 = float32, 2 = int8
//   int32 x7  dim, hidden_dim, n_layers, n_heads, n_kv_heads,
//             vocab_size, max_seq_len
//   float x2  rms_eps, rope_theta
//   int32     shared_head (1 = lm_head is the same as token_embedding)
//   then float32 arrays in this order:
//     token_embedding
//     for each layer: attn_norm, wq, wk, wv, wo, ffn_norm, w_gate, w_up, w_down
//     final_norm
//     lm_head (only if shared_head == 0)
//
// Version 2 has the same order, but every matrix (token_embedding, wq ...
// w_down, lm_head) is stored as int8: first its int8 numbers
// (rows * cols bytes), then its scales (rows * cols / 32 floats). The norms
// stay float32.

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

// Read an int8 matrix (version 2 files).
QMatrix read_qmatrix(std::ifstream& in, int rows, int cols) {
    QMatrix q;
    q.rows = rows;
    q.cols = cols;
    q.q.resize(static_cast<std::size_t>(rows) * cols);
    in.read(reinterpret_cast<char*>(q.q.data()),
            static_cast<std::streamsize>(q.q.size()));
    if (!in) throw std::runtime_error("model file ended too early");
    q.scale = read_floats(in, q.q.size() / kGroupSize);
    return q;
}

// Read one weight matrix, float32 (version 1) or int8 (version 2).
Linear read_linear(std::ifstream& in, int rows, int cols, int version) {
    if (version == 1) {
        return Linear(read_floats(in, static_cast<std::size_t>(rows) * cols),
                      rows, cols);
    }
    Linear L;
    L.rows = rows;
    L.cols = cols;
    L.q = read_qmatrix(in, rows, cols);
    return L;
}

template <typename T>
void write_value(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void write_floats(std::ofstream& out, const std::vector<float>& v) {
    out.write(reinterpret_cast<const char*>(v.data()),
              static_cast<std::streamsize>(v.size() * sizeof(float)));
}

void write_qmatrix(std::ofstream& out, const QMatrix& q) {
    out.write(reinterpret_cast<const char*>(q.q.data()),
              static_cast<std::streamsize>(q.q.size()));
    write_floats(out, q.scale);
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
    if (version != 1 && version != 2) {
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
    std::size_t vocab = c.vocab_size;

    QMatrix embedding_q;  // version 2 only
    if (version == 1) {
        m.token_embedding = read_floats(in, vocab * dim);
    } else {
        // Stored as int8 to keep the file small, but turned back into
        // floats here: a lookup table is cheap to keep as floats.
        embedding_q = read_qmatrix(in, c.vocab_size, c.dim);
        m.token_embedding = dequantize(embedding_q);
    }
    m.layers.resize(c.n_layers);
    int d = c.dim, h = c.hidden_dim, kv = c.kv_dim(), v = version;
    for (Layer& l : m.layers) {
        l.attn_norm = read_floats(in, dim);
        l.wq = read_linear(in, d, d, v);
        l.wk = read_linear(in, kv, d, v);
        l.wv = read_linear(in, kv, d, v);
        l.wo = read_linear(in, d, d, v);
        l.ffn_norm = read_floats(in, dim);
        l.w_gate = read_linear(in, h, d, v);
        l.w_up = read_linear(in, h, d, v);
        l.w_down = read_linear(in, d, h, v);
    }
    m.final_norm = read_floats(in, dim);
    m.shared_head = shared_head;
    if (!shared_head) {
        m.lm_head = read_linear(in, c.vocab_size, d, v);
    } else if (version == 1) {
        m.lm_head = Linear(m.token_embedding, c.vocab_size, d);
    } else {
        m.lm_head.rows = c.vocab_size;
        m.lm_head.cols = d;
        m.lm_head.q = std::move(embedding_q);
    }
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

void save_model_int8(const Model& model, const std::string& path) {
    const Config& c = model.config;
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write("DIAP", 4);
    write_value<std::int32_t>(out, 2);
    for (int v : {c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads,
                  c.vocab_size, c.max_seq_len}) {
        write_value<std::int32_t>(out, v);
    }
    write_value<float>(out, c.rms_eps);
    write_value<float>(out, c.rope_theta);
    write_value<std::int32_t>(out, model.shared_head ? 1 : 0);

    // With a shared head, the lm_head IS the quantized embedding table.
    write_qmatrix(out, model.shared_head
                           ? model.lm_head.q
                           : quantize_matrix(model.token_embedding,
                                             c.vocab_size, c.dim));
    for (const Layer& l : model.layers) {
        write_floats(out, l.attn_norm);
        for (const Linear* L : {&l.wq, &l.wk, &l.wv, &l.wo}) {
            if (!L->is_int8()) throw std::runtime_error("quantize the model first");
            write_qmatrix(out, L->q);
        }
        write_floats(out, l.ffn_norm);
        for (const Linear* L : {&l.w_gate, &l.w_up, &l.w_down}) {
            if (!L->is_int8()) throw std::runtime_error("quantize the model first");
            write_qmatrix(out, L->q);
        }
    }
    write_floats(out, model.final_norm);
    if (!model.shared_head) write_qmatrix(out, model.lm_head.q);
    if (!out) throw std::runtime_error("error while writing " + path);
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
