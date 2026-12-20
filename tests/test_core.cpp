// test_core.cpp: small checks of the math and the tokenizer, with numbers
// worked out by hand. No model file needed. Run with `ctest`.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "glassbox.h"
#include "kv_cache.h"
#include "model.h"
#include "ops.h"
#include "sampler.h"
#include "threads.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

int failures = 0;

// Report a failed check but keep going, so we see every problem at once.
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << "\n";
        failures++;
    }
}

bool close(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

void test_matmul() {
    // [1 2 3]   [1]   [ 1*1 + 2*0 + 3*-1]   [-2]
    // [4 5 6] * [0] = [ 4*1 + 5*0 + 6*-1] = [-2]
    //           [-1]
    float W[] = {1, 2, 3, 4, 5, 6};
    float x[] = {1, 0, -1};
    float out[2];
    diaphane::matmul(out, x, W, 2, 3);
    check(close(out[0], -2) && close(out[1], -2), "matmul");
}

void test_rmsnorm() {
    // x = [3, 4]: mean of squares = (9 + 16) / 2 = 12.5
    float x[] = {3, 4};
    float w[] = {1, 2};
    float out[2];
    diaphane::rmsnorm(out, x, w, 2, 0.0f);
    float s = 1.0f / std::sqrt(12.5f);
    check(close(out[0], 3 * s) && close(out[1], 2 * 4 * s), "rmsnorm");
}

void test_softmax() {
    float x[] = {1, 2, 3};
    diaphane::softmax(x, 3);
    check(close(x[0] + x[1] + x[2], 1.0f), "softmax sums to 1");
    check(x[0] < x[1] && x[1] < x[2], "softmax keeps order");
    // Huge inputs must not overflow.
    float big[] = {1000, 1000};
    diaphane::softmax(big, 2);
    check(close(big[0], 0.5f) && close(big[1], 0.5f), "softmax big numbers");
}

void test_silu() {
    check(close(diaphane::silu(0.0f), 0.0f), "silu(0) = 0");
    check(close(diaphane::silu(10.0f), 10.0f, 1e-3f), "silu(big) ~ x");
}

void test_rope() {
    // Position 0 means angle 0: nothing changes.
    float v[] = {1, 2, 3, 4};
    diaphane::rope(v, 1, 4, 0, 10000.0f);
    check(close(v[0], 1) && close(v[1], 2) && close(v[2], 3) && close(v[3], 4),
          "rope at position 0");
    // Head size 2, position 1: pair (1, 0) turns by exactly 1 radian.
    float w[] = {1, 0};
    diaphane::rope(w, 1, 2, 1, 10000.0f);
    check(close(w[0], std::cos(1.0f)) && close(w[1], std::sin(1.0f)),
          "rope turns by the right angle");
}

void test_tokenizer() {
    // Write a tiny made-up vocabulary to a file, then load it.
    struct Entry { std::string text; float score; };
    std::vector<Entry> vocab = {{"<unk>", 0}, {"<s>", 0}, {"</s>", 0}};
    for (int b = 0; b < 256; b++) {
        const char* hex = "0123456789ABCDEF";
        vocab.push_back({std::string("<0x") + hex[b / 16] + hex[b % 16] + ">", 0});
    }
    int base = static_cast<int>(vocab.size());
    vocab.push_back({" ", -5});    // base + 0
    vocab.push_back({"h", -5});    // base + 1
    vocab.push_back({"i", -5});    // base + 2
    vocab.push_back({"hi", -1});   // base + 3
    vocab.push_back({" hi", -2});  // base + 4

    const std::string path = "test_tokenizer.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out.write("DTOK", 4);
        std::int32_t n = static_cast<std::int32_t>(vocab.size());
        out.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (const Entry& e : vocab) {
            std::int32_t len = static_cast<std::int32_t>(e.text.size());
            out.write(reinterpret_cast<const char*>(&e.score), sizeof(float));
            out.write(reinterpret_cast<const char*>(&len), sizeof(len));
            out.write(e.text.data(), len);
        }
    }
    diaphane::Tokenizer tok(path);

    // " hi": first "h"+"i" -> "hi" (score -1), then " "+"hi" -> " hi".
    std::vector<int> ids = tok.encode("hi", true);
    check(ids.size() == 2 && ids[0] == 1 && ids[1] == base + 4,
          "tokenizer merges by score");
    check(tok.decode(1, base + 4) == "hi", "decode drops space after <s>");

    // "!" is not in the vocabulary, so it falls back to its byte (0x21).
    ids = tok.encode("!", false);
    check(ids.size() == 2 && ids[0] == base && ids[1] == 3 + 0x21,
          "tokenizer byte fallback");
    check(tok.decode(base, 3 + 0x21) == "!", "decode byte token");
}

// A tiny model with made-up random weights. It talks nonsense, but the math
// is the same as a real model, so it is perfect for comparing two code paths.
diaphane::Model tiny_model(int dim = 8, int hidden_dim = 16) {
    diaphane::Model m;
    diaphane::Config& c = m.config;
    c.dim = dim;
    c.hidden_dim = hidden_dim;
    c.n_layers = 2;
    c.n_heads = 2;
    c.n_kv_heads = 1;  // grouped-query attention: 2 query heads share 1 kv head
    c.vocab_size = 10;
    c.max_seq_len = 12;

    std::mt19937 rng(42);
    auto fill = [&rng](std::size_t n) {
        std::vector<float> w(n);
        for (float& x : w) x = static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
        return w;
    };
    std::size_t d = c.dim, h = c.hidden_dim, kv = c.kv_dim();
    int di = c.dim, hi = c.hidden_dim, kvi = c.kv_dim();
    using diaphane::Linear;
    m.token_embedding = fill(c.vocab_size * d);
    for (int l = 0; l < c.n_layers; l++) {
        diaphane::Layer L;
        L.attn_norm = fill(d);
        L.wq = Linear(fill(d * d), di, di);
        L.wk = Linear(fill(kv * d), kvi, di);
        L.wv = Linear(fill(kv * d), kvi, di);
        L.wo = Linear(fill(d * d), di, di);
        L.ffn_norm = fill(d);
        L.w_gate = Linear(fill(h * d), hi, di);
        L.w_up = Linear(fill(h * d), hi, di);
        L.w_down = Linear(fill(d * h), di, hi);
        m.layers.push_back(L);
    }
    m.final_norm = fill(d);
    m.lm_head = Linear(fill(c.vocab_size * d), c.vocab_size, di);
    return m;
}

void test_kv_cache_matches_full_forward() {
    diaphane::Model m = tiny_model();
    std::vector<int> tokens = {1, 5, 3, 9, 0, 7, 7, 2, 4, 6, 8, 1};
    auto full = diaphane::forward(m, tokens);  // slow, no cache

    diaphane::KVCache cache(m.config);
    float worst = 0.0f;
    for (std::size_t t = 0; t < tokens.size(); t++) {
        auto step = diaphane::forward_step(m, cache, tokens[t]);  // fast
        for (int w = 0; w < m.config.vocab_size; w++) {
            worst = std::fmax(worst, std::fabs(step[w] - full[t][w]));
        }
    }
    check(worst < 1e-5f, "kv cache gives the same logits as full forward");
    check(cache.pos == 12 && cache.full(), "kv cache counts positions");

    bool threw = false;
    try {
        diaphane::forward_step(m, cache, 1);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "kv cache refuses to overflow");

    // After clear(), the same tokens give the same logits again.
    cache.clear();
    auto again = diaphane::forward_step(m, cache, tokens[0]);
    check(close(again[3], full[0][3]), "kv cache clear starts over");
}

void test_sampler() {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f, 0.5f};

    // Temperature 0 is greedy: always the biggest.
    diaphane::Sampler greedy(0.0f, 0.9f, 1);
    check(greedy.sample(logits) == 1, "temperature 0 picks the top token");

    // A tiny top-p keeps only the single most likely token.
    diaphane::Sampler narrow(1.0f, 0.01f, 1);
    bool always_top = true;
    for (int i = 0; i < 100; i++) always_top &= narrow.sample(logits) == 1;
    check(always_top, "tiny top-p keeps only the top token");

    // With top-p 1 and temperature 1, picks follow softmax probabilities.
    // softmax(1, 3, 2, 0.5) ~ (0.085, 0.631, 0.232, 0.052)
    diaphane::Sampler fair(1.0f, 1.0f, 7);
    std::vector<int> counts(4, 0);
    const int n = 20000;
    for (int i = 0; i < n; i++) counts[fair.sample(logits)]++;
    check(std::fabs(counts[1] / static_cast<float>(n) - 0.631f) < 0.02f &&
          std::fabs(counts[0] / static_cast<float>(n) - 0.085f) < 0.02f,
          "sampling follows the probabilities");

    // top-p 0.8 keeps tokens 1 and 2 (0.631 + 0.232 >= 0.8), never 0 or 3.
    diaphane::Sampler nucleus(1.0f, 0.8f, 7);
    bool only_nucleus = true;
    for (int i = 0; i < 2000; i++) {
        int t = nucleus.sample(logits);
        only_nucleus &= (t == 1 || t == 2);
    }
    check(only_nucleus, "top-p cuts off the unlikely tokens");

    // Same seed, same choices.
    diaphane::Sampler a(0.8f, 0.9f, 123), b(0.8f, 0.9f, 123);
    bool same = true;
    for (int i = 0; i < 50; i++) same &= a.sample(logits) == b.sample(logits);
    check(same, "same seed gives the same picks");
}

void test_trace() {
    diaphane::Model m = tiny_model();
    const diaphane::Config& c = m.config;
    std::vector<int> tokens = {1, 5, 3, 9, 0, 7};
    diaphane::KVCache plain(c), traced(c);

    bool same = true, sums_to_one = true, right_shape = true;
    for (std::size_t t = 0; t < tokens.size(); t++) {
        diaphane::StepTrace tr;
        auto a = diaphane::forward_step(m, plain, tokens[t]);         // off
        auto b = diaphane::forward_step(m, traced, tokens[t], &tr);   // on
        same &= a == b;  // tracing must not change a single bit

        right_shape &= tr.pos == static_cast<int>(t) && tr.token == tokens[t] &&
                       static_cast<int>(tr.attention.size()) == c.n_layers &&
                       static_cast<int>(tr.attention_ms.size()) == c.n_layers;
        for (const auto& layer : tr.attention) {
            right_shape &= static_cast<int>(layer.size()) == c.n_heads;
            for (const auto& head : layer) {
                right_shape &= head.size() == t + 1;  // positions 0..t
                float total = 0.0f;
                for (float w : head) total += w;
                sums_to_one &= close(total, 1.0f);
            }
        }
        auto avg = diaphane::mean_attention(tr, c.n_layers - 1);
        float total = 0.0f;
        for (float w : avg) total += w;
        sums_to_one &= close(total, 1.0f);
    }
    check(same, "tracing does not change the logits");
    check(right_shape, "trace has one row per layer, head and position");
    check(sums_to_one, "attention weights add up to 1");

    // The very first token can only look at itself: weight exactly 1.
    diaphane::KVCache fresh(c);
    diaphane::StepTrace first;
    diaphane::forward_step(m, fresh, 3, &first);
    check(close(first.attention[0][0][0], 1.0f), "first token looks at itself");
}

void test_top_guesses() {
    // e^1, e^3, e^2, e^0.5 = 2.718, 20.09, 7.389, 1.649 (sum 31.85),
    // so the chances are 0.085, 0.631, 0.232, 0.052.
    auto top = diaphane::top_guesses({1.0f, 3.0f, 2.0f, 0.5f}, 2);
    check(top.size() == 2 && top[0].id == 1 && top[1].id == 2,
          "top guesses are in order");
    check(close(top[0].prob, 0.631f, 1e-3f), "top guess probability");
    check(diaphane::top_guesses({1.0f, 2.0f}, 10).size() == 2,
          "top guesses never asks for more than exist");

    // 6 layers, 6 kv heads of 48 = kv_dim 288, 10 tokens:
    // 2 (key + value) * 6 * 10 * 288 * 4 bytes = 138240.
    diaphane::Config c;
    c.dim = 288;
    c.n_layers = 6;
    c.n_heads = 6;
    c.n_kv_heads = 6;
    check(diaphane::kv_cache_bytes(c, 10) == 138240, "kv cache size in bytes");
}

}  // namespace

void test_int8() {
    // Rounding to int8 loses at most half a step (scale / 2) per number.
    std::mt19937 rng(7);
    std::vector<float> W(4 * 64);
    for (float& w : W) w = static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
    W[5] = 3.0f;  // one big number: its group gets a bigger scale
    diaphane::QMatrix q = diaphane::quantize_matrix(W, 4, 64);
    check(q.scale.size() == 8, "int8 keeps one scale per 32 numbers");
    std::vector<float> back = diaphane::dequantize(q);
    bool within = true;
    for (std::size_t i = 0; i < W.size(); i++) {
        float half_step = q.scale[i / diaphane::kGroupSize] / 2.0f + 1e-6f;
        if (std::fabs(back[i] - W[i]) > half_step) within = false;
    }
    check(within, "int8 rounding error is at most half a step");
    check(close(back[5], 3.0f), "int8 keeps the biggest number exactly");

    // An int8 matmul gives almost the same answer as the float one.
    std::vector<float> x(64);
    for (float& v : x) v = static_cast<float>(rng() % 2001) / 1000.0f - 1.0f;
    std::vector<float> exact(4), approx(4);
    diaphane::matmul(exact.data(), x.data(), W.data(), 4, 64);
    diaphane::Linear L(W, 4, 64);
    L.q = diaphane::quantize_matrix(W, 4, 64);
    L.w.clear();
    diaphane::matmul(approx.data(), x.data(), L);
    float worst = 0.0f;
    for (int r = 0; r < 4; r++) worst = std::fmax(worst, std::fabs(exact[r] - approx[r]));
    check(worst < 0.05f, "int8 matmul is close to float matmul");

    // A whole (tiny) model: int8 picks the same top token as float.
    diaphane::Model m = tiny_model(64, 128);
    diaphane::Model mq = m;
    diaphane::quantize_model(mq);
    check(diaphane::weight_bytes(mq) * 2 < diaphane::weight_bytes(m),
          "int8 model is much smaller");
    diaphane::KVCache c1(m.config), c2(mq.config);
    int same = 0;
    for (int t : {1, 5, 3, 9, 0, 7}) {
        auto a = diaphane::forward_step(m, c1, t);
        auto b = diaphane::forward_step(mq, c2, t);
        auto ia = std::max_element(a.begin(), a.end()) - a.begin();
        auto ib = std::max_element(b.begin(), b.end()) - b.begin();
        if (ia == ib) same++;
    }
    check(same >= 5, "int8 model picks the same top token as float");

    // Save as an int8 file and load it back: the matrices are unchanged.
    std::string path = "test_int8_model.bin";
    diaphane::save_model_int8(mq, path);
    diaphane::Model back_m = diaphane::load_model(path);
    std::remove(path.c_str());
    check(back_m.layers[1].w_down.q.q == mq.layers[1].w_down.q.q &&
              back_m.layers[1].w_down.q.scale == mq.layers[1].w_down.q.scale &&
              back_m.lm_head.q.q == mq.lm_head.q.q,
          "int8 file keeps every matrix exactly");
    check(back_m.final_norm == mq.final_norm, "int8 file keeps the norms");
}

void test_threads() {
    // Every index is handled exactly once, whatever the thread count.
    for (int threads : {1, 3, 8}) {
        diaphane::set_thread_count(threads);
        std::vector<int> hits(1000, 0);
        diaphane::parallel_for(1000, [&](int begin, int end) {
            for (int i = begin; i < end; i++) hits[i]++;
        });
        bool once = true;
        for (int h : hits) once = once && h == 1;
        check(once, "parallel_for covers every index once");
    }
    // Threads change nothing about the answer: same logits, bit for bit.
    diaphane::Model m = tiny_model(64, 128);
    diaphane::Model mq = m;
    diaphane::quantize_model(mq);
    for (const diaphane::Model* model : {&m, &mq}) {
        std::vector<std::vector<float>> runs;
        for (int threads : {1, 4}) {
            diaphane::set_thread_count(threads);
            diaphane::KVCache cache(model->config);
            std::vector<float> all;
            for (int t : {1, 5, 3, 9}) {
                auto l = diaphane::forward_step(*model, cache, t);
                all.insert(all.end(), l.begin(), l.end());
            }
            runs.push_back(all);
        }
        check(runs[0] == runs[1], "threads give the same logits");
    }
    diaphane::set_thread_count(1);
}

int main() {
    test_matmul();
    test_rmsnorm();
    test_softmax();
    test_silu();
    test_rope();
    test_tokenizer();
    test_kv_cache_matches_full_forward();
    test_sampler();
    test_trace();
    test_top_guesses();
    test_int8();
    test_threads();
    if (failures == 0) std::cout << "all checks passed\n";
    return failures == 0 ? 0 : 1;
}
