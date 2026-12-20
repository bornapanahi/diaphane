// test_core.cpp: small checks of the math and the tokenizer, with numbers
// worked out by hand. No model file needed. Run with `ctest`.

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ops.h"
#include "tokenizer.h"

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

}  // namespace

int main() {
    test_matmul();
    test_rmsnorm();
    test_softmax();
    test_silu();
    test_rope();
    test_tokenizer();
    if (failures == 0) std::cout << "all checks passed\n";
    return failures == 0 ? 0 : 1;
}
