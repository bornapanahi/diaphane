// ops.cpp: the math from ops.h, written as plain loops.

#include "ops.h"

#include "threads.h"

#include <cmath>  // std::sqrt, std::exp, std::cos, std::sin, std::pow

namespace diaphane {

void matmul(float* out, const float* x, const float* W, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        // Row r of W starts at W + r * cols.
        const float* row = W + static_cast<std::size_t>(r) * cols;
        // Speed trick: keep 8 separate sums instead of 1. The CPU can then
        // do 8 multiply-adds at once (SIMD), because no sum has to wait for
        // the one before it. At the end the 8 sums are added together.
        float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            for (int j = 0; j < 8; j++) s[j] += row[c + j] * x[c + j];
        }
        float sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        for (; c < cols; c++) sum += row[c] * x[c];  // leftovers
        out[r] = sum;
    }
}

void matmul(float* out, const float* x, const Linear& W) {
    // Every thread computes its own slice of rows [begin, end).
    if (!W.is_int8()) {
        parallel_for(W.rows, [&](int begin, int end) {
            matmul(out + begin, x, W.w.data() + static_cast<std::size_t>(begin) * W.cols,
                   end - begin, W.cols);
        });
        return;
    }
    // thread_local: each thread keeps its own scratch vector, reused on
    // every call, so we don't allocate memory again and again.
    thread_local QVector xq;
    quantize(xq, x, W.cols);  // once, before the threads start
    // Careful: inside the lambda, the name `xq` would mean each worker
    // thread's OWN (empty) copy. So hand the workers a plain reference to
    // the main thread's copy.
    const QVector& xin = xq;
    parallel_for(W.rows, [&](int begin, int end) {
        matmul_q8(out, xin, W.q, begin, end);
    });
}

void rmsnorm(float* out, const float* x, const float* weight, int size,
             float eps) {
    // Mean of the squares.
    float ss = 0.0f;
    for (int i = 0; i < size; i++) {
        ss += x[i] * x[i];
    }
    ss /= static_cast<float>(size);
    // 1 / sqrt(mean + eps). eps avoids dividing by zero.
    float scale = 1.0f / std::sqrt(ss + eps);
    for (int i = 0; i < size; i++) {
        out[i] = weight[i] * (x[i] * scale);
    }
}

void softmax(float* x, int size) {
    // Subtract the largest value first. The answer is the same, but
    // exp() of a big number would overflow.
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

void rope(float* vec, int n_heads, int head_dim, int pos, float theta) {
    // Each head is rotated the same way. Inside a head, number i is paired
    // with number i + half (this is the Hugging Face Llama layout).
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float* v = vec + h * head_dim;
        for (int i = 0; i < half; i++) {
            // Early pairs spin fast, later pairs spin slowly.
            float freq = 1.0f / std::pow(theta, (2.0f * i) / head_dim);
            float angle = pos * freq;
            float c = std::cos(angle);
            float s = std::sin(angle);
            float a = v[i];
            float b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }
}

}  // namespace diaphane
