// quant.cpp: the int8 math from quant.h.

#include "quant.h"

#include <algorithm>  // std::copy
#include <cmath>      // std::fabs, std::round
#include <cstddef>
#include <stdexcept>

namespace diaphane {

void quantize(QVector& out, const float* x, int n) {
    if (n % kGroupSize != 0) {
        throw std::runtime_error("int8 needs sizes that are a multiple of 32");
    }
    int groups = n / kGroupSize;
    out.q.resize(n);
    out.scale.resize(groups);
    for (int g = 0; g < groups; g++) {
        const float* in = x + g * kGroupSize;
        // 1. Find the biggest number (ignoring its sign) in this group.
        float max_abs = 0.0f;
        for (int i = 0; i < kGroupSize; i++) {
            max_abs = std::fmax(max_abs, std::fabs(in[i]));
        }
        // 2. Pick the scale so that max_abs becomes 127.
        float scale = max_abs / 127.0f;
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;  // all zeros: keep 0
        out.scale[g] = scale;
        // 3. Divide by the scale and round to the nearest whole number.
        std::int8_t* q = out.q.data() + g * kGroupSize;
        for (int i = 0; i < kGroupSize; i++) {
            q[i] = static_cast<std::int8_t>(std::round(in[i] * inv));
        }
    }
}

QMatrix quantize_matrix(const std::vector<float>& W, int rows, int cols) {
    QMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.q.resize(static_cast<std::size_t>(rows) * cols);
    m.scale.resize(static_cast<std::size_t>(rows) * (cols / kGroupSize));
    QVector row;
    for (int r = 0; r < rows; r++) {
        quantize(row, W.data() + static_cast<std::size_t>(r) * cols, cols);
        // Copy this row's numbers and scales into their place in the matrix.
        std::copy(row.q.begin(), row.q.end(),
                  m.q.begin() + static_cast<std::ptrdiff_t>(r) * cols);
        std::copy(row.scale.begin(), row.scale.end(),
                  m.scale.begin() +
                      static_cast<std::ptrdiff_t>(r) * (cols / kGroupSize));
    }
    return m;
}

std::vector<float> dequantize(const QMatrix& W) {
    std::vector<float> out(W.q.size());
    for (std::size_t i = 0; i < out.size(); i++) {
        out[i] = W.q[i] * W.scale[i / kGroupSize];
    }
    return out;
}

void matmul_q8(float* out, const QVector& x, const QMatrix& W,
               int row_begin, int row_end) {
    const int groups = W.cols / kGroupSize;
    for (int r = row_begin; r < row_end; r++) {
        const std::int8_t* wq = W.q.data() + static_cast<std::size_t>(r) * W.cols;
        const float* ws = W.scale.data() + static_cast<std::size_t>(r) * groups;
        float sum = 0.0f;
        for (int g = 0; g < groups; g++) {
            // Whole-number dot product of one group. 32 products of at most
            // 127 * 127 fit easily in an int32, so nothing overflows.
            std::int32_t dot = 0;
            const std::int8_t* a = wq + g * kGroupSize;
            const std::int8_t* b = x.q.data() + g * kGroupSize;
            for (int i = 0; i < kGroupSize; i++) {
                dot += static_cast<std::int32_t>(a[i]) * b[i];
            }
            // Back to real numbers: multiply by both scales.
            sum += static_cast<float>(dot) * ws[g] * x.scale[g];
        }
        out[r] = sum;
    }
}

}  // namespace diaphane
