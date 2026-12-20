// quant.h: int8 quantization, a way to make the model 4x smaller and faster.
//
// A float takes 4 bytes. An int8 (a whole number from -127 to 127) takes 1.
// We cut every row of a weight matrix into groups of 32 numbers. For each
// group we keep one float "scale" and 32 small whole numbers:
//
//     real number  ~=  int8 number * scale
//
// scale is chosen so the biggest number in the group becomes 127. So each
// number is rounded to one of 255 steps between -max and +max. That loses a
// little precision, but the model barely notices.
//
// This is the same idea as the "Q8_0" format used by other engines.

#pragma once

#include <cstdint>
#include <vector>

namespace diaphane {

constexpr int kGroupSize = 32;  // numbers that share one scale

// A list of numbers stored as int8 groups (one row, or one input vector).
// Its length must be a multiple of kGroupSize.
struct QVector {
    std::vector<std::int8_t> q;  // the small whole numbers
    std::vector<float> scale;    // one per group of kGroupSize numbers
};

// A matrix stored as int8, one QVector-style row after another.
struct QMatrix {
    int rows = 0;
    int cols = 0;                // a multiple of kGroupSize
    std::vector<std::int8_t> q;  // rows * cols
    std::vector<float> scale;    // rows * cols / kGroupSize
};

// Turn n floats into int8 groups. n must be a multiple of kGroupSize.
void quantize(QVector& out, const float* x, int n);

// Turn a float matrix (rows x cols, row after row) into int8.
QMatrix quantize_matrix(const std::vector<float>& W, int rows, int cols);

// Turn int8 back into floats (used by tests to measure the rounding error).
std::vector<float> dequantize(const QMatrix& W);

// out = W * x, where both W and x are int8.
// Inside a group, 32 int8 * int8 products are added up as whole numbers
// (exact, and fast), then multiplied by the two scales once.
// Only rows [row_begin, row_end) are computed (so threads can share it).
void matmul_q8(float* out, const QVector& x, const QMatrix& W,
               int row_begin, int row_end);

}  // namespace diaphane
