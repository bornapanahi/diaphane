// ops.h: the basic math a transformer is built from.
//
// Every function here works on plain arrays of floats (std::vector<float>
// or a pointer into one). No classes, no tricks: just loops you can read.

#pragma once

#include <cstddef>  // std::size_t

#include "model.h"

namespace diaphane {

// out = W * x
// W is a matrix with `rows` rows and `cols` columns, stored row after row.
// x has `cols` numbers, out gets `rows` numbers.
// This one function does almost all of the work in the whole model.
void matmul(float* out, const float* x, const float* W, int rows, int cols);

// The same, for a Linear weight (model.h): float or int8, whichever it holds.
// For int8, x is first rounded to int8 too, so the inner loop is all
// whole numbers (see quant.h).
void matmul(float* out, const float* x, const Linear& W);

// RMSNorm: scale x so its "average size" is 1, then multiply each number
// by a learned weight. Keeps numbers from growing or shrinking layer by layer.
void rmsnorm(float* out, const float* x, const float* weight, int size,
             float eps);

// Softmax: turn any list of scores into probabilities (all positive,
// adding up to 1). Done in place.
void softmax(float* x, int size);

// SiLU ("swish"): x * sigmoid(x). A smooth on/off switch used in the
// feed-forward block.
float silu(float x);

// RoPE (rotary position embedding): rotate pairs of numbers in a query or
// key vector by an angle that depends on the token's position. This is how
// attention knows word order.
// vec holds n_heads vectors of head_dim numbers each, one after another.
void rope(float* vec, int n_heads, int head_dim, int pos, float theta);

}  // namespace diaphane
