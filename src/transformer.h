// transformer.h: run the model on a list of tokens.

#pragma once

#include <vector>

#include "model.h"

namespace diaphane {

// Run every token through the whole model and return the logits
// (one score per vocabulary word) for EVERY position.
// logits[t][w] = how strongly the model thinks word w comes after token t.
//
// Phase 1 keeps this simple: each call recomputes everything from the first
// token. Phase 2 adds a KV cache so old tokens are not recomputed.
std::vector<std::vector<float>> forward(const Model& model,
                                        const std::vector<int>& tokens);

}  // namespace diaphane
