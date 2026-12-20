// transformer.h: run the model on a list of tokens.

#pragma once

#include <vector>

#include "kv_cache.h"
#include "model.h"
#include "trace.h"

namespace diaphane {

// Run every token through the whole model and return the logits
// (one score per vocabulary word) for EVERY position.
// logits[t][w] = how strongly the model thinks word w comes after token t.
//
// This is the slow, simple version: it recomputes everything from the first
// token on every call. We keep it as a reference to check the fast one.
std::vector<std::vector<float>> forward(const Model& model,
                                        const std::vector<int>& tokens);

// The fast version: run ONE new token at position cache.pos.
// Its key and value are added to the cache, the old ones are read from it,
// and cache.pos goes up by one. Returns the logits for this token only.
// Gives the same numbers as forward(), just without redoing old work.
//
// If `trace` is not nullptr, the glass box data for this step (attention
// weights and timings) is written into it. Leave it out for normal runs.
std::vector<float> forward_step(const Model& model, KVCache& cache, int token,
                                StepTrace* trace = nullptr);

}  // namespace diaphane
