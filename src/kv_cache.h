// kv_cache.h: remember every token's keys and values so they are computed
// only once.
//
// Without a cache, making token number 100 means running all 100 tokens
// through the model again. But the keys and values of old tokens never
// change: a token can only look BACK, so adding a new token does not change
// anything about the old ones. So we save them here, and each new token only
// computes its own key and value and reads the old ones from memory.

#pragma once

#include <cstddef>
#include <vector>

#include "model.h"

namespace diaphane {

struct KVCache {
    // One big block per layer, max_seq_len rows of kv_dim numbers.
    // Row `pos` holds the key (or value) of the token at that position.
    std::vector<std::vector<float>> k;  // [n_layers][max_seq_len * kv_dim]
    std::vector<std::vector<float>> v;  // same shape as k
    int pos = 0;      // how many tokens are stored so far
    int kv_dim = 0;
    int max_len = 0;

    explicit KVCache(const Config& c)
        : k(c.n_layers, std::vector<float>(
                            static_cast<std::size_t>(c.max_seq_len) * c.kv_dim())),
          v(k),
          kv_dim(c.kv_dim()),
          max_len(c.max_seq_len) {}

    bool full() const { return pos >= max_len; }

    // Forget everything (start a new text). The memory is kept and reused;
    // old rows are simply written over.
    void clear() { pos = 0; }

    // Pointer to the key (or value) row of layer `layer`, position `p`.
    float* key(int layer, int p) {
        return k[layer].data() + static_cast<std::size_t>(p) * kv_dim;
    }
    float* value(int layer, int p) {
        return v[layer].data() + static_cast<std::size_t>(p) * kv_dim;
    }
};

}  // namespace diaphane
