// sampler.cpp: temperature and top-p sampling.

#include "sampler.h"

#include <algorithm>  // std::sort
#include <numeric>    // std::iota

#include "ops.h"

namespace diaphane {

Sampler::Sampler(float temperature, float top_p, std::uint32_t seed)
    : temperature_(temperature), top_p_(top_p), rng_(seed) {}

int Sampler::argmax(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(v.size()); i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

float Sampler::random01() {
    // rng_() gives 32 random bits. Keep the top 24 and divide by 2^24:
    // every result is exact in a float and strictly below 1.
    return static_cast<float>(rng_() >> 8) / 16777216.0f;
}

int Sampler::sample(std::vector<float> logits) {
    if (temperature_ <= 0.0f) return argmax(logits);

    // 1. Temperature, then softmax: scores -> probabilities.
    for (float& x : logits) x /= temperature_;
    softmax(logits.data(), static_cast<int>(logits.size()));
    const std::vector<float>& probs = logits;

    // 2. Sort token ids from most to least likely.
    std::vector<int> order(probs.size());
    std::iota(order.begin(), order.end(), 0);  // 0, 1, 2, ...
    std::sort(order.begin(), order.end(),
              [&probs](int a, int b) { return probs[a] > probs[b]; });

    // 3. Top-p: walk down the list until we have top_p of the probability.
    //    Those tokens are the "nucleus"; everything after is cut off.
    float total = 0.0f;
    std::size_t keep = 0;
    while (keep < order.size()) {
        total += probs[order[keep]];
        keep++;
        if (total >= top_p_) break;
    }

    // 4. Roll the die: a random point in [0, total), then find which
    //    token's slice of the line it lands on.
    float r = random01() * total;
    float running = 0.0f;
    for (std::size_t i = 0; i < keep; i++) {
        running += probs[order[i]];
        if (r < running) return order[i];
    }
    return order[keep - 1];  // only reached through rounding
}

}  // namespace diaphane
