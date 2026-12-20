// sampler.h: pick the next token from the model's scores.
//
// Greedy decoding always takes the top-scoring token. That is predictable
// but dull and often repeats itself. Sampling rolls a weighted die instead,
// with two knobs:
//
//   temperature  how adventurous to be. The scores are divided by it before
//                softmax. Below 1 the favourites get even more likely, above
//                1 the long shots catch up. 0 means greedy.
//   top_p        "nucleus" sampling. Keep only the most likely tokens whose
//                probabilities add up to top_p (e.g. 0.9), and never pick
//                from the long tail of weird ones. 1 means keep them all.

#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace diaphane {

class Sampler {
public:
    Sampler(float temperature, float top_p, std::uint32_t seed);

    // Choose a token id. `logits` is taken by value because we change it.
    int sample(std::vector<float> logits);

    // Index of the biggest number ("argmax"). Used when temperature is 0.
    static int argmax(const std::vector<float>& v);

private:
    // A random number in [0, 1). We build it ourselves from the raw
    // generator so the same seed gives the same text on every computer.
    float random01();

    float temperature_;
    float top_p_;
    std::mt19937 rng_;  // Mersenne Twister: a standard, repeatable generator
};

}  // namespace diaphane
