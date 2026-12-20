// glassbox.h: turn the raw trace numbers into things people can read.
//
// forward_step() fills a StepTrace (see trace.h). Here we add what happens
// around it (the model's top guesses, which token came next, how big the KV
// cache is) and then show it all, two ways:
//
//   1. In the terminal: one small "card" per generated token, then an
//      attention heatmap and a timing summary at the end.
//   2. As a JSON file: every number, for the browser demo (Phase 4) or for
//      your own scripts.

#pragma once

#include <cstddef>
#include <ostream>
#include <vector>

#include "model.h"
#include "tokenizer.h"
#include "trace.h"

namespace diaphane {

// One possible next token and how likely the model thinks it is.
struct Guess {
    int id = 0;
    float prob = 0.0f;  // 0..1
};

// The k most likely next tokens, best first. Probabilities are the model's
// own (softmax of the logits at temperature 1), before any sampling tricks.
std::vector<Guess> top_guesses(const std::vector<float>& logits, int k);

// Bytes of memory the KV cache holds for `positions` tokens:
// keys + values, for every layer, kv_dim floats each.
std::size_t kv_cache_bytes(const Config& c, int positions);

// Everything the glass box knows about one forward_step.
struct StepRecord {
    StepTrace trace;          // attention + timings, from forward_step
    std::vector<Guess> top;   // the model's best guesses for the NEXT token
    int next = -1;            // the token that actually came next (-1: none)
    bool sampled = false;     // true: picked by the sampler; false: prompt
    std::size_t kv_bytes = 0; // KV cache memory in use after this step
};

// Attention of one step in one layer, averaged over all heads.
// Returns pos + 1 numbers that add up to 1.
std::vector<float> mean_attention(const StepTrace& t, int layer);

// --- Terminal views -------------------------------------------------------

// One card for one generated token: top guesses, where it looked, the KV
// cache and the time. `ids` is every token so far (to name the positions it
// looked at). `layer` picks which layer's attention to describe.
void print_card(std::ostream& out, const Tokenizer& tok, const Config& c,
                const std::vector<int>& ids, const StepRecord& r,
                int step_number, int layer);

// A heatmap: one row per token, one column per earlier token. Darker
// characters mean more attention. Shows at most the last `max_rows` tokens.
void print_heatmap(std::ostream& out, const Tokenizer& tok,
                   const std::vector<StepRecord>& records, int layer,
                   int max_rows);

// Average time per step and how the KV cache grew.
void print_summary(std::ostream& out, const std::vector<StepRecord>& records);

// --- JSON export ----------------------------------------------------------

// Write one record as one JSON object (one entry of "steps").
void write_step_json(std::ostream& out, const Tokenizer& tok,
                     const StepRecord& r);

// Write every record as JSON. Format described in docs/TRACE-FORMAT.md.
void write_json(std::ostream& out, const Tokenizer& tok, const Config& c,
                const std::vector<StepRecord>& records);

}  // namespace diaphane
