// trace.h: what the glass box records while the model runs.
//
// forward_step() takes an optional pointer to a StepTrace. If the pointer is
// nullptr (the normal case), nothing is recorded and no clock is read: the
// only extra work is a few "is the pointer null?" checks, which cost nothing
// you could measure. If it points to a StepTrace, forward_step fills it in.
//
// This is what "trace hooks built into the core" means: the engine itself
// knows where the interesting numbers are, and hands them out on request.

#pragma once

#include <chrono>
#include <vector>

namespace diaphane {

struct StepTrace {
    int pos = 0;    // position of the token that was run
    int token = 0;  // its id

    // attention[layer][head][s] = how much this token looked at position s
    // (s = 0..pos). Each list adds up to 1, because it comes from softmax.
    std::vector<std::vector<std::vector<float>>> attention;

    // Time spent, in milliseconds.
    std::vector<double> attention_ms;  // per layer: norm, q/k/v, attention, wo
    std::vector<double> ffn_ms;        // per layer: the feed-forward block
    double output_ms = 0.0;            // final norm + the big lm_head matmul
    double total_ms = 0.0;             // the whole forward_step
};

// A tiny stopwatch. start() starts it. ms() gives the milliseconds since the
// last start() or ms(), and starts counting again from now.
// Making one does not read the clock, so an unused stopwatch costs nothing.
class Stopwatch {
public:
    void start() { last_ = std::chrono::steady_clock::now(); }
    double ms() {
        auto now = std::chrono::steady_clock::now();
        double out = std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
        return out;
    }

private:
    std::chrono::steady_clock::time_point last_;
};

}  // namespace diaphane
