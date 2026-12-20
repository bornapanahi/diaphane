// Diaphane: an LLM inference engine you can see through.
//
// main.cpp reads the command line, loads the model and tokenizer, and
// generates text one token at a time with greedy decoding (always pick the
// highest-scoring next token).

#include <chrono>     // timing
#include <cstdint>
#include <cstdlib>    // std::atoi
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

void print_usage() {
    std::cout <<
        "usage: diaphane -m MODEL.bin -t TOKENIZER.bin [options]\n"
        "  -p TEXT      prompt to continue (default: \"Once upon a time\")\n"
        "  -n NUMBER    how many new tokens to generate (default: 64)\n"
        "  --dump FILE  write the prompt's token ids and logits to FILE\n"
        "               and exit (used by tools/check_logits.py)\n"
        "  --version    print the version\n";
}

// Index of the biggest number in the list ("argmax").
int argmax(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(v.size()); i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

// Save ids and logits so a Python script can compare them with the
// reference. Layout: int32 T, int32 vocab, T x int32 ids,
// T x vocab x float32 logits.
void dump(const std::string& path, const std::vector<int>& ids,
          const std::vector<std::vector<float>>& logits) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    std::int32_t T = static_cast<std::int32_t>(ids.size());
    std::int32_t V = static_cast<std::int32_t>(logits[0].size());
    out.write(reinterpret_cast<const char*>(&T), sizeof(T));
    out.write(reinterpret_cast<const char*>(&V), sizeof(V));
    for (int id : ids) {
        std::int32_t v = id;
        out.write(reinterpret_cast<const char*>(&v), sizeof(v));
    }
    for (const auto& row : logits) {
        out.write(reinterpret_cast<const char*>(row.data()),
                  static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string model_path, tokenizer_path, dump_path;
    std::string prompt = "Once upon a time";
    int steps = 64;

    // Read the command line: each option is followed by its value.
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        bool has_value = i + 1 < argc;
        if (arg == "--version") {
            std::cout << "diaphane 0.1.0\n";
            return 0;
        } else if (arg == "-m" && has_value) {
            model_path = argv[++i];
        } else if (arg == "-t" && has_value) {
            tokenizer_path = argv[++i];
        } else if (arg == "-p" && has_value) {
            prompt = argv[++i];
        } else if (arg == "-n" && has_value) {
            steps = std::atoi(argv[++i]);
        } else if (arg == "--dump" && has_value) {
            dump_path = argv[++i];
        } else {
            print_usage();
            return 1;
        }
    }
    if (model_path.empty() || tokenizer_path.empty()) {
        print_usage();
        return 1;
    }

    try {
        diaphane::Model model = diaphane::load_model(model_path);
        diaphane::Tokenizer tok(tokenizer_path);
        std::vector<int> ids = tok.encode(prompt, /*add_bos=*/true);

        if (!dump_path.empty()) {
            dump(dump_path, ids, diaphane::forward(model, ids));
            std::cout << "wrote " << ids.size() << " positions to "
                      << dump_path << "\n";
            return 0;
        }

        // Print the prompt, then each new token as soon as it is chosen.
        for (std::size_t i = 1; i < ids.size(); i++) {
            std::cout << tok.decode(ids[i - 1], ids[i]);
        }
        std::cout << std::flush;

        auto start = std::chrono::steady_clock::now();
        int made = 0;
        for (; made < steps; made++) {
            if (static_cast<int>(ids.size()) >= model.config.max_seq_len) break;
            auto logits = diaphane::forward(model, ids);
            int next = argmax(logits.back());
            // These small story models mark the end of a story with <s> or </s>.
            if (next == tok.bos_id() || next == tok.eos_id()) break;
            std::cout << tok.decode(ids.back(), next) << std::flush;
            ids.push_back(next);
        }
        double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - start).count();
        std::cout << "\n\n[" << made << " tokens in " << secs << " s, "
                  << (secs > 0 ? made / secs : 0.0) << " tokens/s]\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
