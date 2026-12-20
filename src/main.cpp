// Diaphane: an LLM inference engine you can see through.
//
// main.cpp reads the command line, loads the model and tokenizer, and
// generates text one token at a time. Two modes:
//   normal  continue one prompt and exit
//   --chat  type a line, the model answers, repeat (the KV cache remembers
//           the whole conversation)

#include <chrono>     // timing
#include <cstdint>
#include <cstdlib>    // std::atoi, std::atof
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kv_cache.h"
#include "model.h"
#include "sampler.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

void print_usage() {
    std::cout <<
        "usage: diaphane -m MODEL.bin -t TOKENIZER.bin [options]\n"
        "  -p TEXT       prompt to continue (default: \"Once upon a time\")\n"
        "  -n NUMBER     most new tokens per answer (default: 256)\n"
        "  --temp T      temperature, 0 = always pick the top token\n"
        "                (default: 0.8)\n"
        "  --top-p P     sample only from the top tokens whose chances add\n"
        "                up to P (default: 0.9, 1 = off)\n"
        "  --seed S      random seed, same seed = same text (default: time)\n"
        "  --chat        chat in the terminal instead of one prompt\n"
        "  --no-cache    recompute every token each step (slow; for checks)\n"
        "  --dump FILE   write the prompt's token ids and logits to FILE\n"
        "                and exit (used by tools/check_logits.py)\n"
        "  --version     print the version\n";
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

// Everything generation needs, bundled so helper functions stay short.
struct Engine {
    const diaphane::Model& model;
    const diaphane::Tokenizer& tok;
    diaphane::KVCache& cache;
    diaphane::Sampler& sampler;
    bool use_cache;
    std::vector<int> ids;  // every token so far (prompt + answers)
};

// Run new tokens through the model ("prefill") and return the logits after
// the last one. With the cache, each token is one forward_step.
std::vector<float> feed(Engine& e, const std::vector<int>& new_ids) {
    std::vector<float> logits;
    for (int id : new_ids) {
        e.ids.push_back(id);
        if (e.use_cache) logits = diaphane::forward_step(e.model, e.cache, id);
    }
    if (!e.use_cache) logits = diaphane::forward(e.model, e.ids).back();
    return logits;
}

// Pick and print up to `max_new` tokens. Stops early at the end-of-text
// token or when the context is full. Returns how many tokens were made.
int generate(Engine& e, std::vector<float> logits, int max_new) {
    int made = 0;
    while (made < max_new) {
        int next = e.sampler.sample(logits);
        // These small story models mark the end of a story with <s> or </s>.
        if (next == e.tok.bos_id() || next == e.tok.eos_id()) break;
        std::cout << e.tok.decode(e.ids.back(), next) << std::flush;
        made++;
        if (static_cast<int>(e.ids.size()) >= e.model.config.max_seq_len) {
            e.ids.push_back(next);
            break;  // no room to run this token through the model
        }
        logits = feed(e, {next});
    }
    return made;
}

void run_prompt(Engine& e, const std::string& prompt, int steps) {
    std::vector<int> prompt_ids = e.tok.encode(prompt, /*add_bos=*/true);
    // Print the prompt, then each new token as soon as it is chosen.
    for (std::size_t i = 1; i < prompt_ids.size(); i++) {
        std::cout << e.tok.decode(prompt_ids[i - 1], prompt_ids[i]);
    }
    std::cout << std::flush;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits = feed(e, prompt_ids);
    auto t1 = std::chrono::steady_clock::now();
    int made = generate(e, logits, steps);
    auto t2 = std::chrono::steady_clock::now();

    double prefill = std::chrono::duration<double>(t1 - t0).count();
    double gen = std::chrono::duration<double>(t2 - t1).count();
    std::cout << "\n\n[prompt: " << prompt_ids.size() << " tokens in "
              << prefill << " s | generated: " << made << " tokens in " << gen
              << " s, " << (gen > 0 ? made / gen : 0.0) << " tokens/s]\n";
}

void run_chat(Engine& e, int steps) {
    std::cout << "Diaphane chat. Type some text and the model continues it.\n"
                 "/reset starts a new conversation, /quit (or Ctrl+C) exits.\n";
    std::string line;
    while (true) {
        std::cout << "\n> " << std::flush;
        if (!std::getline(std::cin, line) || line == "/quit") break;
        if (line == "/reset") {
            e.ids.clear();
            e.cache.clear();
            std::cout << "(new conversation)\n";
            continue;
        }
        if (line.empty()) continue;

        // The first line starts with <s>; later lines just add on.
        std::vector<int> new_ids = e.tok.encode(line, e.ids.empty());
        // Leave room for at least a short answer, otherwise start over.
        int room = e.model.config.max_seq_len - static_cast<int>(e.ids.size());
        if (static_cast<int>(new_ids.size()) + 16 > room) {
            std::cout << "(context full, starting a new conversation)\n";
            e.ids.clear();
            e.cache.clear();
            new_ids = e.tok.encode(line, true);
            if (static_cast<int>(new_ids.size()) >= e.model.config.max_seq_len) {
                std::cout << "(that line is too long for this model)\n";
                continue;
            }
        }
        std::vector<float> logits = feed(e, new_ids);
        generate(e, logits, steps);
        std::cout << "\n";
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string model_path, tokenizer_path, dump_path;
    std::string prompt = "Once upon a time";
    int steps = 256;
    float temperature = 0.8f;
    float top_p = 0.9f;
    auto seed = static_cast<std::uint32_t>(
        std::chrono::system_clock::now().time_since_epoch().count());
    bool chat = false;
    bool use_cache = true;

    // Read the command line: each option is followed by its value.
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        bool has_value = i + 1 < argc;
        if (arg == "--version") {
            std::cout << "diaphane 0.2.0\n";
            return 0;
        } else if (arg == "-m" && has_value) {
            model_path = argv[++i];
        } else if (arg == "-t" && has_value) {
            tokenizer_path = argv[++i];
        } else if (arg == "-p" && has_value) {
            prompt = argv[++i];
        } else if (arg == "-n" && has_value) {
            steps = std::atoi(argv[++i]);
        } else if (arg == "--temp" && has_value) {
            temperature = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--top-p" && has_value) {
            top_p = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--seed" && has_value) {
            seed = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--chat") {
            chat = true;
        } else if (arg == "--no-cache") {
            use_cache = false;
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
        diaphane::KVCache cache(model.config);
        diaphane::Sampler sampler(temperature, top_p, seed);
        Engine engine{model, tok, cache, sampler, use_cache, {}};

        if (!dump_path.empty()) {
            // Logits for every prompt position, made with the KV cache
            // (the same path generation uses), so the Hugging Face check
            // tests the fast code.
            std::vector<int> ids = tok.encode(prompt, /*add_bos=*/true);
            std::vector<std::vector<float>> logits;
            for (int id : ids) logits.push_back(diaphane::forward_step(model, cache, id));
            dump(dump_path, ids, logits);
            std::cout << "wrote " << ids.size() << " positions to "
                      << dump_path << "\n";
            return 0;
        }

        if (chat) {
            run_chat(engine, steps);
        } else {
            run_prompt(engine, prompt, steps);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
