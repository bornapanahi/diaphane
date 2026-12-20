// web_api.cpp: the engine as a few plain functions, for the browser demo.
//
// The browser runs Diaphane compiled to WebAssembly (see web/). JavaScript
// can only call simple functions that take numbers and C strings, so this
// file wraps the engine in four of them. Every answer is a JSON string.
//
//   dp_load(model, tokenizer)          load the files, returns "" or an error
//   dp_info()                          the model's shape
//   dp_start(prompt, temp, top_p, seed)  run the prompt, return its steps
//   dp_next()                          pick and run one more token
//
// `extern "C"` keeps the plain C names, so JavaScript can find them. This is
// still standard C++; only the build (CMakeLists.txt) knows about the web.

#include <cstdint>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "glassbox.h"
#include "kv_cache.h"
#include "model.h"
#include "sampler.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

struct WebEngine {
    diaphane::Model model;
    std::unique_ptr<diaphane::Tokenizer> tok;
    std::unique_ptr<diaphane::KVCache> cache;
    std::unique_ptr<diaphane::Sampler> sampler;
    std::vector<int> ids;             // every token so far
    diaphane::StepRecord last;        // the most recent step
    std::vector<float> logits;        // its scores for the next token
};

std::unique_ptr<WebEngine> engine;
std::string answer;  // the returned C string points into this

const char* reply(const std::string& json) {
    answer = json;
    return answer.c_str();
}

// Escape text for JSON (quotes, backslashes, control characters).
std::string json_text(const std::string& s) {
    std::string out = "\"";
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += static_cast<char>(ch);
        } else if (ch < 0x20) {
            const char* hex = "0123456789abcdef";
            out += "\\u00";
            out += hex[ch >> 4];
            out += hex[ch & 15];
        } else {
            out += static_cast<char>(ch);
        }
    }
    return out + "\"";
}

// Run one token through the model with the glass box on.
void feed(WebEngine& e, int id) {
    e.ids.push_back(id);
    e.last = diaphane::StepRecord();
    e.logits = diaphane::forward_step(e.model, *e.cache, id, &e.last.trace);
    e.last.top = diaphane::top_guesses(e.logits, 10);
    e.last.kv_bytes = diaphane::kv_cache_bytes(e.model.config, e.cache->pos);
}

std::string step_json(const WebEngine& e) {
    std::ostringstream out;
    diaphane::write_step_json(out, *e.tok, e.last);
    return out.str();
}

}  // namespace

extern "C" {

const char* dp_load(const char* model_path, const char* tokenizer_path) {
    try {
        auto e = std::make_unique<WebEngine>();
        e->model = diaphane::load_model(model_path);
        diaphane::quantize_model(e->model);  // no-op for an int8 file
        e->tok = std::make_unique<diaphane::Tokenizer>(tokenizer_path);
        e->cache = std::make_unique<diaphane::KVCache>(e->model.config);
        engine = std::move(e);
        return reply("");
    } catch (const std::exception& ex) {
        return reply(ex.what());
    }
}

const char* dp_info() {
    if (!engine) return reply("null");
    const diaphane::Config& c = engine->model.config;
    std::ostringstream out;
    out << "{\"dim\": " << c.dim << ", \"hidden_dim\": " << c.hidden_dim
        << ", \"n_layers\": " << c.n_layers << ", \"n_heads\": " << c.n_heads
        << ", \"n_kv_heads\": " << c.n_kv_heads
        << ", \"vocab_size\": " << c.vocab_size
        << ", \"max_seq_len\": " << c.max_seq_len
        << ", \"weight_bytes\": " << diaphane::weight_bytes(engine->model) << "}";
    return reply(out.str());
}

// Start a new text. Returns {"steps": [...], "pieces": [...]}: for every
// prompt token after <s>, the step that saw it come next (see
// docs/TRACE-FORMAT.md) and the token as text.
const char* dp_start(const char* prompt, float temperature, float top_p,
                     std::uint32_t seed) {
    if (!engine) return reply("{\"error\": \"no model loaded\"}");
    try {
        WebEngine& e = *engine;
        e.cache->clear();
        e.ids.clear();
        e.sampler = std::make_unique<diaphane::Sampler>(temperature, top_p, seed);
        std::vector<int> prompt_ids = e.tok->encode(prompt, /*add_bos=*/true);
        if (static_cast<int>(prompt_ids.size()) >= e.model.config.max_seq_len) {
            return reply("{\"error\": \"prompt is too long\"}");
        }
        std::string steps, pieces;
        for (std::size_t i = 0; i < prompt_ids.size(); i++) {
            if (i > 0) {
                // The step before learns which token came next.
                e.last.next = prompt_ids[i];
                if (i > 1) {
                    steps += ",";
                    pieces += ",";
                }
                steps += step_json(e);
                pieces += json_text(e.tok->decode(prompt_ids[i - 1], prompt_ids[i]));
            }
            feed(e, prompt_ids[i]);
        }
        return reply("{\"steps\": [" + steps + "], \"pieces\": [" + pieces + "]}");
    } catch (const std::exception& ex) {
        return reply("{\"error\": " + json_text(ex.what()) + "}");
    }
}

// Pick the next token and run it through the model.
// Returns {"step": ..., "text": "...", "done": true/false}. The step is the
// one whose guesses chose this token: its attention, top guesses and times.
const char* dp_next() {
    if (!engine || !engine->sampler) return reply("{\"error\": \"call dp_start first\"}");
    try {
        WebEngine& e = *engine;
        int next = e.sampler->sample(e.logits);
        e.last.next = next;
        e.last.sampled = true;
        std::string step = step_json(e);
        bool done = next == e.tok->bos_id() || next == e.tok->eos_id();
        std::string text = done ? "" : e.tok->decode(e.ids.back(), next);
        if (!done && e.cache->pos + 1 >= e.model.config.max_seq_len) done = true;
        if (!done) feed(e, next);
        return reply("{\"step\": " + step + ", \"text\": " + json_text(text) +
                     ", \"done\": " + (done ? "true" : "false") + "}");
    } catch (const std::exception& ex) {
        return reply("{\"error\": " + json_text(ex.what()) + "}");
    }
}

}  // extern "C"
