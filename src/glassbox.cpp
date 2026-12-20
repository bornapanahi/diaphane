// glassbox.cpp: terminal views and JSON export of the trace.

#include "glassbox.h"

#include <algorithm>  // std::partial_sort, std::min, std::max
#include <cmath>      // std::sqrt
#include <cstdio>     // std::snprintf
#include <numeric>    // std::iota
#include <string>

#include "ops.h"

namespace diaphane {

namespace {

// Show a token so spaces and newlines are visible: " the" -> " the" in
// quotes, a newline byte stays as <0x0A>.
std::string label(const Tokenizer& tok, int id) {
    return "\"" + tok.piece(id) + "\"";
}

// Pad (or cut) text to exactly `width` characters, for neat columns.
// Text is UTF-8, where one character can take 1 to 4 bytes. Bytes that
// continue a character look like 10xxxxxx, so we count only the others.
std::string fit(const std::string& s, std::size_t width) {
    std::string out;
    std::size_t chars = 0;
    for (char ch : s) {
        bool starts_char = (static_cast<unsigned char>(ch) & 0xC0) != 0x80;
        if (starts_char) {
            if (chars == width) break;  // full: cut the rest
            chars++;
        }
        out += ch;
    }
    out.append(width - chars, ' ');
    return out;
}

// A number with a fixed count of decimals, as text.
std::string fixed(double x, int decimals) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, x);
    return buf;
}

// A probability as a percentage, right-aligned: 0.412 -> " 41.2%".
std::string percent(float p) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%5.1f%%", p * 100.0f);
    return buf;
}

// A bar of '#' characters, `width` long when value = 1.
std::string bar(float value, int width) {
    int n = static_cast<int>(value * width + 0.5f);
    return std::string(static_cast<std::size_t>(std::max(n, 0)), '#');
}

// Text for JSON: put quotes around it and escape the special characters.
std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) {
        auto u = static_cast<unsigned char>(ch);
        if (ch == '"') out += "\\\"";
        else if (ch == '\\') out += "\\\\";
        else if (ch == '\n') out += "\\n";
        else if (ch == '\t') out += "\\t";
        else if (u < 0x20) {  // other control characters: \u00XX
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", u);
            out += buf;
        } else {
            out += ch;
        }
    }
    return out + "\"";
}

// A float with 5 significant digits: short, but precise enough to plot.
std::string num(double x) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.5g", x);
    return buf;
}

double sum(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s;
}

}  // namespace

std::vector<Guess> top_guesses(const std::vector<float>& logits, int k) {
    std::vector<float> probs = logits;
    softmax(probs.data(), static_cast<int>(probs.size()));

    // Sort only as much as we need: the first k ids end up in order.
    std::vector<int> ids(probs.size());
    std::iota(ids.begin(), ids.end(), 0);
    k = std::min(k, static_cast<int>(ids.size()));
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
                      [&probs](int a, int b) { return probs[a] > probs[b]; });

    std::vector<Guess> out;
    for (int i = 0; i < k; i++) out.push_back({ids[i], probs[ids[i]]});
    return out;
}

std::size_t kv_cache_bytes(const Config& c, int positions) {
    // 2 = one key and one value per token, per layer.
    return static_cast<std::size_t>(2) * c.n_layers * positions * c.kv_dim() *
           sizeof(float);
}

std::vector<float> mean_attention(const StepTrace& t, int layer) {
    const auto& heads = t.attention.at(layer);
    std::vector<float> avg(heads.at(0).size(), 0.0f);
    for (const auto& head : heads) {
        for (std::size_t s = 0; s < avg.size(); s++) avg[s] += head[s];
    }
    for (float& a : avg) a /= static_cast<float>(heads.size());
    return avg;
}

void print_card(std::ostream& out, const Tokenizer& tok, const Config& c,
                const std::vector<int>& ids, const StepRecord& r,
                int step_number, int layer) {
    const StepTrace& t = r.trace;
    out << "\n-- step " << step_number << " | position " << t.pos << " "
        << std::string(30, '-') << "\n";

    // 1. What the model guessed, and what was picked.
    out << " after    " << label(tok, t.token) << "\n";
    for (std::size_t i = 0; i < r.top.size(); i++) {
        const Guess& g = r.top[i];
        out << (i == 0 ? " guesses  " : "          ")
            << fit(label(tok, g.id), 14) << percent(g.prob) << " "
            << bar(g.prob, 20) << (g.id == r.next ? "  <- picked" : "")
            << "\n";
    }
    if (r.next >= 0) {
        bool in_top = false;
        for (const Guess& g : r.top) in_top |= g.id == r.next;
        if (!in_top) out << "          picked " << label(tok, r.next)
                         << " (not in the top " << r.top.size() << ")\n";
    }

    // 2. Where this token looked: the 3 positions with the most attention.
    std::vector<float> att = mean_attention(t, layer);
    std::vector<int> pos(att.size());
    std::iota(pos.begin(), pos.end(), 0);
    int k = std::min<int>(3, static_cast<int>(pos.size()));
    std::partial_sort(pos.begin(), pos.begin() + k, pos.end(),
                      [&att](int a, int b) { return att[a] > att[b]; });
    out << " looks at ";
    for (int i = 0; i < k; i++) {
        std::string who = pos[i] < static_cast<int>(ids.size())
                              ? label(tok, ids[pos[i]]) : "?";
        out << (i ? " | " : "") << who << " " << fixed(att[pos[i]] * 100, 0)
            << "%";
    }
    out << "  (layer " << layer + 1 << ", all heads)\n";

    // 3. KV cache and time.
    out << " kv cache " << t.pos + 1 << "/" << c.max_seq_len << " positions, "
        << fixed(r.kv_bytes / 1024.0, 0) << " KB\n";
    out << " time     " << fixed(t.total_ms, 2) << " ms = attention "
        << fixed(sum(t.attention_ms), 2) << " + feed-forward "
        << fixed(sum(t.ffn_ms), 2) << " + output " << fixed(t.output_ms, 2)
        << "\n";
}

void print_heatmap(std::ostream& out, const Tokenizer& tok,
                   const std::vector<StepRecord>& records, int layer,
                   int max_rows) {
    // From light to dark: more attention = a "heavier" character.
    const std::string shades = " .:-=+*#%@";
    int n = static_cast<int>(records.size());
    int first = std::max(0, n - max_rows);

    out << "\nAttention heatmap (layer " << layer + 1
        << ", average of all heads)\n"
        << "Each row is a token; each column is an earlier token it can look "
           "at.\n"
        << "Darker = more attention. Scale: \" .:-=+*#%@\" from 0% to 100%.\n\n";
    for (int row = first; row < n; row++) {
        std::vector<float> att = mean_attention(records[row].trace, layer);
        std::string line;
        for (int s = first; s <= row; s++) {
            // Square root makes small weights easier to see.
            float w = std::sqrt(std::max(att[s], 0.0f));
            int idx = std::min(9, static_cast<int>(w * 9.0f + 0.5f));
            line += shades[idx];
        }
        out << fit(std::to_string(records[row].trace.pos), 4)
            << fit(label(tok, records[row].trace.token), 12) << "|" << line
            << "\n";
    }
}

void print_summary(std::ostream& out, const std::vector<StepRecord>& records) {
    if (records.empty()) return;
    double total = 0, attn = 0, ffn = 0, outp = 0;
    for (const StepRecord& r : records) {
        total += r.trace.total_ms;
        attn += sum(r.trace.attention_ms);
        ffn += sum(r.trace.ffn_ms);
        outp += r.trace.output_ms;
    }
    double n = static_cast<double>(records.size());
    const StepRecord& a = records.front();
    const StepRecord& b = records.back();

    out << "\nTiming (average per step, " << records.size() << " steps)\n"
        << "  total        " << fixed(total / n, 2) << " ms\n"
        << "  attention    " << fixed(attn / n, 2) << " ms ("
        << fixed(100 * attn / total, 0) << "%)\n"
        << "  feed-forward " << fixed(ffn / n, 2) << " ms ("
        << fixed(100 * ffn / total, 0) << "%)\n"
        << "  output       " << fixed(outp / n, 2) << " ms ("
        << fixed(100 * outp / total, 0) << "%)\n"
        << "  attention block at position " << a.trace.pos << ": "
        << fixed(sum(a.trace.attention_ms), 3) << " ms, at position "
        << b.trace.pos << ": " << fixed(sum(b.trace.attention_ms), 3)
        << " ms\n";
    out << "\nKV cache grew from " << fixed(a.kv_bytes / 1024.0, 0) << " KB to "
        << fixed(b.kv_bytes / 1024.0, 0) << " KB ("
        << a.kv_bytes / (a.trace.pos + 1) << " bytes per token)\n";
}

void write_json(std::ostream& out, const Tokenizer& tok, const Config& c,
                const std::vector<StepRecord>& records) {
    out << "{\n\"format\": \"diaphane-trace\",\n\"version\": 1,\n"
        << "\"model\": {\"dim\": " << c.dim << ", \"n_layers\": " << c.n_layers
        << ", \"n_heads\": " << c.n_heads << ", \"n_kv_heads\": " << c.n_kv_heads
        << ", \"vocab_size\": " << c.vocab_size
        << ", \"max_seq_len\": " << c.max_seq_len << "},\n\"steps\": [\n";

    for (std::size_t i = 0; i < records.size(); i++) {
        const StepRecord& r = records[i];
        const StepTrace& t = r.trace;
        out << "{\"pos\": " << t.pos << ", \"token\": " << t.token
            << ", \"text\": " << json_string(tok.piece(t.token))
            << ", \"next\": " << r.next << ", \"next_text\": "
            << (r.next >= 0 ? json_string(tok.piece(r.next)) : "null")
            << ", \"sampled\": " << (r.sampled ? "true" : "false")
            << ", \"kv_cache_bytes\": " << r.kv_bytes;

        out << ",\n \"top\": [";
        for (std::size_t g = 0; g < r.top.size(); g++) {
            out << (g ? ", " : "") << "{\"id\": " << r.top[g].id
                << ", \"text\": " << json_string(tok.piece(r.top[g].id))
                << ", \"prob\": " << num(r.top[g].prob) << "}";
        }

        out << "],\n \"ms\": {\"total\": " << num(t.total_ms)
            << ", \"output\": " << num(t.output_ms) << ", \"attention\": [";
        for (std::size_t l = 0; l < t.attention_ms.size(); l++) {
            out << (l ? ", " : "") << num(t.attention_ms[l]);
        }
        out << "], \"ffn\": [";
        for (std::size_t l = 0; l < t.ffn_ms.size(); l++) {
            out << (l ? ", " : "") << num(t.ffn_ms[l]);
        }

        // attention[layer][head][position]
        out << "]},\n \"attention\": [";
        for (std::size_t l = 0; l < t.attention.size(); l++) {
            out << (l ? ",\n  [" : "\n  [");
            for (std::size_t h = 0; h < t.attention[l].size(); h++) {
                out << (h ? ", [" : "[");
                const auto& w = t.attention[l][h];
                for (std::size_t s = 0; s < w.size(); s++) {
                    out << (s ? "," : "") << num(w[s]);
                }
                out << "]";
            }
            out << "]";
        }
        out << "]}" << (i + 1 < records.size() ? "," : "") << "\n";
    }
    out << "]\n}\n";
}

}  // namespace diaphane
