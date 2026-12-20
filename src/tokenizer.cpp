// tokenizer.cpp: a byte-pair-encoding (BPE) tokenizer for Llama-style
// models (the SentencePiece kind, with scores).
//
// File layout (little-endian), written by tools/export_tokenizer.py:
//   4 bytes  magic "DTOK"
//   int32    vocab_size
//   then for each id: float score, int32 length, `length` bytes of text
//
// How encoding works, in plain words:
//   1. Put a space in front of the text (the model was trained that way).
//   2. Split it into single characters. A character that is not in the
//      vocabulary is split into its raw bytes instead ("byte fallback").
//   3. Look at every pair of neighbours. If the two glued together are also
//      in the vocabulary, that pair could be merged. Merge the pair with the
//      highest score. Repeat until no pair can be merged.

#include "tokenizer.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace diaphane {

namespace {

// Byte tokens are stored as text like "<0x41>". Ids 3..258 are bytes 0..255.
const int kFirstByteId = 3;

// How many bytes long is the UTF-8 character that starts with byte `c`?
int utf8_length(unsigned char c) {
    if (c < 0x80) return 1;            // 0xxxxxxx: plain ASCII
    if ((c >> 5) == 0x6) return 2;     // 110xxxxx
    if ((c >> 4) == 0xE) return 3;     // 1110xxxx
    if ((c >> 3) == 0x1E) return 4;    // 11110xxx
    return 1;                          // broken byte: treat it alone
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open tokenizer file: " + path);

    char magic[4];
    in.read(magic, 4);
    if (!in || std::memcmp(magic, "DTOK", 4) != 0) {
        throw std::runtime_error("not a Diaphane tokenizer file: " + path);
    }
    std::int32_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!in || n <= 0) throw std::runtime_error("bad tokenizer file");

    pieces_.resize(n);
    scores_.resize(n);
    for (int id = 0; id < n; id++) {
        std::int32_t len = 0;
        in.read(reinterpret_cast<char*>(&scores_[id]), sizeof(float));
        in.read(reinterpret_cast<char*>(&len), sizeof(len));
        if (!in || len < 0) throw std::runtime_error("bad tokenizer file");
        pieces_[id].resize(len);
        in.read(&pieces_[id][0], len);
        if (!in) throw std::runtime_error("tokenizer file ended too early");
        lookup_.emplace(pieces_[id], id);
    }
}

std::vector<int> Tokenizer::encode(const std::string& text,
                                   bool add_bos) const {
    std::vector<int> ids;
    if (add_bos) ids.push_back(bos_id());
    if (text.empty()) return ids;

    // Steps 1 and 2: leading space, then one token per character.
    std::string s = " " + text;
    std::vector<int> parts;
    for (std::size_t i = 0; i < s.size();) {
        int len = utf8_length(static_cast<unsigned char>(s[i]));
        std::string ch = s.substr(i, len);
        auto found = lookup_.find(ch);
        if (found != lookup_.end()) {
            parts.push_back(found->second);
        } else {
            // Byte fallback: one token per raw byte.
            for (unsigned char b : ch) parts.push_back(kFirstByteId + b);
        }
        i += ch.size();
    }

    // Step 3: keep merging the best neighbouring pair.
    while (true) {
        float best_score = -1e30f;
        int best_id = -1;
        std::size_t best_pos = 0;
        for (std::size_t i = 0; i + 1 < parts.size(); i++) {
            std::string glued = pieces_[parts[i]] + pieces_[parts[i + 1]];
            auto found = lookup_.find(glued);
            if (found != lookup_.end() && scores_[found->second] > best_score) {
                best_score = scores_[found->second];
                best_id = found->second;
                best_pos = i;
            }
        }
        if (best_id == -1) break;  // nothing left to merge
        parts[best_pos] = best_id;
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_pos) + 1);
    }

    ids.insert(ids.end(), parts.begin(), parts.end());
    return ids;
}

std::string Tokenizer::decode(int previous, int id) const {
    if (id < 0 || id >= vocab_size()) return "";
    std::string piece = pieces_[id];
    // Right after "<s>", drop the space that encode() added at the front.
    if (previous == bos_id() && !piece.empty() && piece[0] == ' ') {
        piece.erase(0, 1);
    }
    // A byte token like "<0x0A>" becomes that single raw byte.
    if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 &&
        piece[5] == '>') {
        int byte = std::stoi(piece.substr(3, 2), nullptr, 16);  // hex -> int
        return std::string(1, static_cast<char>(byte));
    }
    return piece;
}

}  // namespace diaphane
