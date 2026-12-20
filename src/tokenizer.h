// tokenizer.h: turn text into token ids and back.
//
// The model never sees letters, only numbers. Each number (token id) stands
// for a piece of text: a word, part of a word, or a single byte.

#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace diaphane {

class Tokenizer {
public:
    // Read a .bin file written by tools/export_tokenizer.py.
    explicit Tokenizer(const std::string& path);

    // Text -> ids. If add_bos is true, the "beginning of text" id comes first.
    std::vector<int> encode(const std::string& text, bool add_bos) const;

    // One id -> its text. `previous` is the id before it (needed to drop the
    // extra space at the start of a text).
    std::string decode(int previous, int id) const;

    // The raw text piece of one id, exactly as stored (byte tokens stay as
    // "<0x0A>" and so on). Used by the glass box to label tokens.
    const std::string& piece(int id) const { return pieces_.at(id); }

    int vocab_size() const { return static_cast<int>(pieces_.size()); }
    int bos_id() const { return 1; }  // "<s>"  beginning of text
    int eos_id() const { return 2; }  // "</s>" end of text

private:
    std::vector<std::string> pieces_;  // id -> text piece
    std::vector<float> scores_;        // id -> merge priority (higher first)
    std::unordered_map<std::string, int> lookup_;  // text piece -> id
};

}  // namespace diaphane
