# Trace format

`diaphane --trace FILE` saves everything the glass box saw as one JSON file.
The browser demo (Phase 4) reads the same file, and so can your own scripts.
`tools/check_trace.py` checks that a file follows this format.

```
diaphane -m models/stories15M.bin -t models/tokenizer.bin -n 20 --trace trace.json
```

## Layout

```json
{
  "format": "diaphane-trace",
  "version": 1,
  "model": {"dim": 288, "n_layers": 6, "n_heads": 6, "n_kv_heads": 6,
            "vocab_size": 32000, "max_seq_len": 256},
  "steps": [ ... one object per token that went through the model ... ]
}
```

Each step is one call of `forward_step`: one token goes in, scores for the
next token come out.

| Field | Meaning |
|-------|---------|
| `pos` | position of the token in the text (0 = `<s>`) |
| `token`, `text` | the token that went in: id and text piece |
| `next`, `next_text` | the token that came after it (`-1` / `null` for the last one) |
| `sampled` | `true` if `next` was picked by the sampler, `false` if it came from the prompt |
| `top` | the model's top guesses for the next token: `id`, `text`, `prob` (0 to 1, at temperature 1) |
| `kv_cache_bytes` | memory the KV cache holds after this step |
| `ms.total` | time for the whole step, in milliseconds |
| `ms.attention[l]`, `ms.ffn[l]` | time for layer `l`'s attention block and feed-forward block |
| `ms.output` | time for the final norm and the output matrix |
| `attention[l][h][s]` | how much this token looked at position `s`, in layer `l`, head `h`. Each list has `pos + 1` numbers that add up to 1 |

Text pieces are stored exactly as in the tokenizer: words usually start with
a space, and single bytes look like `<0x0A>` (a newline).

## Size

Attention grows with the square of the text length. For the 15M model,
20 tokens make a file of about 80 KB, and the full 256 tokens about 12 MB.
