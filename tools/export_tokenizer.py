"""Export a SentencePiece tokenizer.model to Diaphane's tokenizer .bin format.

Usage:
    python tools/export_tokenizer.py tokenizer.model models/tokenizer.bin

The file layout is described at the top of src/tokenizer.cpp.
"""

import argparse
import struct

from sentencepiece import SentencePieceProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="SentencePiece tokenizer.model file")
    parser.add_argument("out", help="output .bin file")
    args = parser.parse_args()

    sp = SentencePieceProcessor(model_file=args.model)
    n = sp.vocab_size()
    with open(args.out, "wb") as f:
        f.write(b"DTOK")
        f.write(struct.pack("<i", n))
        for i in range(n):
            # SentencePiece writes a space as "▁". We store a real space.
            text = sp.id_to_piece(i).replace("\u2581", " ").encode("utf-8")
            f.write(struct.pack("<fi", sp.get_score(i), len(text)))
            f.write(text)
    print(f"wrote {args.out}: {n} tokens")


if __name__ == "__main__":
    main()
