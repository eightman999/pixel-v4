"""Build token_byte_table.npy for a ByteLevel BPE tokenizer.

The Foveated-HyperPixel model embeds each token as a fixed-width sequence of
bytes (its "glyph"). The upstream release initializes token_byte_table to the
sentinel value 256 and never fills it, so training from scratch with the
public code alone is impossible. This script reconstructs the table by
reversing the ByteLevel byte->unicode mapping for every token.

Usage:
    python build_byte_table.py tokenizer.json token_byte_table.npy [--width 16]

Tokens whose byte sequence exceeds the glyph width are truncated; the script
reports how many were truncated and how many distinct tokens collide onto the
same glyph (i.e. where the "lossless" claim breaks).
"""
import argparse
import numpy as np
from tokenizers import Tokenizer


def bytelevel_reverse():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    rev = {}
    for b, c in zip(bs, cs):
        rev[chr(c)] = b
    return rev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("output")
    ap.add_argument("--width", type=int, default=16)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    vocab_size = tok.get_vocab_size()
    rev = bytelevel_reverse()
    table = np.full((vocab_size, args.width), 256, dtype=np.int32)
    trunc = 0
    lens = []
    for i in range(vocab_size):
        t = tok.id_to_token(i)
        if t is None:
            lens.append(0)
            continue
        try:
            b = bytes(rev[c] for c in t)
        except KeyError:
            b = t.encode("utf-8", "ignore")
        lens.append(len(b))
        if len(b) > args.width:
            trunc += 1
        table[i, : min(args.width, len(b))] = list(b[: args.width])
    uniq = len({tuple(r) for r in table.tolist()})
    print(f"vocab {vocab_size}: mean byte len {np.mean(lens):.2f}, "
          f"truncated {trunc} ({100 * trunc / vocab_size:.1f}%), "
          f"glyph collisions {vocab_size - uniq} ({100 * (vocab_size - uniq) / vocab_size:.2f}%)")
    np.save(args.output, table)


if __name__ == "__main__":
    main()
