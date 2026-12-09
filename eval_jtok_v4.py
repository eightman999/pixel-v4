import json, os
import numpy as np
from tokenizers import Tokenizer

WORK = os.environ.get("PIXEL_WORK", os.path.expanduser("~/pixel-bench"))

def bytelevel_reverse():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

def byte_table_stats(tok, name):
    rev = bytelevel_reverse()
    vs = tok.get_vocab_size()
    table = np.full((vs, 16), 256, dtype=np.int32)
    lens = []
    for i in range(vs):
        t = tok.id_to_token(i)
        if t is None:
            lens.append(0); continue
        if t == "<|endoftext|>":
            lens.append(0); continue
        try:
            b = bytes(rev[c] for c in t)
        except KeyError:
            b = t.encode("utf-8", "ignore")
        lens.append(len(b))
        table[i, : min(16, len(b))] = list(b[:16])
    lens = np.array(lens)
    uniq = len(np.unique(table, axis=0))
    print(f"[{name}] byte len mean {lens.mean():.2f} max {lens.max()} >16B: {(lens>16).sum()} ({(lens>16).mean()*100:.1f}%) collisions: {vs - uniq}")
    return table

def main():
    # held-out-ish sample: tail docs of aozora + kakuyomu head (kakuyomu not in tokenizer training files as separate file, it is inside dedup; use aozora tail)
    texts = []
    with open(os.path.expanduser("~/ft-v5/mix/aozora.jsonl"), encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines[-300:]:
        texts.append(json.loads(line)["text"])
    total_chars = sum(len(t) for t in texts)
    total_bytes = sum(len(t.encode("utf-8")) for t in texts)
    print(f"eval texts: {len(texts)} docs, {total_chars} chars, {total_bytes} bytes")

    for name, path in [("negix16k", os.path.join(WORK, "tokenizer.json")),
                       ("jtok_v4", os.path.join(WORK, "jtok_v4", "tokenizer.json"))]:
        tok = Tokenizer.from_file(path)
        encs = tok.encode_batch(texts)
        ntok = sum(len(e.ids) for e in encs)
        # roundtrip check
        ok = all(tok.decode(e.ids) == t for e, t in zip(encs[:50], texts[:50]))
        print(f"[{name}] tokens {ntok}  chars/token {total_chars/ntok:.3f}  bytes/token {total_bytes/ntok:.3f}  roundtrip(50docs) {ok}")
        table = byte_table_stats(tok, name)
        if name == "jtok_v4":
            np.save(os.path.join(WORK, "jtok_v4", "token_byte_table.npy"), table)
            print("saved jtok_v4 token_byte_table.npy")

    tok = Tokenizer.from_file(os.path.join(WORK, "jtok_v4", "tokenizer.json"))
    for w in ["質問", "日本", "東京", "小説", "生成", "むかしむかし", "トークナイザ"]:
        e = tok.encode(w)
        print("smoke:", w, "->", len(e.ids), e.tokens)

if __name__ == "__main__":
    main()
