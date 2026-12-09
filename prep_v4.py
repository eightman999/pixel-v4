import json, os, sys
import numpy as np
from tokenizers import Tokenizer

WORK = os.environ.get("PIXEL_WORK", os.path.expanduser("~/pixel-bench"))
FILES = [
    (os.path.expanduser("~/ft-v5/stage2c/stage2c_dedup.jsonl"), None),
    (os.path.expanduser("~/ft-v5/mix/aozora.jsonl"), 100_000_000),
]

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
    tok = Tokenizer.from_file(os.path.join(WORK, "tokenizer.json"))
    vocab_size = tok.get_vocab_size()
    print("vocab:", vocab_size, flush=True)

    rev = bytelevel_reverse()
    table = np.full((vocab_size, 16), 256, dtype=np.int32)
    trunc = 0
    lens = []
    for i in range(vocab_size):
        t = tok.id_to_token(i)
        if t is None:
            continue
        try:
            b = bytes(rev[c] for c in t)
        except KeyError:
            b = t.encode("utf-8", "ignore")
        lens.append(len(b))
        if len(b) > 16:
            trunc += 1
        table[i, : min(16, len(b))] = list(b[:16])
    print(f"byte table: mean len {np.mean(lens):.2f}, truncated {trunc}, empty {(np.array(lens)==0).sum()}", flush=True)
    np.save(os.path.join(WORK, "token_byte_table.npy"), table)

    train_tokens = []
    val_tokens = []
    train_bytes = 0
    val_bytes = 0
    doc_idx = 0
    for path, limit in FILES:
        read = 0
        texts = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                read += len(line)
                if limit and read > limit:
                    break
                try:
                    texts.append(json.loads(line)["text"])
                except Exception:
                    continue
                if len(texts) >= 2000:
                    encs = tok.encode_batch(texts)
                    for t, e in zip(texts, encs):
                        doc_idx += 1
                        if doc_idx % 50 == 0:
                            val_tokens.extend(e.ids); val_bytes += len(t.encode("utf-8"))
                        else:
                            train_tokens.extend(e.ids); train_bytes += len(t.encode("utf-8"))
                    texts = []
        if texts:
            encs = tok.encode_batch(texts)
            for t, e in zip(texts, encs):
                doc_idx += 1
                if doc_idx % 50 == 0:
                    val_tokens.extend(e.ids); val_bytes += len(t.encode("utf-8"))
                else:
                    train_tokens.extend(e.ids); train_bytes += len(t.encode("utf-8"))
        print("done", path, "docs so far", doc_idx, flush=True)

    np.array(train_tokens, dtype=np.uint16).tofile(os.path.join(WORK, "train.bin"))
    np.array(val_tokens, dtype=np.uint16).tofile(os.path.join(WORK, "val.bin"))
    stats = {
        "train_tokens": len(train_tokens), "val_tokens": len(val_tokens),
        "train_bytes": train_bytes, "val_bytes": val_bytes,
        "val_bytes_per_token": val_bytes / max(1, len(val_tokens)),
        "docs": doc_idx,
    }
    print(json.dumps(stats, indent=1), flush=True)
    json.dump(stats, open(os.path.join(WORK, "data_stats.json"), "w"))

if __name__ == "__main__":
    main()
