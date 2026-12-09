import glob, json, os, random
import numpy as np
from tokenizers import Tokenizer

WORK = os.environ.get("PIXEL_WORK", os.path.expanduser("~/pixel-bench"))
OUT = os.path.join(WORK, "data_v4")
os.makedirs(OUT, exist_ok=True)
NAS = os.environ.get("J72_HF_ROOT", "/mnt/nas-other/j72-datasets/raw/hf")

DOMAINS_JSONL = {
    "novel": [
        "~/ft-v5/stage2c/stage2c_dedup.jsonl",
        "~/ft-v5/stage2c/ryoko.jsonl",
        "~/ft-v5/stage2c/kakuyomu.jsonl",
        "~/ft-v5/stage2c/hameln.jsonl",
        "~/ft-v5/stage2c/pixiv.jsonl",
        "~/ft-v5/mix/aozora.jsonl",
    ],
    "knowledge": [
        "~/ft-v5/mix/nas/wikipedia.jsonl",
        "~/ft-v5/mix/nas/kokkai.jsonl",
        "~/ft-v5/mix/nas/fineweb.jsonl",
        "~/ft-v5/mix/nas/japanese_pd.jsonl",
        "~/ft-v5/mix/nas/llmjp.jsonl",
    ],
    "dialogue": [
        "~/ft-v5/mix/nas/dialogue.jsonl",
    ],
}

def load_docs(path):
    docs = []
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        for line in f:
            try:
                docs.append(json.loads(line)["text"])
            except Exception:
                continue
    return docs

def dialogue_extra_docs():
    docs = []
    # OmniAICreator Japanese-Roleplay-Dialogues (flatten thread posts)
    p = os.path.join(NAS, "OmniAICreator__Japanese-Roleplay-Dialogues", "Japanese-Roleplay-Dialogues-Filtered.jsonl")
    n = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                parts = [d.get("first_post", "")]
                for post in d.get("posts", []):
                    parts.append(post.get("post_content", ""))
                text = "\n".join(x for x in parts if x)
                if len(text) > 50:
                    docs.append(text)
                    n += 1
            except Exception:
                continue
    print("dialogue omni-rp docs", n, flush=True)

    # Aratako SFW roleplay (flatten conversations)
    import pyarrow.parquet as pq
    for name in ["Aratako__Synthetic-Japanese-Roleplay-SFW-DeepSeek-V3-0324-20k",
                 "Aratako__Synthetic-Japanese-Roleplay-SFW-DeepSeek-R1-0528-10k"]:
        files = sorted(glob.glob(os.path.join(NAS, name, "data", "*.parquet")))
        n = 0
        for fp in files:
            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=1000, columns=["conversations"]):
                for row in batch.to_pylist():
                    turns = [c["content"] for c in row["conversations"] if c.get("content")]
                    text = "\n".join(turns)
                    if len(text) > 50:
                        docs.append(text)
                        n += 1
        print("dialogue", name, "docs", n, flush=True)

    # open2ch: livejupiter board only, cap flattened chars
    CAP = 150_000_000
    total = 0
    n = 0
    files = sorted(glob.glob(os.path.join(NAS, "p1atdev__open2ch", "all-corpus-cleaned", "*.parquet")))
    for fp in files:
        if total >= CAP:
            break
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=2000, columns=["dialogue", "board"]):
            for row in batch.to_pylist():
                if row["board"] != "livejupiter":
                    continue
                content = row["dialogue"]["content"]
                text = "\n".join(content)
                if len(text) > 30:
                    docs.append(text)
                    total += len(text)
                    n += 1
            if total >= CAP:
                break
    print("dialogue open2ch-livejupiter docs", n, "chars", total, flush=True)
    return docs

def main():
    tok = Tokenizer.from_file(os.path.join(WORK, "jtok_v4", "tokenizer.json"))
    rng = random.Random(42)
    stats = {}
    train_all = []
    for domain in ["novel", "knowledge", "dialogue"]:
        docs = []
        for p in DOMAINS_JSONL[domain]:
            d = load_docs(p)
            print(domain, p, len(d), "docs", flush=True)
            docs.extend(d)
        if domain == "dialogue":
            docs.extend(dialogue_extra_docs())
        rng.shuffle(docs)
        val_docs = docs[::100]
        train_docs = [d for i, d in enumerate(docs) if i % 100 != 0]
        print(domain, "train docs", len(train_docs), "val docs", len(val_docs), flush=True)

        def encode_all(ds):
            ids_all = []
            nbytes = 0
            for j in range(0, len(ds), 2000):
                chunk = ds[j:j + 2000]
                encs = tok.encode_batch(chunk)
                for t, e in zip(chunk, encs):
                    ids_all.extend(e.ids)
                    nbytes += len(t.encode("utf-8"))
            return ids_all, nbytes

        tr_ids, tr_bytes = encode_all(train_docs)
        va_ids, va_bytes = encode_all(val_docs)
        np.array(va_ids, dtype=np.uint16).tofile(os.path.join(OUT, f"val_{domain}.bin"))
        stats[domain] = {
            "tokens": len(tr_ids), "bytes": tr_bytes,
            "bytes_per_token": tr_bytes / max(1, len(tr_ids)),
            "val_tokens": len(va_ids), "val_bytes_per_token": va_bytes / max(1, len(va_ids)),
        }
        train_all.extend(tr_ids)
        print(domain, stats[domain], flush=True)

    np.array(train_all, dtype=np.uint16).tofile(os.path.join(OUT, "train.bin"))
    stats["total_tokens"] = len(train_all)
    print(json.dumps(stats, indent=1), flush=True)
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"))

if __name__ == "__main__":
    main()
