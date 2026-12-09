import glob, json, os, random
import numpy as np
from tokenizers import Tokenizer
import pyarrow.parquet as pq

WORK = os.environ.get("PIXEL_WORK", os.path.expanduser("~/pixel-bench"))
OUT = os.path.join(WORK, "data_v12")
os.makedirs(OUT, exist_ok=True)
NAS = os.environ.get("J72_HF_ROOT", "/mnt/nas-other/j72-datasets/raw/hf")
rng = random.Random(123)

tok = Tokenizer.from_file(os.path.join(WORK, "jtok_v4", "tokenizer.json"))

class Domain:
    def __init__(self, name, cap_chars):
        self.name = name
        self.cap = cap_chars
        self.chars = 0
        self.chunks = []
        self.buf = []

    def add(self, text):
        if self.chars >= self.cap or len(text) < 30:
            return
        self.buf.append(text)
        self.chars += len(text)
        if len(self.buf) >= 2000:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        encs = tok.encode_batch(self.buf)
        ids = np.concatenate([np.array(e.ids, dtype=np.uint16) for e in encs]) if encs else np.array([], dtype=np.uint16)
        self.chunks.append(ids)
        self.buf = []
        print(self.name, "chars", self.chars, "tokens so far", int(sum(len(c) for c in self.chunks)), flush=True)

    def finish(self):
        self.flush()
        ids = np.concatenate(self.chunks) if self.chunks else np.array([], dtype=np.uint16)
        return ids

def feed_jsonl(dom, path, key="text"):
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        for line in f:
            if dom.chars >= dom.cap:
                break
            try:
                dom.add(json.loads(line)[key])
            except Exception:
                continue

def feed_parquet_text(dom, files, col="text", max_files=None):
    files = list(files)
    rng.shuffle(files)
    if max_files:
        files = files[:max_files]
    for fp in files:
        if dom.chars >= dom.cap:
            break
        try:
            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=1000, columns=[col]):
                for row in batch.to_pylist():
                    dom.add(row[col] or "")
                    if dom.chars >= dom.cap:
                        break
        except Exception as e:
            print("skip", fp, type(e).__name__, flush=True)
            continue

def main():
    # ---------- NOVEL cap 2.6B chars ----------
    novel = Domain("novel", 2_600_000_000)
    for p in ["~/ft-v5/stage2c/stage2c_dedup.jsonl", "~/ft-v5/stage2c/ryoko.jsonl",
              "~/ft-v5/stage2c/kakuyomu.jsonl", "~/ft-v5/stage2c/hameln.jsonl",
              "~/ft-v5/stage2c/pixiv.jsonl", "~/ft-v5/mix/aozora.jsonl"]:
        feed_jsonl(novel, p)
        print("novel after", p, novel.chars, flush=True)
    feed_parquet_text(novel, glob.glob(os.path.join(NAS, "OmniAICreator__Japanese-Novels-23M", "*", "*.parquet")))
    print("novel after novels23m", novel.chars, flush=True)
    feed_jsonl_files = sorted(glob.glob(os.path.join(NAS, "botp__RyokoAI_Syosetu711K", "*.jsonl")))
    for fp in feed_jsonl_files:
        if novel.chars >= novel.cap:
            break
        feed_jsonl(novel, fp)
    print("novel final chars", novel.chars, flush=True)
    novel_ids = novel.finish()

    # ---------- KNOWLEDGE cap 1.15B chars ----------
    know = Domain("knowledge", 1_150_000_000)
    for p in ["~/ft-v5/mix/nas/wikipedia.jsonl", "~/ft-v5/mix/nas/kokkai.jsonl",
              "~/ft-v5/mix/nas/fineweb.jsonl", "~/ft-v5/mix/nas/japanese_pd.jsonl",
              "~/ft-v5/mix/nas/llmjp.jsonl"]:
        feed_jsonl(know, p)
    print("knowledge after local", know.chars, flush=True)
    feed_parquet_text(know, glob.glob(os.path.join(NAS, "hotchpotch__fineweb-2-edu-japanese", "sample_10BT", "*.parquet")))
    print("knowledge after fineweb-edu", know.chars, flush=True)
    feed_parquet_text(know, glob.glob(os.path.join(NAS, "OmniAICreator__Japanese-Wikipedia-202506", "data", "*.parquet")))
    print("knowledge final chars", know.chars, flush=True)
    know_ids = know.finish()

    # ---------- DIALOGUE cap 1.05B chars ----------
    dia = Domain("dialogue", 1_050_000_000)
    feed_jsonl(dia, "~/ft-v5/mix/nas/dialogue.jsonl")
    p = os.path.join(NAS, "OmniAICreator__Japanese-Roleplay-Dialogues", "Japanese-Roleplay-Dialogues-Filtered.jsonl")
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                parts = [d.get("first_post", "")] + [x.get("post_content", "") for x in d.get("posts", [])]
                dia.add("\n".join(x for x in parts if x))
            except Exception:
                continue
    print("dialogue after omni", dia.chars, flush=True)
    for name in ["Aratako__Synthetic-Japanese-Roleplay-SFW-DeepSeek-V3-0324-20k",
                 "Aratako__Synthetic-Japanese-Roleplay-SFW-DeepSeek-R1-0528-10k"]:
        for fp in sorted(glob.glob(os.path.join(NAS, name, "data", "*.parquet"))):
            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=1000, columns=["conversations"]):
                for row in batch.to_pylist():
                    dia.add("\n".join(c["content"] for c in row["conversations"] if c.get("content")))
    print("dialogue after aratako", dia.chars, flush=True)
    # multiturn from aozora
    fp = os.path.join(NAS, "kanhatakeyama__multiturn-conv-from-aozora-bunko", "data", "train-00000-of-00001.parquet")
    pf = pq.ParquetFile(fp)
    for batch in pf.iter_batches(batch_size=1000, columns=["messages"]):
        for row in batch.to_pylist():
            turns = [m["content"] for m in row["messages"] if m.get("role") != "system" and m.get("content")]
            dia.add("\n".join(turns))
    print("dialogue after multiturn", dia.chars, flush=True)
    # open2ch livejupiter up to remaining cap
    for fp in sorted(glob.glob(os.path.join(NAS, "p1atdev__open2ch", "all-corpus-cleaned", "*.parquet"))):
        if dia.chars >= dia.cap:
            break
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=2000, columns=["dialogue", "board"]):
            for row in batch.to_pylist():
                if row["board"] != "livejupiter":
                    continue
                dia.add("\n".join(row["dialogue"]["content"]))
            if dia.chars >= dia.cap:
                break
    print("dialogue final chars", dia.chars, flush=True)
    dia_ids = dia.finish()

    total = np.concatenate([novel_ids, know_ids, dia_ids])
    total.tofile(os.path.join(OUT, "train.bin"))
    old = json.load(open(os.path.join(WORK, "data_v4", "stats.json")))
    stats = {
        "novel": {"tokens": int(len(novel_ids)), "chars": novel.chars, "val_tokens": old["novel"]["val_tokens"], "val_bytes_per_token": old["novel"]["val_bytes_per_token"]},
        "knowledge": {"tokens": int(len(know_ids)), "chars": know.chars, "val_tokens": old["knowledge"]["val_tokens"], "val_bytes_per_token": old["knowledge"]["val_bytes_per_token"]},
        "dialogue": {"tokens": int(len(dia_ids)), "chars": dia.chars, "val_tokens": old["dialogue"]["val_tokens"], "val_bytes_per_token": old["dialogue"]["val_bytes_per_token"]},
        "total_tokens": int(len(total)),
    }
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1), flush=True)

if __name__ == "__main__":
    main()
