import json, os, re, time
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

OUT = os.path.expanduser("~/pixel-bench/jtok_v4")
os.makedirs(OUT, exist_ok=True)
CORPUS = os.path.expanduser("~/pixel-bench/jtok_v4_corpus.txt")
FILES = [
    os.path.expanduser("~/ft-v5/stage2c/stage2c_dedup.jsonl"),
    os.path.expanduser("~/ft-v5/mix/aozora.jsonl"),
    os.path.expanduser("~/ft-v5/stage2c/ryoko.jsonl"),
    os.path.expanduser("~/ft-v5/stage2c/hameln.jsonl"),
    os.path.expanduser("~/ft-v5/stage2c/pixiv.jsonl"),
]
CHAR_CAP = 50_000_000
SPLIT_RE = re.compile(r"(?<=[。！？\n])")

def build_corpus():
    if os.path.exists(CORPUS):
        print("corpus exists, reuse", flush=True)
        return
    total = 0
    nseg = 0
    with open(CORPUS, "w", encoding="utf-8") as out:
        for path in FILES:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        text = json.loads(line)["text"]
                    except Exception:
                        continue
                    for seg in SPLIT_RE.split(text):
                        seg = seg.strip()
                        if not seg:
                            continue
                        if len(seg) > 120:
                            seg = seg[:120]
                        out.write(seg + "\n")
                        total += len(seg)
                        nseg += 1
                    if total >= CHAR_CAP:
                        break
            print("file done", path, "chars", total, "segs", nseg, flush=True)
            if total >= CHAR_CAP:
                break
    print(f"corpus built: {nseg} segments, {total} chars", flush=True)

def main():
    t0 = time.time()
    build_corpus()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=32768,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>"],
        show_progress=True,
    )
    tok.train([CORPUS], trainer=trainer)
    path = os.path.join(OUT, "tokenizer.json")
    tok.save(path)
    print("saved", path, "vocab", tok.get_vocab_size(), "train_s", round(time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
