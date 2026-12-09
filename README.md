# pixel-v4

Glyph-compression language model experiments on a single Tesla V100.

This repository contains the full pipeline used to verify, adapt and train a
small (167M-parameter) variant of the **Foveated-HyperPixel** architecture —
a tokenizer-free-style model that embeds each BPE token as a fixed-width
sequence of bytes ("glyphs", group size 4), compresses the sequence with a
U-Net encoder, runs a Mixture-of-Depths trunk, and decodes back — together
with **jtok v4**, a custom Japanese BPE tokenizer (32,768 vocab) built for it.

> 日本語の要約: Negix の Foveated-HyperPixel-300 の主張検証と、同じ圧縮
> アーキテクチャを 167M サイズで自前データ・自前トークナイザ (jtok v4) で
> フルスクラッチ学習した実験一式。V100 1枚で 65–91k tok/s、4時間ラン
> (約9億トークン) で検証 BPB は小説 1.106 / 対話 1.148 / 知識 1.202。

## What is verified here

The upstream announcement claimed ~1.15M training tok/s on one B200 and
17.83B tokens in 4.5 hours. Our findings (full review: [docs/REVIEW.md](docs/REVIEW.md)):

- The claim does not reproduce from the public release: at announcement time
  the published code lacked the headline features (sparse MoD routing,
  foveated memory wiring, JEPA loss), and there is still no training code.
- The arithmetic is also slightly off: 17.83B tokens / 4.5 h = 1.10M tok/s,
  not 1.15M.
- Training from the public code alone is impossible without reconstructing
  `token_byte_table` (initialized to a sentinel and never filled). See
  `build_byte_table.py`.
- The architecture itself is sound and fast: a 156M configuration trains at
  **81k tok/s dense / 91k tok/s with sparse MoD** on a V100 (FP16), about
  4x the throughput of a vanilla Transformer of the same size on the same GPU.

## Results

All runs: scaled-down configuration (d_trunk 1024, 9 trunk layers,
156M params at 16k vocab / 167M at 32k vocab), seq 1020, batch 32, FP16
autocast on a Tesla V100 32GB.

| Run | Tokenizer | Data | Tokens | Val BPB |
|---|---|---|---|---|
| Smoke (1,500 steps) | Negix 16k | novels+ Aozora | 49M | 1.376 (novel) |
| Full (9,300 steps) | Negix 16k | same | 304M | 1.151 (novel) |
| 4 h run (27,500 steps) | **jtok v4 32k** | novels / knowledge / dialogue (42/24/33%) | 898M | **1.106 novel / 1.202 knowledge / 1.148 dialogue** |

Corpus recipes are in `prep_v4_full.py` (500M tokens) and `prep_v4_12h.py`
(2.36B unique tokens for a 12 h continuation run). Corpora themselves are not
distributed; the prep scripts document every source and mixture ratio.
Dialogue was deliberately raised from the ~3% typical of our earlier mixes
to 33% using open2ch (livejupiter), Japanese roleplay dialogues and
synthetic SFW roleplay data.

## jtok v4

ByteLevel BPE, 32,768 vocab (1 special token), trained on 50M characters of
Japanese novel text with sentence segmentation (unsegmented Japanese makes
the `tokenizers` BPE trainer explode in memory — peak 43 GB; the segmented
50M-char recipe peaks at ~12 GB).

- Fertility on held-out Aozora text: **1.861 chars/token**, vs 1.623 for the
  upstream 16k tokenizer (~13% fewer tokens).
- Trade-off at glyph width 16: 5.5% of tokens exceed 16 bytes (truncated) and
  1.4% of the vocab collides onto shared glyphs, vs 3.9% / 0.6% at 16k.
  The "lossless" property of glyph embedding is therefore approximate, and
  degrades as vocab grows.

Files: `tokenizer/jtok_v4_tokenizer.json`, trainer `train_jtok_v4.py`,
evaluation `eval_jtok_v4.py`.

## Layout

- `fhp/` — the Foveated-HyperPixel model implementation (upstream, see Attribution).
- `build_byte_table.py` — reconstructs `token_byte_table` for any ByteLevel BPE tokenizer.
- `bench_v100.py` — throughput benchmark (dense vs sparse MoD).
- `train_v4.py` — trainer for the 16k configuration.
- `train_v4b.py` — trainer for the 32k / jtok v4 configuration, with
  per-domain validation and `--init-from` for continuation runs.
- `eval_v4b.py` — per-domain BPB evaluation + sampling.
- `prep_v4.py`, `prep_v4_full.py`, `prep_v4_12h.py` — corpus builders.
- `docs/REVIEW.md` — static review of the upstream claims and the V100
  optimization plan (in Japanese).

Scripts read their working directory from `PIXEL_WORK` (default
`~/pixel-bench`) and the Hugging Face dataset mirror root from `J72_HF_ROOT`.
Data-prep scripts reference the author's local corpus layout (`~/ft-v5/...`)
and are published as the reproducible record of the mixtures used.

## Attribution

- Architecture and model code (`fhp/`): **Negix**, *Foveated-HyperPixel-300*
  ([HF: Negix/Foveated-HyperPixel-300M-Base](https://huggingface.co/Negix/Foveated-HyperPixel-300M-Base)),
  Apache-2.0. The configuration used here is scaled down (156M vs 329M) and
  all weights are trained from scratch; no upstream weights are included.
- Original pixel-packing idea: **Summer110622/Pixel** (MIT) —
  tokenizer-free byte→RGB-pixel Transformer experiments, whose own results
  are negative for RGB packing; this pipeline borrows only the
  token→glyph concept, in the form Negix published.

## License

Apache-2.0. See `LICENSE`. The `fhp/` directory is upstream Apache-2.0 code
by Negix, redistributed with this notice.
