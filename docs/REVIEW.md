# Pixel-LLM 2件の静的レビューと V100 学習最適化計画

## 最終判定（5行以内）

- V100 32GBでの最適化は可能だが、公開物だけでは Negix の「17.83B tokens / 4.5h / 約1.15M tok/s」を厳密再現できない。
- 速度 claim を検証する正しいベースは Negix の `modeling_foveated_hyperpixel.py`、本家 Pixel は単純な trainer の参照実装にすぎない。
- 単独で最大のボトルネックは、V100で BF16 tensor core が使えないのに `torch_dtype=bfloat16` を前提にすることである。
- 次に重要なのは、FP16化後の activation/Norm のFP32コピー、SDPAが math fallback に落ちた場合のattentionメモリ、CE用fp32 logitsの巨大コピーである。
- `force_full_trunk=true` の公開 config のままでは、MoD capacity 0.5 は学習計算量を1FLOPも削減しない。

---

## 0. レビュー範囲と確認済み事実

- 確認したファイル:
  - `sources/negix-base/modeling_foveated_hyperpixel.py`（414行、全行）
  - `sources/negix-base/configuration_foveated_hyperpixel.py`
  - `sources/negix-base/config.json`, `README.md`, `tokenizer_config.json`
  - `sources/negix-minir1/` の同対応ファイル
  - `sources/pixel-original/pixel/modeling_pixel.py`, `trainer.py`, `data.py`, `encoding.py`
  - `sources/pixel-original/examples/train.py`
- `negix-base` と `negix-minir1` の `modeling_foveated_hyperpixel.py` / `configuration_foveated_hyperpixel.py` は SHA256 が同一だった。Mini-R1側にも学習手順はない。
- GPUもPyTorchもないレビュー環境のため実行検証はしていない。`compile()` による構文チェックは、上記Pythonファイル全てで通過した。
- Negixのパラメータ数を式ベースで静的に数えると **329,300,637** となり、READMEの **329.30M** と一致した。内訳はおおよそ以下である。

| 部分 | パラメータ数 | 割合 |
|---|---:|---:|
| trunk 10層（dense 4層 + MoD 6層） | 283,164,684 | 85.99% |
| encoder 2層 + decoder 2層 | 19,830,400 | 6.02% |
| lm_head | 10,485,760 | 3.18% |
| foveated memory系 | 4,609,921 | 1.40% |
| down/up projection | 7,864,320 | 2.39% |
| JEPA predictor | 2,359,296 | 0.72% |
| glyph embedding系 | 164,880 | 0.05% |
| その他 | 821,376 | 0.25% |

- READMEの数値そのままでは **17.83B / (4.5×3600s) = 1.1006M tok/s** であり、1.15M tok/sなら4.31時間である。約4.5時間と約1.15M tok/sは厳密には一致しない。

---

## 1. Negix Foveated-HyperPixel の詳細レビュー

### 1.1 forwardの形と実効シーケンス長

`FoveatedHyperPixelForCausalLM.forward()` の流れは以下である。

1. 入力 `input_ids [B,L]` を最大 `max_seq_len - group_size` に切り詰める。公開configでは `1024-4=1020` tokenである（`modeling_foveated_hyperpixel.py:346-351`）。
2. `group_size=4` の倍数にpadし、`l_p=L/4` patchにする（同 `:353-356`）。`L=1020` なら `l_p=255`。
3. tokenレベルの encoder 2層（`d_enc=640`）に通し、`h_enc [B,L,640]` を `[B,l_p,4*640]` にreshapeしてtrunk `d=1536` へ射影する（`:358-361`）。
4. trunk 10層はpatch列長255で動く。MoD対象はindex `[1,2,4,5,7,8]` の6層である（`:282-286`）。
5. trunk出力を1patchずれでupsampleし、tokenレベル `h_enc` とskip結合する（`:380-382`）。これはcausal leakageを避ける意図としては合理的である。
6. decoder 2層の後、`lm_head`で `[B,L,16384]` logitsを作る（`:396-404`）。

重要な実装上のずれとして、`max_seq_len=1024` なのに学習で実際に使えるのは先頭1020 tokenだけである。1024 tokenでbatchを作ると最後4 tokenが毎回捨てられる。ベンチマークやdataloaderは少なくとも現行実装では **1020 token基準** にする必要がある。そもそも `max_ctx=max_seq_len` でもshape上は問題ないように見えるため、この `-group_size` が意図的なのかは未確認である。

また `attention_mask` はforward引数にある（`:336`）が、その後の本文で使われていない。固定長packingだけなら速度上は問題ないが、padding maskやdocument boundary maskを再現しようとしても現行コードでは効かない。

### 1.2 dtype: BF16前提はV100に最も不利

- `config.json:10` は `"torch_dtype": "bfloat16"`。
- README quickstartも CUDA利用時に `torch_dtype=torch.bfloat16` を選ぶ（`README.md:57`）。
- V100 sm_70にはFP16 tensor coreはあるがBF16 tensor coreはない。BF16のGEMMはtensor coreに乗らず、変換コストも乗るため、FP32並かそれ以下の実効速度になり得る。
- モデル自体には学習loopがないため、autocastの有無・optimizerのmaster weight・GradScalerの有無は全て未定である。公開configをそのまま `from_pretrained(..., torch_dtype=torch.bfloat16)` で読んで学習するのが最悪ケースである。
- V100では、モデル本体はFP32のまま、`torch.autocast(device_type="cuda", dtype=torch.float16)` + `GradScaler` を使うのが第一選択である。

外部仕様の根拠:

- NVIDIA V100 datasheet: FP32 15.7TFLOPS、tensor core FP16 125TFLOPS、HBM2 900GB/s。
  - https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet.pdf
- PyTorchのAMP自体はVoltaをサポートし、NVIDIAはVolta/Turingで最大約3倍と説明している。
  - https://developer.nvidia.com/automatic-mixed-precision

### 1.3 RMSNormとactivation dtypeの問題

`RMSNorm.forward()` は以下の実装である（`modeling_foveated_hyperpixel.py:69-71`）。

```python
var = x.float().pow(2).mean(dim=-1, keepdim=True)
return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight
```

問題は3つある。

1. `x.float()` が2回現れ、eager autogradでは大きなFP32中間テンソルを複数保持しやすい。
2. `self.weight` は通常FP32 master parameterなので、`(...).to(x.dtype) * self.weight` はPyTorchのtype promotionによりFP32输出になりやすい。FP16 autocastを入れても、residual streamやNorm出力がFP32に留まる可能性が高い。
3. token embedding側でも `tok_tbl = self.norm(...)`（`:167`）を通るため、最初の `h_enc` からFP32になりやすい。すると各blockの `x + fp16_linear_output` もFP32へpromoteされる。

これは「FP16 autocastにしたのにactivation帯域とメモリが半分にならない」典型パターンである。GEMM自体はFP16 tensor coreに乗っても、Norm・residual・skip・rope等のelementwise/memory trafficが残る。32GBの容量面でも効く。

### 1.4 attention実装とV100 backend

attentionは全て `F.scaled_dot_product_attention` である。

- 通常block: `TurboAttention.forward()`（`:128-134`）
- MoD block: `MoDBlock._attn()`（`:187-196`）
- memory cross attention: `MemoryCrossAttentionBlock.forward()`（`:252-258`）

shape上の条件は悪くない。

- trunk: `d_trunk=1536`, `trunk_heads=16` → `head_dim=96`（8の倍数）
- encoder/decoder: `enc_heads=max(1,640//64)=10` → `head_dim=64`
- dropoutは使っていない

V100で重要なのは、FlashAttention-2系はsm80+なので使えず、PyTorchの **memory-efficient attention** をFP16で確実に選ぶことである。PyTorch公式説明では、Flashはsm80+、memory-efficientはsm50+の広いGPU向けである。

- https://pytorch.org/blog/accelerated-pytorch-2/

現行コードはSDPA dispatcher任せである。通常はfp16の `is_causal=True` ならmemory-efficientが選ばれる見込みだが、もしmath backendに落ちると `[B,H,L,L]` attention行列を実体化する。特にencoder/decoderは `L=1020` なので、例えば `B=8,H=10` の1層でfp16 attention行列だけでも約166MBになる。これがforward/backwardで複数層・複数コピーになるため、V100では致命的である。

attention出力では毎回 `transpose(1,2).contiguous().view(...)` のcopyが入る（`:134`, `:196`, `:258`）。これ自体は標準的なTransformerでも見られるが、V100では無視できない帯域コストである。大きな構造変更よりも、まずcompile/レイアウト改善で削る対象である。

reshape/unfold系では、`h_enc.view(bsz,l_p,g*d_enc)`（`:361`）はencoder出力が連続していればzero-copyであり、token列をPythonでunfoldするような悪い形ではない。`up_proj(...).view(bsz,seq_len,d_enc)`（`:381`）も線形出力を並べ替えるだけである。問題になるのは、QKVのtranspose後layoutとattention後copy、およびMoD sparse時の `gather`/`scatter_add`（`:210-214`）である。後者は演算量自体は小さいが不規則アクセスなので、sparse化の理論增益をそのまま実速とみなしてはいけない。

### 1.5 Python loop、CPU sync、非連続アクセス

学習forwardにtoken/patch単位のPython loopはない。層を回す通常の `for blk in ...` だけである。

ただし `RotaryEmbedding.apply()` に以下がある（`:85`）。

```python
max_pos = int(pos_ids.max().item()) + 1
```

これは `pos_ids` が渡された時だけ実行される。`force_full_trunk=true` のdense経路では `pos_ids=None` なので発生しないが、真のTop-K MoD学習では6個のMoD層ごとにGPU→CPU syncが入る。topk/gatherの完了を待ち、kernel launchのoverlapを阻害する。しかもrope cacheは `max_patches=258` 程度に固定できるので、この `.item()` は設計上ほぼ不要である。

rope cacheとglyph bankはplain attribute（`_cos_cache`, `_sin_cache`, `_glyph_bank`）に動的代入される。これはeagerでは動くが、`torch.compile` ではgraph breakや再コンパイルの原因になりやすい。

### 1.6 MoD: 公開configのままでは計算量削減ゼロ

ここが最も重要な構造的食い違いである。

- `config.json:33` は `force_full_trunk=true`。
- `MoDBlock.forward()` の真のTop-K sparse学習は `self.training and (not self.force_full_trunk)` の時だけである（`:200-214`）。
- `force_full_trunk=true` なら常にdense経路 `:235-237` に行き、全patchでattentionとMLPを実行し、最後にrouterのsigmoidを掛けるだけである。
- したがって **`mod_capacity=0.5` は公開configの学習では一切使われず、計算量もVRAMも削減しない**。

READMEは「Pretraining uses true Top-50% MoD sparse routing」（`README.md:29-30`）と書くが、公開configはその逆である。実際にpretraining時は `force_full_trunk=false` にしていた可能性が高いが、そのtraining configがないため確証はない。

sparse経路の理論削減量も過大評価できない。6/10 trunk層でattention+MLPを約1/2にしても、encoder/decoder、down/up、lm_head、skip、lossはdenseのままである。静的な線形MAC見積もりでは、dense約114M MAC/tokenに対し、sparseで約93M MAC/token程度、つまり **最大でも約19%削減・理想倍率1.23x** である。READMEの「2.27x speedup」は100M H100 benchmarkの話であり、この329M公開configにそのまま適用できる数値ではない。

さらに、`force_full_trunk=false` でも評価時 `bsz>1` の経路はmask付きfull attentionとfull MLPを先に計算し、後からgateするだけである（`:228-234`）。真に計算を削るのは学習時Top-K経路と `bsz==1` 推論経路だけである。dense学習した場合 `aux_router` はaux lossで学習されず、後から `force_full_trunk=false` にしてもsparse推論routerは意味を持たない可能性がある。dense経路では `mod_aux_total` は実質ゼロである（`:235-237`, `:362-410`）。

### 1.7 JEPA auxiliary lossのコスト

JEPAは `:375-378` で、trunk出力 `z` の将来patchを予測する。

- predictorは `1536→768→1536` の小さめMLP。
- trunk長は255なのでtoken当たりに換算した追加計算は小さい。静的には線形MAC/tokenの1%未満である。
- したがって速度上の主犯ではない。ただしloss設計とwallclock品質には影響するため、benchmarkではCE-only lossとtotal lossを分けて記録すべきである。

### 1.8 glyph CNN / token embeddingの実コスト

`LosslessPixelTokenEmbed.forward()`（`:162-168`）は、毎回以下を行う。

1. 257個のglyph画像 `[257,1,6,4]` にConv2dを適用
2. `token_byte_table [16384,16]` からbyte glyphをembedding lookup
3. `[16384,256]→[16384,640]` の全語彙embedding tableを再計算
4. 実際のtoken idをlookup

一見重いが、`seq=1020` の学習では相対的には小さい。`tok_proj` の固定コストは約2.684G MAC/forwardだが、B=8, L=1020ではモデル本体の線形計算に対して約0.3%程度にしかならない。B=1でも数%程度である。

Conv2dはkernel `(6,4)` が入力全体と同じサイズで、実質1位置だけの小さな全結合である。input channelも1なので、channels-lastにする意味はほぼない。ここにcudnn benchmarkやchannels-lastを入れても効果は誤差範囲だろう。`_build_glyph_bank()`（`:41-60`）には256語彙×ビット位置のPython loopがあるが、deviceごとの初回cache構築だけなので学習step全体では無視できる。

それでも固定 overhead ではあるため、最終段階では「batch内unique tokenだけtable計算」「同forward内で `past_tiles` 用と共有」「学習可能embeddingとして直接保持」等を検討できる。ただし優先度は低い。

速度とは別に重大な再現性問題がある。`token_byte_table` は `:157` で全要素256に初期化されるだけで、tokenizerのbyte列を埋めるコードがrepo内にない。外部checkpointにpersistent bufferとして保存されていればロード時に復元されるが、公開コードだけでscratch初期化すると全tokenが同じsentinel glyph列を持ち、token embeddingが区別できない。これは性能以前の学習成立性の問題である。

### 1.9 foveated memoryのコストと未確定性

foveated memoryは `past_tiles` が渡された時だけ有効である（`:384`）。

有効な場合、`_encode_coarse_tiles()`（`:325-331`）は以下を行う。

- `past_tiles [B,N_tiles,T_len]` をflattenして再度 `self.embed` に通す
- depthwise `Conv1d` + residual
- max/mean pooling、key投影
- `:389-394` でTop-K tile選択、gather、cross-attention

cross-attentionのmemory長は `:394` から概ね `l_m = N_tiles + (top_k_tiles + 1) × T_len` である。QKとAVで約 `2 × 1020 × l_m × 640` MAC/sample forwardになり、`l_m` が数百–数千なら無視できない。問題は、学習時の `N_tiles`, `T_len`, タイル作製間隔、leak検証方法、collatorが全て公開されていないことである。`N_tiles×T_len` によってはencoder trunkより高く付く可能性があり、1.15M tok/s claimの再現には不可欠な情報である。

また `mem_jepa_pred` は `__init__` で作られるがforwardで一度も使われない（`:300`）。dead parameterとしてoptimizer stateだけ消費する。`use_cache` も無視され、`past_key_values=None` が返る（`:339-340`, `:414`）が、これは学習速度より生成速度の問題である。

### 1.10 logits / cross entropyのメモリ

`logits` は `:398` で `.float()` され、`:402` でさらに `.contiguous()` される。

```python
logits = self.lm_head(...)[...].float()
shift_logits = logits[:, :-1, :].contiguous().float()
```

`[B,1020,16384]` fp32 logits1枚のサイズは以下である。

| batch | fp32 logits 1枚 | `.contiguous()` copyを含むforward peakの最低増分 |
|---:|---:|---:|
| 8 | 0.50 GiB | 約1.0 GiB |
| 16 | 1.00 GiB | 約2.0 GiB |
| 32 | 1.99 GiB | 約4.0 GiB |

これはbackward用gradientを含まない話である。loss計算を安定化するためにfp32 CEは妥当だが、fp16 logitsのままCEするか、fused/chunked linear-cross-entropyを入れない限り、batch sizeを大きく制約する。

### 1.11 32GBでのbatch sizingの起点

まずoptimizer込みの静的メモリ下限を押さえる。FP32 master parameter、FP32 gradient、AdamWのm/vの2状態だけで、

```text
329,300,637 params × 4 copies × 4 bytes = 4.91 GiB
```

である。ここにCUDA context、cuBLAS workspace、autocastで作られるFP16 weight copy、dataloader入力、activationが加わる。したがって32GBカードでもforward/backwardに使えるのは実質24–25GiB程度と見ておくべきで、activation推定だけから大きなbatchを約束することはできない。

現実的な手順は以下である。

1. 形状確認はB=1または2で行う。
2. throughput用に `L=1020` のまま **B=8, 16, 24, 32** を順に試す。
3. OOMの直前で `max_memory_allocated` ではなく `max_memory_reserved` も記録し、少なくとも2GiB程度の余裕を残す。
4. B=16で既に厳しい場合、まずCE/logitsとRMSNormのメモリ最適化を行う。最初からgradient checkpointingで誤魔化さない。
5. checkpointingなしでB=8未満に落ちる場合だけ、trunk selective checkpointingを検討する。
6. `max_ctx` を1024へ修正する場合も、1020との差は0.4%なので速度より正しさの問題として扱い、別途memory sweepし直す。

なお、比較用vanilla-Turboは10層全てがtoken長1020で動くため、Negixよりactivationメモリが大きい。共通batchはNegix単独の最大batchではなく、**両モデルがcheckpointingなしで動く最大値**に合わせる必要がある。

---

## 2. 本家 Pixel repo のレビュー

### 2.1 toy実験としてはV100で問題なく動く

本家 `PixelForCausalLM` は普通の小さいcausal Transformerである。per-token Python loopは学習時になく、`nn.MultiheadAttention` を使う。118K parameterの実験や、examples defaultの約11.34M parameterならV100で特別な問題はない。むしろCPUでも動く規模である。

主な構造:

- input `[B,T,3]` を `Linear(3,h)` に入れる（`modeling_pixel.py:25`, `:32`）
- `nn.MultiheadAttention` + MLPのblock（`:15-21`）
- RGB 3チャンネルそれぞれに独立した `Linear(h,256)` head（`:27`, `:35`）
- UTF-8 byteを3個ずつRGBにpackする（`encoding.py:4-6`）

### 2.2 50–300Mへスケールする時の具体的問題

1. **V100でAMPが自動的に有効にならない**
   - `examples/train.py:6` は `bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported()`。
   - V100では `is_bf16_supported()` がFalseなので、`bf16=False` になり、`fp16=True` も指定されていない。結果としてFP32学習になる。
   - ここは明示的に `fp16=torch.cuda.is_available()` に変える必要がある。

2. **attention maskが余分**
   - `modeling_pixel.py:33` で毎回 `[T,T]` bool maskを作り、`nn.MultiheadAttention(..., attn_mask=mask, need_weights=False)` に渡す。
   - PyTorch 2.6系では `need_weights=False` の内部経路は最終的にSDPAを呼ぶが、bool maskはadditive float maskへ変換され、効率的な `is_causal=True` より余分なメモリと分岐が入る。
   - スケール時は自前のQKV projection + `F.scaled_dot_product_attention(..., is_causal=True)` に書き換えるべきである。

3. **channel headが3つに分裂**
   - `:27` で3個の `Linear(h,256)`、`:35` で `torch.stack` している。
   - `Linear(h,768)` 1個にして `[B,T,3,256]` にviewする方が、GEMM統合・kernel数・copyの点で良い。

4. **Datasetが玩具用**
   - `data.py:10-12` は全文をメモリに読み、`uint8` tensor化する。
   - `data.py:15-18` は非overlap blockを切るだけで、末尾はデータをwrapして埋める。大規模学習ではdocument boundaryやshard/memmapが必要である。
   - `trainer.py:14` の `training_args()` は `num_workers`、prefetch、fused optimizer、warmup、grad clip等を指定していない。

5. **gradient checkpointing未対応**
   - 50–300Mでは32GBに収めるため、必要に応じてblock単位checkpointingが要る。現行クラスには明示的なcheckpointing対応がない。

パラメータ規模の目安は、`intermediate_size=4h`, `max_position_embeddings=1024` なら、おおよそ `h=1024,L=12` で153.0M、`h=1024,L=20` で253.8M、`h=1536,L=10` で286.1Mである。model自体は普通のTransformerなのでV100で学習不能ではないが、上記AMP/SDPA/data pipelineを直さないとFP32かつ非効率なままである。

結論として、本家Pixelは「V100で学習できるか」という問いにはYesだが、Negixの速度 claim を検証するベースではない。trainer構造の参照にはなる。

---

## 3. ボトルネック一覧（証拠付き）

| 優先 | ボトルネック | 証拠 | V100での影響 |
|---:|---|---|---|
| 1 | BF16前提 | `config.json:10`, README quickstart | FP16 tensor core 125TFLOPSを使えず、GEMMが大きく減速 |
| 2 | FP32 residual/Norm中間テンソル | `RMSNorm.forward()` `:69-71` | activation帯域と保存メモリが増え、AMP効果を削る |
| 3 | SDPAがmath fallbackに落ちる可能性 | SDPA使用 `:133`, `:193`, `:257` | `[B,H,L,L]` 実体化。特にL=1020のenc/decでメモリ・帯域が爆発 |
| 4 | fp32 logits + contiguous copy | `:398`, `:402` | B32でforward peakだけで約4GiB級。batch上限を直撃 |
| 5 | `force_full_trunk=true` | `config.json:33`, MoD `:200`, dense `:235-237` | MoDの計算削減がゼロ。sparse claimとの不一致 |
| 6 | sparse時のCPU sync | rope `:85` | Top-K MoDで毎層sync。kernel overlapとcompileを阻害 |
| 7 | foveated memoryの入力仕様不明 | `:325-331`, `:384-394` | tile数しだいで追加コストが支配的になり得るが計算不能 |
| 8 | attention outputの contiguous copy | `:134`, `:196`, `:258` | GEMM以外の帯域コストを増やす |
| 9 | glyph table再計算 | `:163-168` | 学習seq1020では小さいが固定 overhead。生成やmemory使用時に効く |
| 10 | 学習loop欠如 | repoにtrainerなし | LR/batch/data/token数/countingが不明でclaim再現不能 |

---

## 4. Negix向け V100最適化計画（期待効果順）

以下の「期待効果」は実行測定ではなく、shape・FLOP・V100仕様からの静的見積もりである。必ず1項目ずつA/B計測する。

| # | 変更対象と具体策 | V100で効く理由 | 期待効果 | リスク / 正しさ確認 |
|---:|---|---|---|---|
| 1 | **新training loopでFP16 AMP化**。モデルはFP32のまま、`autocast(dtype=torch.float16)` + `GradScaler`。`torch_dtype=bfloat16`でloadしない。 | V100のtensor coreはFP16専用。BF16はtensor coreに乗らない。 | FP32/BF16 eager比 **2.5–5x**（状況によりそれ以上） | overflow/underflow。最初100stepで`loss finite`、`scale`推移、overflow率を記録。FP32との1step loss差を確認。 |
| 2 | **`RMSNorm.forward()`（`:69-71`）を書き直す**。`x.float()`を1回にし、weightを入力dtypeへcastして返す。可能ならcompileまたはsm70対応fused RMSNormにする。併せてAMP時は `h_enc` をfp16へ明示castする方案を検証。 | FP32中間とresidualの帯域/保存メモリを削る。Normはenc/dec/trunkに多数ある。 | **5–20%**、メモリは大幅削減の可能性 | 数値が変わる。FP32 eagerとのlogits最大誤差、100stepのloss curve、GradScalerのoverflow頻度を比較。 |
| 3 | **SDPA backendを明示確認/固定**。fp16入力で、まず `EFFICIENT_ATTENTION` だけを許可して全attentionが通るか確認し、その後必要な経路だけMATH fallbackを許す。mathになった場合は原因を `can_use_efficient_attention(..., debug=True)` とprofilerで特定。 | V100ではFlash不可。memory-efficientが効かないとattention行列を実体化。 | dispatcherが既に最適なら0%。mathからの改善なら **1.3–2.5x** | bool mask経路はfallbackしやすい。forward/backwardで `mem_efficient_attention` kernelが出ることを確認。出力差分を測る。 |
| 4 | **batch/sequenceを1020基準で決める**。まずB=8→16→24→32を sweep。global batchはgradient accumulationで揃える。1024入力で捨てないよう現行は1020にするか、意図を確認して `max_ctx` を修正する。 | GEMMのM维度とGPU占有率が上がり、固定kernel overheadを amortizeできる。 | 小batch比 **1.1–1.6x** | OOM。`max_memory_allocated` と `max_memory_reserved` を記録。token countingを入力1020基準に統一。 |
| 5 | **CE/logitsのメモリ削減**（`:398-404`）。第1段はfp16 logitsでのCEを検証。本格案はchunked/fused linear+CEか、少なくとも不要な `.contiguous()` copyを消す実装。sm80前提Triton kernelは使わずpure PyTorch fallbackを用意。 | fp32 logitsとcopyがB32で約4GiB級。消せばbatchを増やせる。 | 速度 **3–10%**、メモリ **数GiB**、batch増加でさらに効く | CE精度と勾配安定性。fp32 CEを正解としてloss/grad normを比較。 |
| 6 | **真のMoDを使うか決める**。claim再現なら学習時だけ `force_full_trunk=False`。ただしdense公開configとの差を分けて測る。 | sparseなら6 trunk層のpatch計算が半分になる。 | 理論最大 **約1.23x**、実効 **5–18%** | アーキテクチャ/収束が変わる。`aux_router`のaux lossが下がるか、routing率、val CEを確認。denseとの品質差を必ず測る。 |
| 7 | **rope `.item()`除去とcache buffer化**（`:83-103`）。`max_patches`分のcos/sinを事前確保し、`pos_ids.max().item()`を消す。 | sparse MoDのsync除去、compileのgraph break防止。 | sparse時 **1–5%**、compile成功率向上 | off-by-one。同じpos_idsでeager旧実装とbitwise近いq/kになるか確認。 |
| 8 | **`torch.compile`**。固定shapeで `dynamic=False`、まずdefault mode。PyTorch 2.6.0+cu124 / Triton 3.2系を優先。max-autotuneは後回し。 | RMSNorm/SwiGLU/rope/residualのfusionでelementwise kernelと中間メモリを削る。 | **5–15%**（効く場合） | Triton 3.3以降はsm70/75がbest effort/FMA化。graph break、再compile、数値差を確認。`torch.cuda.get_arch_list()`に`sm_70`があること。 |
| 9 | **fused optimizer**。`torch.optim.AdamW(..., fused=True)`。無ければ`foreach=True`。`zero_grad(set_to_none=True)`。 | 329M paramsでoptimizer kernelと小parameter更新のlaunch overheadが大きい。 | **2–8%** | torch version/device条件でfusedが無効。parameter updateの1step差分とNaNを確認。 |
| 10 | **gradient checkpointingは最初はOFF**。OOMならtrunkのみ selective checkpointingを検討。 | activationは減るがforward再計算で通常は遅くなる。V100ではB16程度までならOFFが速い可能性が高い。 | メモリ **40–70%削減**、速度は **15–30%悪化**し得る | 「batchを増やせる効果」が再計算コストを上回る時だけ採用。必ずtok/sで判断。 |
| 11 | **glyph embedding tableの最適化は最後**。同forward内cache、unique token計算、または直接embedding化。channels-lastは不要。 | 固定2.68G MAC/forwardだがseq1020学習では比率が小さい。 | 通常 **<1–2%** | lossless byte tableが変わらないことを語彙全件で確認。 |
| 12 | **foveated memory使用時だけ個別最適化**。tile key/embsを再利用、past tileの前処理をdataloader側へ移す。 | `N_tiles,T_len`しだいで支配的になり得る。 | 不明（数%～大幅） | tile仕様がないためまずon/offでtok/sとval CEを測る。leak検証が必要。 |

### torch.compileのsm70注意

- FlashAttention-2はsm70では使えないが、torch.compile自体は完全には否定されない。ただしTriton依存が問題である。
- PyTorch 2.6.0はLinux x86_64で `triton==3.2.0` を要求する。
  - https://pypi.org/project/torch/2.6.0/
- Triton側はPR #5066以降、pre-sm80のtensor core/dot対応が弱体化し、3.3以降はbest effortである。
  - https://github.com/triton-lang/triton/pull/5066
- したがってV100では、まず **PyTorch 2.6.0+cu124 / Triton 3.2** を基準環境にし、新しいtorchを使う場合は `torch.cuda.get_arch_list()` とTriton生成kernelの性能を必ず確認する。sm80+向け外部Triton kernelは最初から採用しない。

---

## 5. 理論FLOPと「1.15M tok/s」claimの静的妥当性

厳密な学習設定がないため近似だが、線形層中心の概算では以下である。

- Negix dense: 約114M MAC/token forward（attention込み概算）
- 真のTop-50% MoD: 約93M MAC/token forward
- 学習forward+backwardは概ねforwardの3倍のFLOPなので、
  - dense: 約684 MFLOP/token
  - sparse: 約556 MFLOP/token

B200 dense FP16/BF16 tensor peakを2.25PFLOPSとすると、1.10–1.15M tok/sは以下のようになる。B200の2.25PFLOPSはsparsityなしの公称値である（例: Lenovo HGX B200仕様 <https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu>）。

- dense換算で約750–790 TFLOPS → 約33–35% MFU
- sparse換算で約610–640 TFLOPS → 約27–28% MFU

B200で27–35% MFUは、公開コードだけの静的評価では **不可能とは言えない、むしろあり得る範囲** である。ただしこれはMoD sparse設定、foveated memoryの実コスト、batch/seq、compile/optimizerが全て不明なので、「claimの証明」にはならない。

V100のFP16 tensor peakは125TFLOPSなので、同じMFUが出せるなら単純なpeak比で:

- `1.10M × 125/2250 ≈ 61k tok/s`

となる。実際にはV100側のbackend制約を織り込んで、最適化後の現実目標は **45–90k tok/s** と見るのが妥当である。17.83B tokenなら約55–110時間。20k tok/s以下しか出ない場合は248時間級になり、実用性が大きく落ちる。

---

## 6. V100で実行する最小ベンチマーク protocol

目的は「B200の絶対速度をV100で直接再現する」ことではなく、(a) Negixアーキテクチャが同パラメータvanilla Transformerより高速か、(b) peak比でB200 claimが矛盾しないか、を確認する。

### 6.1 比較対象

1. **Negix dense-core**
   - 公開config。ただし `past_tiles=None` でfoveated memoryはoff相当。
   - `force_full_trunk=true`。
2. **Negix sparse-MoD**
   - 同じモデルだが学習時のみ `force_full_trunk=false`。
   - READMEが主張するpretrainingモードに近い。
3. **Vanilla-Turbo matched**
   - Negixと同じ `RMSNorm`/`TurboBlock`/RoPE/SwiGLUを使うfull-token Transformer。
   - `d=1536, n_layer=10, n_head=16, vocab=16384`、untied input embedding + lm head。
   - パラメータはfinal norm込みで約333.48M。Negix 329.30Mに対し +1.27%。
   - 実装差を減らすため、Negixと同じSDPA・AMP・optimizer・batch・token列を使う。
   - loss-vs-wallclockでは両モデルに同じ明示初期化（例: Linear/Embeddingをstd=0.02の正規分布）を適用する。Negixの `_init_weights` がpassのままだとPyTorch default initializationになり、vanilla側のEmbedding defaultとも不整合なためである。ただしこの初期化は作者の元実験と一致するとは限らない。

### 6.2 共通条件

- PyTorch 2.6.0+cu124 / Triton 3.2を第1候補。`torch.cuda.get_arch_list()` に `sm_70` があることを記録。
- modelはFP32、forward/lossのみ `autocast(fp16)`、`GradScaler`。
- gradient checkpointing off。
- `torch.backends.cudnn.benchmark=True`。
- input長は現行Negixに合わせて **1020**。vanillaも1020。
- throughput用には固定seedのuniform random tokenをGPU上に事前生成し、全モデルで同一 `input_ids/labels` をcloneして使う。これはGPU kernel能力を分離するためである。data pipeline込みの性能は別途、pretokenized memmapから供給した時の `data_wait_sec/step` として記録し、GPU-only数値と混ぜない。
- batchはまず両方がcheckpointingなしで動く最大共通サイズ。目安はB=8から始め、B=16/24/32を試す。
- `past_tiles=None` をcore結果とする。memory仕様が分かった後に別途onを測る。

### 6.3 throughput測定（forward+backward）

- 全条件で **15 step warmup** を行う。compileする場合はcompileを最初の数stepで完了させ、さらに15 step warmupしてから測る。
- 測定は **50 step**（最低でも20 step）。中央値と平均を両方記録。
- 各step:
  1. `optimizer.zero_grad(set_to_none=True)`
  2. CUDA event開始
  3. autocast forward
  4. `scaler.scale(loss).backward()`
  5. CUDA event終了
- optimizer stepを含めない `fb_tok/s` を主指標にする。
- 別途、同じ50stepで `scaler.step()`/`scaler.update()` まで含む `full_step_tok/s` も記録する。
- token/sは `B×1020×steps / elapsed` とし、target token基準 `B×1019×steps / elapsed` も併記する。
- `torch.cuda.reset_peak_memory_stats()` 後の `max_memory_allocated`/`max_memory_reserved`、overflow回数、最終scaleを記録。
- profilerで以下を確認:
  - SDPAが `mem_efficient_attention` 系kernelになっているか
  - GEMMがfp16 tensor core系になっているか
  - CPU gap / CUDA kernel gapが大きいか
  - compile時のgraph break再実行がないか

最低限残す列は以下に統一する。

| metric | 定義 |
|---|---|
| `fb_tok_s` | forward+backwardのみの入力token/s（50step平均と中央値） |
| `full_step_tok_s` | optimizer step込みの入力token/s |
| `ms_step_p50` | full stepの中央値ミリ秒 |
| `mem_alloc_gib` / `mem_reserved_gib` | peak allocated / reserved |
| `ce_loss` | 補助lossを除くnext-token CE |
| `val_bpb` | byte正規化validation bits/byte |
| `overflow_steps` | GradScalerがskip/overflowしたstep数 |
| `est_mfu` | 静的FLOP/tokenから逆算したMFU |
| `sdpa_backend` | profiler上の実backend |
| `data_wait_s` | dataloader待ち時間（GPU-only測定では0） |

### 6.4 loss-vs-wallclock

- throughput用random tokenとは別に、自然文テキストを使う。
- 同一corpusから一度だけ16k vocab tokenizerを作り、両モデルで共有する。Negix公式tokenizerが利用できるならそれを使う。
- 目安データ量: train 4M tokens、validation 0.5M tokens。少なくともtrainは200step分必要。
- 200 optimizer steps、batchはthroughput測定と同じ。validationは25stepごと、固定128–256系列。
- lossは補助loss込みtotalではなく、**next-token CEのみ**を両モデルで記録する。Negix側はJEPA/MoD auxを別列に記録。
- BPBは `sum(CE nats) / (ln(2) × sum(UTF-8 bytes))` で計算する。token数ではなくbyte正規化する。
- wallclockは学習step時間を主、validation時間を別に記録する。
- optimizerは両者共通（例: AdamW, 同LR schedule, clip）。ただしLRがアーキテクチャで異常に不利になっていないか、時間が許せば2水準だけ確認する。

### 6.5 claimを支持/否定する判定

静的FLOP比から、vanilla-TurboはNegix denseの約2.8倍、sparseの約3.5倍の線形+attention計算を持つ。memory/kernel overheadを考えると、実測では以下を目安にする。

- **アーキテクチャ速度を支持**: dense Negixがvanillaの **1.8x以上**、sparseが **2.2x以上** の `fb_tok/s`。
- **実用性を支持**: 同じvalidation BPBに達するまでのwallclockが、Negixの方がvanillaより **30%以上短い**。
- **B200 claimと矛盾しない目安**: 最適化後V100で **55–70k tok/s** 前後が出れば、peak比18倍でB200 1.0–1.15M tok/sと整合する。
- **claimを疑う目安**: backendやbatchを最適化してもV100で **35k tok/s未満**、かつNegix対vanilla倍率が **1.1–1.3x** に留まるなら、公開実装ではU-Net/MoDの理論利得が出ていない。ただしB200側の高速kernelで改善する可能性があるため、V100だけでは絶対的な反証にはならない。

---

## 7. 1.15M tok/s再現を阻む未回答事項

1. **training loopがない**: optimizer、LR、 warmup、weight decay、grad clip、batch size、gradient accumulation、step数、token counting方法が不明。
2. **`token_byte_table`の作り方がない**: `:157` は全語彙をsentinel 256で初期化するだけである。checkpointにpersistent bufferとして入っていれば推論時は復元されるが、scratch pretrainingを再現するにはtokenizer byte列からこれを生成するコードが必要である。公開tokenizerも `tokenizer_config.json` だけで語彙モデルがない。
3. **pretraining時の `force_full_trunk` が矛盾**: READMEはTop-50% sparse、公開configはtrueでdense。
4. **foveated memoryのtraining入力がない**: `past_tiles` の `N_tiles`, `T_len`, 更新頻度、内容、leak検証、collatorがない。
5. **データ整形がない**: document packing、EOS/pad、mask、jpn_Jpanのfilter、dedup、validation splitが不明。`attention_mask`引数はforwardで使われていない。
6. **BPBの定義がぶれる**: README冒頭はVal BPB 0.9822、表ではWiki BPB 1.1675。validation corpusとbyte数え方が不明。
7. **初期化が空**: `_init_weights` はpass（`:307-308`）。checkpointを読むなら問題ないが、scratch学習ではPyTorch default initになり、元実験と同じか不明。
8. **B200側の最適化状況がない**: compileの有無、SDPA backend、batch/seq、fused optimizer、memory on/off、測定step数、power/clock、token数え方が不明。
9. **1.15Mと4.5hの算数が微妙にずれる**: 17.83B/4.5hは1.10M tok/sである。

---

## 8. 推奨する進め方

1. まずNegix core（`past_tiles=None`, dense）をFP16 AMPで動かし、B=8/16でmemory-efficient SDPAに乗ることを確認する。
2. RMSNorm/activation dtypeとCE memoryを直し、batchを上げる。ここまでがV100最適化の本丸である。
3. denseを安定 baselineにし、次に `force_full_trunk=false` のsparse MoDを別branchとして比較する。公開configのdenseを無断でsparse扱いしない。
4. vanilla-Turbo matched modelと同一データ・同一token数で50step throughputと200step loss-vs-wallclockを取る。
5. 最後にfoveated memory仕様を作者/付随資料から確定し、core速度との差を測る。ここが不明なまま1.15M tok/sの厳密な再現はできない。
