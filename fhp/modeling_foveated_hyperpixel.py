"""PyTorch Foveated-HyperPixel Causal LM compatible with Hugging Face AutoModelForCausalLM."""
from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_foveated_hyperpixel import FoveatedHyperPixelConfig

_ASCII_3X5 = {
    32: (0, 0, 0, 0, 0), 33: (2, 2, 2, 0, 2), 34: (5, 5, 0, 0, 0), 35: (5, 7, 5, 7, 5),
    36: (2, 7, 6, 3, 2), 37: (5, 1, 2, 4, 5), 38: (2, 5, 2, 5, 3), 39: (2, 2, 0, 0, 0),
    40: (1, 2, 2, 2, 1), 41: (4, 2, 2, 2, 4), 42: (5, 2, 7, 2, 5), 43: (0, 2, 7, 2, 0),
    44: (0, 0, 0, 2, 4), 45: (0, 0, 7, 0, 0), 46: (0, 0, 0, 0, 2), 47: (1, 1, 2, 4, 4),
    48: (7, 5, 5, 5, 7), 49: (2, 6, 2, 2, 7), 50: (7, 1, 7, 4, 7), 51: (7, 1, 3, 1, 7),
    52: (5, 5, 7, 1, 1), 53: (7, 4, 7, 1, 7), 54: (7, 4, 7, 5, 7), 55: (7, 1, 1, 2, 2),
    56: (7, 5, 7, 5, 7), 57: (7, 5, 7, 1, 7), 58: (0, 2, 0, 2, 0), 59: (0, 2, 0, 2, 4),
    60: (1, 2, 4, 2, 1), 61: (0, 7, 0, 7, 0), 62: (4, 2, 1, 2, 4), 63: (7, 1, 2, 0, 2),
    64: (7, 5, 7, 4, 7), 65: (2, 5, 7, 5, 5), 66: (6, 5, 6, 5, 6), 67: (3, 4, 4, 4, 3),
    68: (6, 5, 5, 5, 6), 69: (7, 4, 6, 4, 7), 70: (7, 4, 6, 4, 4), 71: (3, 4, 5, 5, 3),
    72: (5, 5, 7, 5, 5), 73: (7, 2, 2, 2, 7), 74: (1, 1, 1, 5, 2), 75: (5, 5, 6, 5, 5),
    76: (4, 4, 4, 4, 7), 77: (5, 7, 5, 5, 5), 78: (6, 5, 5, 5, 5), 79: (2, 5, 5, 5, 2),
    80: (6, 5, 6, 4, 4), 81: (2, 5, 5, 7, 3), 82: (6, 5, 6, 5, 5), 83: (3, 4, 2, 1, 6),
    84: (7, 2, 2, 2, 2), 85: (5, 5, 5, 5, 7), 86: (5, 5, 5, 2, 2), 87: (5, 5, 5, 7, 5),
    88: (5, 5, 2, 5, 5), 89: (5, 5, 2, 2, 2), 90: (7, 1, 2, 4, 7), 91: (3, 2, 2, 2, 3),
    92: (4, 4, 2, 1, 1), 93: (6, 2, 2, 2, 6), 94: (2, 5, 0, 0, 0), 95: (0, 0, 0, 0, 7),
    96: (4, 2, 0, 0, 0), 97: (0, 3, 5, 5, 3), 98: (4, 4, 6, 5, 6), 99: (0, 3, 4, 4, 3),
    100: (1, 1, 3, 5, 3), 101: (0, 2, 5, 6, 3), 102: (1, 2, 7, 2, 2), 103: (0, 3, 5, 3, 6),
    104: (4, 4, 6, 5, 5), 105: (2, 0, 2, 2, 2), 106: (1, 0, 1, 5, 2), 107: (4, 5, 6, 5, 5),
    108: (6, 2, 2, 2, 3), 109: (0, 5, 7, 5, 5), 110: (0, 6, 5, 5, 5), 111: (0, 2, 5, 5, 2),
    112: (0, 6, 5, 6, 4), 113: (0, 3, 5, 3, 1), 114: (0, 3, 4, 4, 4), 115: (0, 3, 6, 1, 6),
    116: (2, 7, 2, 2, 1), 117: (0, 5, 5, 5, 3), 118: (0, 5, 5, 2, 2), 119: (0, 5, 5, 7, 5),
    120: (0, 5, 2, 5, 5), 121: (0, 5, 5, 3, 6), 122: (0, 7, 2, 4, 7), 123: (1, 2, 6, 2, 1),
    124: (2, 2, 2, 2, 2), 125: (4, 2, 3, 2, 4), 126: (0, 3, 6, 0, 0),
}


def _build_glyph_bank() -> torch.Tensor:
    bank = torch.zeros((256, 1, 6, 4), dtype=torch.float32)
    for b in range(256):
        if b in _ASCII_3X5:
            for r, mask in enumerate(_ASCII_3X5[b]):
                for c in range(3):
                    if (mask >> (2 - c)) & 1:
                        bank[b, 0, r, c] = 1.0
        else:
            bank[b, 0, 5, 0] = 1.0
            bank[b, 0, 5, 3] = 1.0
            hi, lo = (b >> 4) & 0xF, b & 0xF
            for c in range(4):
                hb, lb = float((hi >> (3 - c)) & 1), float((lo >> (3 - c)) & 1)
                bank[b, 0, 0, c] = hb
                bank[b, 0, 1, c] = 1.0 - hb
                bank[b, 0, 2, c] = lb
                bank[b, 0, 3, c] = 1.0 - lb
                bank[b, 0, 4, c] = float(((b >> c) ^ (b >> (c + 4))) & 1)
    return bank


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        self._cos_cache = None
        self._sin_cache = None

    def apply(self, q: torch.Tensor, k: torch.Tensor, pos_ids: Optional[torch.Tensor] = None):
        seq_len = q.shape[2]
        max_pos = int(pos_ids.max().item()) + 1 if (pos_ids is not None and pos_ids.numel() > 0) else seq_len
        if self._cos_cache is None or self._cos_cache.device != q.device or self._cos_cache.shape[0] < max_pos:
            need = max(self.max_seq_len, max_pos)
            inv_freq = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=q.device) / self.head_dim))
            freqs = torch.outer(torch.arange(need, dtype=torch.float32, device=q.device), inv_freq)
            self._cos_cache = freqs.cos()
            self._sin_cache = freqs.sin()
        if pos_ids is None:
            cos = self._cos_cache[:seq_len].view(1, 1, seq_len, -1).to(q.dtype)
            sin = self._sin_cache[:seq_len].view(1, 1, seq_len, -1).to(q.dtype)
        else:
            if pos_ids.ndim == 1:
                pos_ids = pos_ids.unsqueeze(0)
            cos = self._cos_cache[pos_ids].unsqueeze(1).to(q.dtype)
            sin = self._sin_cache[pos_ids].unsqueeze(1).to(q.dtype)
        def _rot(x):
            h = x.shape[-1] // 2
            return torch.cat((x[..., :h] * cos - x[..., h:] * sin, x[..., h:] * cos + x[..., :h] * sin), dim=-1)
        return _rot(q), _rot(k)


class TurboSwiGLU(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: float = 2.667):
        super().__init__()
        hidden = ((int(d_model * mlp_ratio) + 63) // 64) * 64
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(g) * v)


class TurboAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, is_causal: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_causal = is_causal
        self.wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        q, k, v = self.wqkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = self.rope.apply(q, k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        return self.wo(out.transpose(1, 2).contiguous().view(bsz, seq_len, d))


class TurboBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, is_causal: bool = True, mlp_ratio: float = 2.667):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = TurboAttention(d_model, n_heads, max_seq_len, is_causal=is_causal)
        self.norm2 = RMSNorm(d_model)
        self.mlp = TurboSwiGLU(d_model, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class LosslessPixelTokenEmbed(nn.Module):
    def __init__(self, vocab_size: int = 16384, width: int = 16, d_glyph: int = 16, d_model: int = 640):
        super().__init__()
        self.vocab_size = vocab_size
        self.width = width
        self.d_glyph = d_glyph
        self._glyph_bank = None
        self.register_buffer("token_byte_table", torch.full((vocab_size, width), 256, dtype=torch.int32), persistent=True)
        self.glyph_cnn = nn.Sequential(nn.Conv2d(1, d_glyph, kernel_size=(6, 4), bias=True), nn.GELU())
        self.tok_proj = nn.Linear(width * d_glyph, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self._glyph_bank is None or self._glyph_bank.device != token_ids.device:
            self._glyph_bank = torch.cat([_build_glyph_bank(), torch.zeros((1, 1, 6, 4))], dim=0).to(device=token_ids.device)
        g_tbl = self.glyph_cnn(self._glyph_bank.to(dtype=self.glyph_cnn[0].weight.dtype)).view(257, self.d_glyph)
        flat = F.embedding(self.token_byte_table.to(device=token_ids.device, dtype=torch.long), g_tbl).view(self.vocab_size, self.width * self.d_glyph)
        tok_tbl = self.norm(self.tok_proj(flat))
        return F.embedding(token_ids.long().clamp(0, self.vocab_size - 1), tok_tbl)


class MoDBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, capacity: float = 0.5, mlp_ratio: float = 2.667, force_full_trunk: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.capacity = capacity
        self.force_full_trunk = force_full_trunk
        self.norm1 = RMSNorm(d_model)
        self.wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)
        self.norm2 = RMSNorm(d_model)
        self.mlp = TurboSwiGLU(d_model, mlp_ratio=mlp_ratio)
        self.router = nn.Linear(d_model, 1, bias=True)
        self.aux_router = nn.Linear(d_model, 1, bias=True)

    def _attn(self, x: torch.Tensor, pos_ids: Optional[torch.Tensor] = None, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        q, k, v = self.wqkv(self.norm1(x)).view(bsz, seq_len, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = self.rope.apply(q, k, pos_ids=pos_ids)
        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        return self.wo(out.transpose(1, 2).contiguous().view(bsz, seq_len, d))

    def forward(self, x: torch.Tensor):
        bsz, seq_len, d = x.shape
        if self.training and (not self.force_full_trunk) and seq_len >= 4:
            r_logits = self.router(x).squeeze(-1)
            k = max(1, int(seq_len * self.capacity))
            top_vals, top_idx = torch.topk(r_logits, k, dim=1, sorted=False)
            top_idx, order = top_idx.sort(dim=1)
            top_vals = top_vals.gather(1, order)
            with torch.no_grad():
                in_topk = torch.zeros_like(r_logits).scatter_(1, top_idx, 1.0)
            aux_loss = F.binary_cross_entropy_with_logits(self.aux_router(x.detach()).squeeze(-1).float(), in_topk.float())
            idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, d)
            x_sel = x.gather(1, idx_exp)
            h_sel = x_sel + self._attn(x_sel, pos_ids=top_idx)
            delta = (h_sel - x_sel) + self.mlp(self.norm2(h_sel))
            w = torch.sigmoid(top_vals).unsqueeze(-1).to(x.dtype)
            return x.scatter_add(1, idx_exp, delta * w), aux_loss
        if (not self.force_full_trunk) and seq_len >= 4:
            selected = self.aux_router(x).squeeze(-1) > 0.0
            if bsz == 1:
                sel_idx = torch.nonzero(selected[0], as_tuple=False).squeeze(-1)
                if sel_idx.numel() == 0:
                    return x, x.new_zeros((), dtype=torch.float32)
                x_sel = x[:, sel_idx, :]
                h_sel = x_sel + self._attn(x_sel, pos_ids=sel_idx)
                delta = (h_sel - x_sel) + self.mlp(self.norm2(h_sel))
                w = torch.sigmoid(self.router(x_sel)).to(x.dtype)
                out = x.clone()
                out[:, sel_idx, :] = x_sel + delta * w
                return out, x.new_zeros((), dtype=torch.float32)
            tril = torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool).tril()
            eye = torch.eye(seq_len, device=x.device, dtype=torch.bool)
            attn_mask = tril.unsqueeze(0).unsqueeze(0) & (eye.unsqueeze(0).unsqueeze(0) | selected.unsqueeze(1).unsqueeze(2))
            h = x + self._attn(x, pos_ids=None, attn_mask=attn_mask)
            delta = (h - x) + self.mlp(self.norm2(h))
            gate = selected.unsqueeze(-1).to(x.dtype) * torch.sigmoid(self.router(x)).to(x.dtype)
            return x + gate * delta, x.new_zeros((), dtype=torch.float32)
        h = x + self._attn(x, pos_ids=None)
        delta = (h - x) + self.mlp(self.norm2(h))
        return x + torch.sigmoid(self.router(x)).to(x.dtype) * delta, x.new_zeros((), dtype=torch.float32)


class MemoryCrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wkv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        bsz, l_q, d = x.shape
        l_m = mem.shape[1]
        q = self.wq(self.q_norm(x)).view(bsz, l_q, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.wkv(self.kv_norm(mem)).view(bsz, l_m, 2, self.n_heads, self.head_dim).unbind(dim=2)
        out = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), is_causal=False)
        return x + torch.tanh(self.gate).to(x.dtype) * self.wo(out.transpose(1, 2).contiguous().view(bsz, l_q, d))


class FoveatedHyperPixelForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = FoveatedHyperPixelConfig
    main_input_name = "input_ids"
    all_tied_weights_keys = {}

    def __init__(self, config: FoveatedHyperPixelConfig):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.d_enc = config.d_enc
        self.d_trunk = config.d_trunk
        self.group_size = config.group_size
        self.use_foveated_memory = config.use_foveated_memory
        self.top_k_tiles = config.top_k_tiles

        enc_heads = max(1, config.d_enc // 64)
        max_patches = max(16, (config.max_seq_len + config.group_size - 1) // config.group_size + 2)
        self.embed = LosslessPixelTokenEmbed(config.vocab_size, config.byte_width, config.d_glyph, config.d_enc)
        self.enc_blocks = nn.ModuleList([TurboBlock(config.d_enc, enc_heads, config.max_seq_len, True) for _ in range(config.n_enc_layers)])
        self.down_proj = nn.Linear(config.group_size * config.d_enc, config.d_trunk, bias=False)
        self.down_norm = RMSNorm(config.d_trunk)
        self.mod_layer_set = set(config.mod_layers)
        self.trunk_blocks = nn.ModuleList([
            MoDBlock(config.d_trunk, config.trunk_heads, max_patches, capacity=config.mod_capacity, force_full_trunk=config.force_full_trunk) if i in self.mod_layer_set
            else TurboBlock(config.d_trunk, config.trunk_heads, max_patches, True)
            for i in range(config.n_trunk_layers)
        ])
        self.trunk_norm = RMSNorm(config.d_trunk)
        self.jepa_pred = nn.Sequential(
            nn.Linear(config.d_trunk, config.d_trunk // 2, bias=False),
            nn.SiLU(),
            nn.Linear(config.d_trunk // 2, config.d_trunk, bias=False),
        )
        self.bos_trunk = nn.Parameter(torch.randn(1, 1, config.d_trunk) * 0.02)
        self.up_proj = nn.Linear(config.d_trunk, config.group_size * config.d_enc, bias=False)
        self.skip_gate = nn.Linear(2 * config.d_enc, config.d_enc, bias=True)
        if config.use_foveated_memory:
            self.mem_scan_conv = nn.Conv1d(config.d_enc, config.d_enc, kernel_size=5, padding=2, groups=4)
            self.mem_key_proj = nn.Linear(config.d_enc * 2, config.d_enc, bias=False)
            self.mem_query_proj = nn.Linear(config.d_enc * 2, config.d_enc, bias=False)
            self.mem_jepa_pred = nn.Sequential(nn.Linear(config.d_enc, config.d_enc, bias=False), nn.SiLU(), nn.Linear(config.d_enc, config.d_enc, bias=False))
            self.mem_cross_attn = MemoryCrossAttentionBlock(config.d_enc, enc_heads)
        self.dec_blocks = nn.ModuleList([TurboBlock(config.d_enc, enc_heads, config.max_seq_len, True) for _ in range(config.n_dec_layers)])
        self.dec_norm = RMSNorm(config.d_enc)
        self.lm_head = nn.Linear(config.d_enc, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        pass

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(self, input_ids: torch.LongTensor, **kwargs):
        max_ctx = self.config.max_seq_len - self.group_size
        if input_ids.shape[1] > max_ctx:
            input_ids = input_ids[:, -max_ctx:]
        out = {"input_ids": input_ids}
        if "past_tiles" in kwargs and kwargs["past_tiles"] is not None:
            out["past_tiles"] = kwargs["past_tiles"]
        return out

    def _encode_coarse_tiles(self, past_tiles: torch.Tensor):
        bsz, n_t, t_len = past_tiles.shape
        embs = self.embed(past_tiles.reshape(bsz * n_t, t_len))
        feat = F.gelu(self.mem_scan_conv(embs.transpose(1, 2))).transpose(1, 2) + embs
        pooled = torch.cat([feat.max(dim=1).values, feat.mean(dim=1)], dim=-1)
        keys = F.normalize(self.mem_key_proj(pooled).float(), dim=-1).to(embs.dtype).view(bsz, n_t, self.d_enc)
        return keys, embs.view(bsz, n_t, t_len, self.d_enc), pooled.view(bsz, n_t, 2 * self.d_enc)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_tiles: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        past_key_values=None,
        use_cache: Optional[bool] = False,
        return_dict: Optional[bool] = True,
        **kwargs,
    ):
        bsz, orig_len = input_ids.shape
        g = self.group_size
        max_ctx = self.config.max_seq_len - g
        if orig_len > max_ctx:
            input_ids = input_ids[:, -max_ctx:]
            if labels is not None:
                labels = labels[:, -max_ctx:]
            orig_len = input_ids.shape[1]

        pad_len = (g - (orig_len % g)) % g
        x = F.pad(input_ids, (0, pad_len), value=0) if pad_len > 0 else input_ids
        seq_len = x.shape[1]
        l_p = seq_len // g

        h_enc = self.embed(x)
        for blk in self.enc_blocks:
            h_enc = blk(h_enc)
        z = self.down_norm(self.down_proj(h_enc.view(bsz, l_p, g * self.d_enc)))
        mod_aux_total = z.new_zeros((), dtype=torch.float32)
        n_mod = 0
        for idx, blk in enumerate(self.trunk_blocks):
            if idx in self.mod_layer_set:
                z, aux_l = blk(z)
                mod_aux_total = mod_aux_total + aux_l
                n_mod += 1
            else:
                z = blk(z)
        z = self.trunk_norm(z)

        jepa_loss = z.new_zeros((), dtype=torch.float32)
        lam_jepa = float(getattr(self.config, "lambda_jepa", 0.15))
        if self.training and labels is not None and lam_jepa > 0.0 and l_p > 2:
            pred_fut = self.jepa_pred(z[:, :-2])
            tgt_fut = F.layer_norm(z[:, 2:].detach().float(), (self.d_trunk,))
            jepa_loss = F.smooth_l1_loss(F.layer_norm(pred_fut.float(), (self.d_trunk,)), tgt_fut)

        bos = self.bos_trunk.expand(bsz, 1, -1).to(dtype=z.dtype)
        up = self.up_proj(torch.cat([bos, z[:, :-1]], dim=1)).view(bsz, seq_len, self.d_enc)
        h_dec = h_enc + torch.sigmoid(self.skip_gate(torch.cat([h_enc, up], dim=-1))) * up

        if self.use_foveated_memory and past_tiles is not None and past_tiles.shape[1] >= 2:
            tile_keys, tile_embs, tile_pooled = self._encode_coarse_tiles(past_tiles)
            q_vec = F.normalize(self.mem_query_proj(tile_pooled[:, -1]).float(), dim=-1).to(tile_keys.dtype)
            cand_keys = tile_keys[:, :-1]
            k_zoom = min(self.top_k_tiles, cand_keys.shape[1])
            top_vals, top_idx = torch.topk(torch.einsum("bnd,bd->bn", cand_keys.float(), q_vec.float()), k_zoom, dim=1, sorted=False)
            zoom_w = torch.sigmoid(top_vals * 4.0).to(tile_embs.dtype).unsqueeze(-1).unsqueeze(-1)
            t_len = tile_embs.shape[2]
            g_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, t_len, self.d_enc)
            zoomed = (tile_embs[:, :-1].gather(1, g_idx) * zoom_w).reshape(bsz, k_zoom * t_len, self.d_enc)
            h_dec = self.mem_cross_attn(h_dec, torch.cat([tile_keys, zoomed, tile_embs[:, -1]], dim=1))

        for blk in self.dec_blocks:
            h_dec = blk(h_dec)
        logits = self.lm_head(self.dec_norm(h_dec))[:, :orig_len, :].float()

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous().long()
            loss = F.cross_entropy(shift_logits.view(-1, self.vocab_size), shift_labels.view(-1), ignore_index=-100)
            if self.training:
                if lam_jepa > 0.0:
                    loss = loss + lam_jepa * jepa_loss
                lam_mod = float(getattr(self.config, "lambda_mod_aux", 0.01))
                if n_mod > 0 and lam_mod > 0.0:
                    loss = loss + lam_mod * (mod_aux_total / n_mod)

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=None)
