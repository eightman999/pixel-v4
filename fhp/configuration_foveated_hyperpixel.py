"""Configuration for Foveated-HyperPixel (Pixel-U-Net + MoD + JEPA + Foveated Optical Memory)."""
from transformers import PretrainedConfig


class FoveatedHyperPixelConfig(PretrainedConfig):
    model_type = "foveated_hyperpixel"

    def __init__(
        self,
        vocab_size: int = 16384,
        byte_width: int = 16,
        d_glyph: int = 16,
        d_enc: int = 640,
        n_enc_layers: int = 2,
        n_dec_layers: int = 2,
        d_trunk: int = 1536,
        n_trunk_layers: int = 10,
        trunk_heads: int = 16,
        group_size: int = 4,
        mod_capacity: float = 0.5,
        mod_layers=(1, 2, 4, 5, 7, 8),
        max_seq_len: int = 1024,
        use_foveated_memory: bool = True,
        top_k_tiles: int = 2,
        force_full_trunk: bool = True,
        lambda_jepa: float = 0.15,
        lambda_mod_aux: float = 0.01,
        pad_token_id: int = 0,
        bos_token_id=None,
        eos_token_id=None,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.byte_width = byte_width
        self.d_glyph = d_glyph
        self.d_enc = d_enc
        self.n_enc_layers = n_enc_layers
        self.n_dec_layers = n_dec_layers
        self.d_trunk = d_trunk
        self.n_trunk_layers = n_trunk_layers
        self.trunk_heads = trunk_heads
        self.group_size = group_size
        self.mod_capacity = mod_capacity
        self.mod_layers = list(mod_layers)
        self.max_seq_len = max_seq_len
        self.use_foveated_memory = use_foveated_memory
        self.top_k_tiles = top_k_tiles
        self.force_full_trunk = force_full_trunk
        self.lambda_jepa = lambda_jepa
        self.lambda_mod_aux = lambda_mod_aux
