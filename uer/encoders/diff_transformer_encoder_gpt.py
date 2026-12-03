import torch
import torch.nn as nn
from uer.layers.layer_norm import LayerNorm, T5LayerNorm
from uer.layers.position_ffn import PositionwiseFeedForward, GatedFeedForward
from uer.encoders.multihead_diffattn import MultiheadDiffAttn

# Rotary embedding helper for MultiheadDiffAttn
def get_rotary_embedding(seq_len, head_dim, device, base: int = 10000):
    """Return (cos, sin) each with shape [seq_len, head_dim // 2] for interleaved RoPE."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)  # [seq_len, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


class DiffTransformerLayer(nn.Module):
    """Transformer-like layer using MultiheadDiffAttn instead of standard attention."""
    def __init__(self, args, layer_index: int):
        super().__init__()
        self.layernorm_positioning = args.layernorm_positioning

        # Attention using differential attention
        self.self_attn = MultiheadDiffAttn(
            embed_dim=args.hidden_size,
            depth=layer_index,  # used for lambda init schedule inside attention
            num_heads=args.heads_num,
            num_kv_heads=None,
            noise_gate=getattr(args, 'diff_noise_gate', False),
            entropy_threshold=getattr(args, 'diff_entropy_threshold', 0.9),
            entropy_beta=getattr(args, 'diff_entropy_beta', 8.0),
            local_band_strength=getattr(args, 'diff_local_band_strength', 0.0),
            local_band_width=getattr(args, 'diff_local_band_width', 3.0),
            use_flash_attn=getattr(args, 'use_flash_attn', False),
            merge_qkv=getattr(args, 'diff_merge_qkv', False),
            mask_type=args.mask,
        )
        self.dropout_1 = nn.Dropout(args.dropout)

        # Feed forward
        if args.feed_forward == "gated":
            self.feed_forward = GatedFeedForward(
                args.hidden_size, args.feedforward_size, args.hidden_act, bool(1 - args.remove_transformer_bias)
            )
        else:
            self.feed_forward = PositionwiseFeedForward(
                args.hidden_size, args.feedforward_size, args.hidden_act, bool(1 - args.remove_transformer_bias)
            )
        self.dropout_2 = nn.Dropout(args.dropout)

        # Layer norms
        if args.layernorm == "t5":
            self.layer_norm_1 = T5LayerNorm(args.hidden_size)
            self.layer_norm_2 = T5LayerNorm(args.hidden_size)
        else:
            self.layer_norm_1 = LayerNorm(args.hidden_size)
            self.layer_norm_2 = LayerNorm(args.hidden_size)

    def forward(self, hidden, rel_pos, attn_mask=None):
        if self.layernorm_positioning == "post":
            inter = self.dropout_1(self.self_attn(hidden, rel_pos, attn_mask))
            inter = self.layer_norm_1(inter + hidden)
            output = self.dropout_2(self.feed_forward(inter))
            output = self.layer_norm_2(output + inter)
            return output
        else:
            inter = self.layer_norm_1(hidden)
            inter = self.dropout_1(self.self_attn(inter, rel_pos, attn_mask))
            hidden = hidden + inter
            output = self.layer_norm_2(hidden)
            output = self.dropout_2(self.feed_forward(output)) + hidden
            return output


class TransformerEncoder(nn.Module):
    """
    BERT encoder exploits 12 or 24 transformer layers to extract features.
    """
    def __init__(self, args):
        super(TransformerEncoder, self).__init__()
        self.mask = args.mask
        self.layers_num = args.layers_num
        self.parameter_sharing = args.parameter_sharing
        self.factorized_embedding_parameterization = args.factorized_embedding_parameterization
        self.layernorm_positioning = args.layernorm_positioning
        self.relative_position_embedding = args.relative_position_embedding

        has_bias = bool(1 - args.remove_transformer_bias)

        if self.factorized_embedding_parameterization:
            self.linear = nn.Linear(args.emb_size, args.hidden_size)

        if self.parameter_sharing:
            self.transformer = DiffTransformerLayer(args, layer_index=1)
        else:
            self.transformer = nn.ModuleList(
                [DiffTransformerLayer(args, layer_index=i + 1) for i in range(self.layers_num)]
            )
        if self.layernorm_positioning == "pre":
            if args.layernorm == "t5":
                self.layer_norm = T5LayerNorm(args.hidden_size)
            else:
                self.layer_norm = LayerNorm(args.hidden_size)

        # Note: Relative position embedding from the original Transformer is not used here,
        # since MultiheadDiffAttn relies on rotary embeddings (RoPE).

        # RoPE cache (enabled by --cache_rope)
        self.cache_rope = getattr(args, 'cache_rope', False)
        heads_num = self.transformer.self_attn.num_heads if self.parameter_sharing else self.transformer[0].self_attn.num_heads
        self.head_dim = (args.hidden_size // heads_num) // 2
        self._rope_cache_len = 0
        self._rope_cache_cos = None
        self._rope_cache_sin = None

    def _get_rope(self, seq_length, device):
        if self.cache_rope and seq_length <= self._rope_cache_len and self._rope_cache_cos is not None and self._rope_cache_cos.device == device:
            return self._rope_cache_cos[:seq_length], self._rope_cache_sin[:seq_length]
        cos, sin = get_rotary_embedding(seq_length, self.head_dim, device)
        if self.cache_rope:
            self._rope_cache_len = seq_length
            self._rope_cache_cos = cos
            self._rope_cache_sin = sin
        return cos, sin

    def forward(self, emb, seg):
        """
        Args:
            emb: [batch_size x seq_length x emb_size]
            seg: [batch_size x seq_length]
        Returns:
            hidden: [batch_size x seq_length x hidden_size]
        """
        if self.factorized_embedding_parameterization:
            emb = self.linear(emb)

        batch_size, seq_length, _ = emb.size()
        # Generate mask according to segment indicators.
        # mask: [batch_size x 1 x seq_length x seq_length]
        if self.mask == "fully_visible":
            mask = (seg > 0).unsqueeze(1).repeat(1, seq_length, 1).unsqueeze(1)
            mask = mask.float()
            mask = (1.0 - mask) * -10000.0
        elif self.mask == "causal":
            mask = torch.ones(seq_length, seq_length, device=emb.device)
            mask = torch.tril(mask)
            mask = (1.0 - mask) * -10000
            mask = mask.repeat(batch_size, 1, 1, 1)
        else:
            mask_a = (seg == 1).unsqueeze(1).repeat(1, seq_length, 1).unsqueeze(1).float()
            mask_b = (seg > 0).unsqueeze(1).repeat(1, seq_length, 1).unsqueeze(1).float()
            mask_tril = torch.ones(seq_length, seq_length, device=emb.device)
            mask_tril = torch.tril(mask_tril)
            mask_tril = mask_tril.repeat(batch_size, 1, 1, 1)
            mask = (mask_a + mask_b + mask_tril >= 2).float()
            mask = (1.0 - mask) * -10000.0

        hidden = emb

        # Prepare rotary positional embeddings for MultiheadDiffAttn
        rel_pos = self._get_rope(seq_length, hidden.device)

        for i in range(self.layers_num):
            if self.parameter_sharing:
                hidden = self.transformer(hidden, rel_pos, mask)
            else:
                hidden = self.transformer[i](hidden, rel_pos, mask)

        if self.layernorm_positioning == "pre":
            return self.layer_norm(hidden)
        else:
            return hidden
