import torch
import torch.nn as nn
from uer.layers.layer_norm import LayerNorm, T5LayerNorm
from uer.encoders.linear_transformer_encoder import linear_attention
from uer.encoders.diff_transformer_encoder import get_rotary_embedding

class LinearDiffAttention(nn.Module):
    def __init__(self, embed_dim, heads_num):
        super().__init__()
        self.heads_num = heads_num
        self.head_dim = embed_dim // heads_num
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, hidden_states, rel_pos, mask):
        batch_size, seq_len, _ = hidden_states.size()
        
        q = self.q_proj(hidden_states).reshape(batch_size, seq_len, self.heads_num, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).reshape(batch_size, seq_len, self.heads_num, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(batch_size, seq_len, self.heads_num, self.head_dim).transpose(1, 2)

        q = nn.functional.elu(q) + 1
        k = nn.functional.elu(k) + 1

        if mask is not None:
            mask = mask.squeeze(1)
            k = k * mask.unsqueeze(-1)
            v = v * mask.unsqueeze(-1)

        attn_output = linear_attention(q, k, v)
        
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        attn_output = self.out_proj(attn_output)
        return attn_output

class LinearDiffTransformerLayer(nn.Module):
    def __init__(self, args):
        super(LinearDiffTransformerLayer, self).__init__()
        has_bias = bool(1 - args.remove_transformer_bias)
        self.attention = LinearDiffAttention(args.hidden_size, args.heads_num)
        self.dropout_1 = nn.Dropout(args.dropout)
        self.layer_norm_1 = LayerNorm(args.hidden_size)
        self.feed_forward = nn.Sequential(nn.Linear(args.hidden_size, args.feedforward_size, bias=has_bias),
                                          nn.GELU(),
                                          nn.Linear(args.feedforward_size, args.hidden_size, bias=has_bias))
        self.dropout_2 = nn.Dropout(args.dropout)
        self.layer_norm_2 = LayerNorm(args.hidden_size)

    def forward(self, hidden, rel_pos, mask):
        inter = self.layer_norm_1(hidden)
        inter = self.attention(inter, rel_pos, mask)
        inter = self.dropout_1(inter)
        hidden = hidden + inter
        
        inter = self.layer_norm_2(hidden)
        inter = self.feed_forward(inter)
        inter = self.dropout_2(inter)
        hidden = hidden + inter
        return hidden

class LinearDiffTransformerEncoder(nn.Module):
    def __init__(self, args):
        super(LinearDiffTransformerEncoder, self).__init__()
        self.mask = args.mask
        self.layers_num = args.layers_num
        self.parameter_sharing = args.parameter_sharing
        self.factorized_embedding_parameterization = args.factorized_embedding_parameterization
        self.layernorm_positioning = args.layernorm_positioning

        if self.factorized_embedding_parameterization:
            self.linear = nn.Linear(args.emb_size, args.hidden_size)

        if self.parameter_sharing:
            self.transformer = LinearDiffTransformerLayer(args)
        else:
            self.transformer = nn.ModuleList(
                [LinearDiffTransformerLayer(args) for _ in range(self.layers_num)]
            )
        if self.layernorm_positioning == "pre":
            if args.layernorm == "t5":
                self.layer_norm = T5LayerNorm(args.hidden_size)
            else:
                self.layer_norm = LayerNorm(args.hidden_size)

    def forward(self, emb, seg):
        if self.factorized_embedding_parameterization:
            emb = self.linear(emb)

        batch_size, seq_length, _ = emb.size()
        if self.mask == "fully_visible":
            mask = (seg > 0).unsqueeze(1).repeat(1, seq_length, 1).unsqueeze(1)
            mask = mask.float()
        elif self.mask == "causal":
            mask = torch.ones(seq_length, seq_length, device=emb.device)
            mask = torch.tril(mask)
            mask = mask.repeat(batch_size, 1, 1, 1)
        else:
            mask_a = (seg == 1).unsqueeze(1).repeat(1, seq_length, 1).unsqueeze(1).float()
            mask_b = (seg > 0).unsqueeze(1).repeat(1, seq_length, 1).unsqueeze(1).float()
            mask_tril = torch.ones(seq_length, seq_length, device=emb.device)
            mask_tril = torch.tril(mask_tril)
            mask_tril = mask_tril.repeat(batch_size, 1, 1, 1)
            mask = (mask_a + mask_b + mask_tril >= 2).float()
        
        head_dim = emb.size(-1) // self.transformer[0].attention.heads_num // 2
        rel_pos = get_rotary_embedding(seq_length, head_dim, emb.device)

        hidden = emb

        for i in range(self.layers_num):
            if self.parameter_sharing:
                hidden = self.transformer(hidden, rel_pos, mask)
            else:
                hidden = self.transformer[i](hidden, rel_pos, mask)

        if self.layernorm_positioning == "pre":
            return self.layer_norm(hidden)
        else:
            return hidden