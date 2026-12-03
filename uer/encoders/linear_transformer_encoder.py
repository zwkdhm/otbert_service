import torch
import torch.nn as nn
from uer.layers.layer_norm import LayerNorm, T5LayerNorm

def linear_attention(q, k, v):
    k_cumsum = torch.cumsum(k, dim=-2)
    D_inv = 1.0 / torch.einsum('...nd,...nd->...n', q, k_cumsum.type_as(q)).clamp(min=1e-6)
    context = torch.einsum('...nd,...ne->...nde', k, v)
    context_cumsum = torch.cumsum(context, dim=-3)
    out = torch.einsum('...nd,...nde->...ne', q, context_cumsum.type_as(q))
    out = out * D_inv.unsqueeze(-1)
    return out

class LinearAttention(nn.Module):
    def __init__(self, embed_dim, heads_num):
        super().__init__()
        self.heads_num = heads_num
        self.head_dim = embed_dim // heads_num
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, hidden_states, mask):
        batch_size, seq_len, _ = hidden_states.size()
        
        q = self.q_proj(hidden_states).reshape(batch_size, seq_len, self.heads_num, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).reshape(batch_size, seq_len, self.heads_num, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(batch_size, seq_len, self.heads_num, self.head_dim).transpose(1, 2)

        q = nn.functional.elu(q) + 1
        k = nn.functional.elu(k) + 1

        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(-1)
            k = k * mask
            v = v * mask

        attn_output = linear_attention(q, k, v)
        
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        attn_output = self.out_proj(attn_output)
        return attn_output

class LinearTransformerLayer(nn.Module):
    def __init__(self, args):
        super(LinearTransformerLayer, self).__init__()
        has_bias = bool(1 - args.remove_transformer_bias)
        self.attention = LinearAttention(args.hidden_size, args.heads_num)
        self.dropout_1 = nn.Dropout(args.dropout)
        self.layer_norm_1 = LayerNorm(args.hidden_size)
        self.feed_forward = nn.Sequential(nn.Linear(args.hidden_size, args.feedforward_size, bias=has_bias),
                                          nn.GELU(),
                                          nn.Linear(args.feedforward_size, args.hidden_size, bias=has_bias))
        self.dropout_2 = nn.Dropout(args.dropout)
        self.layer_norm_2 = LayerNorm(args.hidden_size)

    def forward(self, hidden, mask):
        inter = self.layer_norm_1(hidden)
        inter = self.attention(inter, mask)
        inter = self.dropout_1(inter)
        hidden = hidden + inter
        
        inter = self.layer_norm_2(hidden)
        inter = self.feed_forward(inter)
        inter = self.dropout_2(inter)
        hidden = hidden + inter
        return hidden

class LinearTransformerEncoder(nn.Module):
    def __init__(self, args):
        super(LinearTransformerEncoder, self).__init__()
        self.mask = args.mask
        self.layers_num = args.layers_num
        self.parameter_sharing = args.parameter_sharing
        self.factorized_embedding_parameterization = args.factorized_embedding_parameterization
        self.layernorm_positioning = args.layernorm_positioning

        if self.factorized_embedding_parameterization:
            self.linear = nn.Linear(args.emb_size, args.hidden_size)

        if self.parameter_sharing:
            self.transformer = LinearTransformerLayer(args)
        else:
            self.transformer = nn.ModuleList(
                [LinearTransformerLayer(args) for _ in range(self.layers_num)]
            )
        if self.layernorm_positioning == "pre":
            if args.layernorm == "t5":
                self.layer_norm = T5LayerNorm(args.hidden_size)
            else:
                self.layer_norm = LayerNorm(args.hidden_size)

    def forward(self, emb, seg):
        if self.factorized_embedding_parameterization:
            emb = self.linear(emb)

        mask = (seg > 0).float()
        
        hidden = emb

        for i in range(self.layers_num):
            if self.parameter_sharing:
                hidden = self.transformer(hidden, mask)
            else:
                hidden = self.transformer[i](hidden, mask)

        if self.layernorm_positioning == "pre":
            return self.layer_norm(hidden)
        else:
            return hidden