import math
import torch
import torch.nn as nn
try:
    from flash_attn import flash_attn_func
except Exception:
    flash_attn_func = None
import torch.nn.functional as F


class MultiHeadedAttention(nn.Module):
    """
    Each head is a self-attention operation.
    self-attention refers to https://arxiv.org/pdf/1706.03762.pdf
    """

    def __init__(self, hidden_size, heads_num, attention_head_size, dropout, has_bias=True, with_scale = True, use_flash_attn=False, mask_type="fully_visible"):
        super(MultiHeadedAttention, self).__init__()
        self.heads_num = heads_num

        self.per_head_size = attention_head_size
        self.with_scale = with_scale
        self.inner_hidden_size = heads_num * attention_head_size
        self.use_flash_attn = bool(use_flash_attn) and (flash_attn_func is not None or hasattr(F, "scaled_dot_product_attention"))
        self.mask_type = mask_type

        self.linear_layers = nn.ModuleList(
                [nn.Linear(hidden_size, self.inner_hidden_size, bias=has_bias) for _ in range(3)]
            )
        
        self.dropout = nn.Dropout(dropout)
        self.final_linear = nn.Linear(self.inner_hidden_size, hidden_size, bias=has_bias)

    def forward(self, key, value, query, mask, position_bias=None):
        """
        Args:
            key: [batch_size x seq_length x hidden_size]
            value: [batch_size x seq_length x hidden_size]
            query: [batch_size x seq_length x hidden_size]
            mask: [batch_size x 1 x seq_length x seq_length]
            position_bias: [1 x heads_num x seq_length x seq_length]
        Returns:
            output: [batch_size x seq_length x hidden_size]
        """
        batch_size, seq_length, _ = query.size()
        heads_num = self.heads_num
        per_head_size = self.per_head_size

        if self.use_flash_attn and position_bias is None:
            q, k, v = [l(x).view(batch_size, seq_length, heads_num, per_head_size) for l, x in zip(self.linear_layers, (query, key, value))]
            dropout_p = self.dropout.p if self.training else 0.0
            softmax_scale = (1.0 / math.sqrt(float(per_head_size))) if self.with_scale else None
            causal = (self.mask_type == "causal")
            use_flash = flash_attn_func is not None and q.dtype in (torch.float16, torch.bfloat16)
            if use_flash:
                if mask is not None:
                    m = mask[:, 0]
                    allow = m.eq(0)
                    key_padding = (~allow.any(dim=1)).unsqueeze(-1).unsqueeze(-1)
                    k = k.masked_fill(key_padding, 0.0)
                    v = v.masked_fill(key_padding, 0.0)
                out = flash_attn_func(q, k, v, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
            elif hasattr(F, "scaled_dot_product_attention"):
                q_t = q.transpose(1, 2)
                k_t = k.transpose(1, 2)
                v_t = v.transpose(1, 2)
                if mask is not None:
                    attn_mask = mask.expand(batch_size, heads_num, seq_length, seq_length)
                else:
                    attn_mask = None
                out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=causal)
                out = out.transpose(1, 2)
            else:
                # Fall back to vanilla attention if neither flash nor SDPA is available
                q_t = q.transpose(1, 2)
                k_t = k.transpose(1, 2)
                v_t = v.transpose(1, 2)
                scores = torch.matmul(q_t, k_t.transpose(-2, -1))
                if self.with_scale:
                    scores = scores / math.sqrt(float(per_head_size))
                if mask is not None:
                    scores = scores + mask
                probs = torch.softmax(scores, dim=-1)
                out = probs.matmul(v_t).transpose(1, 2)
            out = out.contiguous().view(batch_size, seq_length, self.inner_hidden_size)
            out = self.final_linear(out)
            return out
        else:
            query, key, value = [l(x).view(batch_size, -1, heads_num, per_head_size).transpose(1, 2) for l, x in zip(self.linear_layers, (query, key, value))]
            scores = torch.matmul(query, key.transpose(-2, -1))
            if position_bias is not None:
                scores = scores + position_bias
            if self.with_scale:
                scores = scores / math.sqrt(float(per_head_size))
            scores = scores + mask
            probs = nn.Softmax(dim=-1)(scores)
            probs = self.dropout(probs)
            output = probs.matmul(value).transpose(1, 2).contiguous().view(batch_size, seq_length, self.inner_hidden_size)
            output = self.final_linear(output)
            return output
