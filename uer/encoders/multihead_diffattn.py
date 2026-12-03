import math
import torch
import torch.nn.functional as F
from torch import nn

from .kernel.rotary import apply_rotary_emb
try:
    from flash_attn import flash_attn_func
except Exception:
    flash_attn_func = None
# try:
#     from apex.normalization import FusedRMSNorm as RMSNorm 
# except ModuleNotFoundError:
#     print("No fused RMSNorm")
#     from .rms_norm import RMSNorm
print("Using local RMSNorm")
from .rms_norm import RMSNorm


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=1, repeats=n_rep)"""
    bs, n_kv_heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(bs, n_kv_heads, n_rep, slen, head_dim)
        .reshape(bs, n_kv_heads * n_rep, slen, head_dim)
    )

def lambda_init_fn(depth):
    return 0.8 - 0.6 * math.exp(-0.3 * depth)


class MultiheadDiffAttn(nn.Module):
    def __init__(
        self,
        embed_dim,
        depth, # current layer index
        num_heads,
        num_kv_heads=None,
        noise_gate=False,
        entropy_threshold=0.9,
        entropy_beta=8.0,
        local_band_strength=0.0,
        local_band_width=3.0,
        use_flash_attn=False,
        merge_qkv=False,
        mask_type="fully_visible",
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # arg num_heads set to half of baseline Transformer's num_heads
        # for e.g., to compare with a baseline Transformer with 16 heads, pass in num_heads=8 for DIFF Transformer
        self.num_heads = num_heads

        # arg num_kv_heads set to half of baseline Transformer's num_kv_heads if use GQA
        # for e.g., to compare with a baseline Transformer with 16 heads and 8 kv_heads,
        # pass in num_heads=8, num_kv_heads=4 for DIFF Transformer
        # if use MHA, pass in num_kv_heads=None
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.n_rep = self.num_heads // self.num_kv_heads

        self.head_dim = embed_dim // num_heads // 2
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim // self.n_rep, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim // self.n_rep, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.use_flash_attn = bool(use_flash_attn) and (flash_attn_func is not None or hasattr(F, "scaled_dot_product_attention"))
        self.merge_qkv = merge_qkv
        self.mask_type = mask_type

        # depth means current layer index
        self.lambda_init = lambda_init_fn(depth)
        self.lambda_q1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))

        self.subln = RMSNorm(2 * self.head_dim, eps=1e-5, elementwise_affine=True)
        self.noise_gate = noise_gate
        self.entropy_threshold = entropy_threshold
        self.entropy_beta = entropy_beta
        self.local_band_strength = local_band_strength
        self.local_band_width = local_band_width
    
    def forward(
        self,
        x,
        rel_pos,
        attn_mask=None,
    ):
        bsz, tgt_len, embed_dim = x.size()
        src_len = tgt_len

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(bsz, tgt_len, 2 * self.num_heads, self.head_dim)
        k = k.view(bsz, src_len, 2 * self.num_kv_heads, self.head_dim)
        v = v.view(bsz, src_len, self.num_kv_heads, 2 * self.head_dim)

        q = apply_rotary_emb(q, *rel_pos, interleaved=True)
        k = apply_rotary_emb(k, *rel_pos, interleaved=True)
        use_flash_path = bool(self.use_flash_attn)
        use_sdpa_path = (not self.noise_gate) and (self.local_band_strength > 0.0) and hasattr(F, "scaled_dot_product_attention")
        causal = (self.mask_type == "causal")

        if use_flash_path:
            if attn_mask is not None:
                m = attn_mask[:, 0]
                allow = m.eq(0)
                key_padding = (~allow.any(dim=1)).unsqueeze(-1).unsqueeze(-1)
                k = k.masked_fill(key_padding, 0.0)
                v = v.masked_fill(key_padding, 0.0)

            q1 = q[:, :, :self.num_heads]
            q2 = q[:, :, self.num_heads:]

            k_t = k.transpose(1, 2)
            k1_t = k_t[:, :self.num_kv_heads]
            k2_t = k_t[:, self.num_kv_heads:]
            k1_rep_t = repeat_kv(k1_t, self.n_rep)
            k2_rep_t = repeat_kv(k2_t, self.n_rep)
            k1 = k1_rep_t.transpose(1, 2)
            k2 = k2_rep_t.transpose(1, 2)

            v1 = v[:, :, :, :self.head_dim]
            v2 = v[:, :, :, self.head_dim:]
            v1_t = v1.transpose(1, 2)
            v2_t = v2.transpose(1, 2)
            v1_rep_t = repeat_kv(v1_t, self.n_rep)
            v2_rep_t = repeat_kv(v2_t, self.n_rep)
            v1 = v1_rep_t.transpose(1, 2)
            v2 = v2_rep_t.transpose(1, 2)

            if self.local_band_strength > 0.0:
                sigma = max(1e-6, float(self.local_band_width))
                L = max(1, int(2.0 * sigma))
                K = 2 * L + 1
                kvec = torch.arange(-L, L + 1, device=v1.device, dtype=v1.dtype)
                w = torch.exp(-(kvec * kvec) / (2.0 * sigma * sigma))
                w = w / (w.sum() + 1e-9)
                Bv, Sv, Hv, Dv = v1.size()
                Nv = Bv * Hv
                v1_in = v1.permute(0, 2, 3, 1).contiguous().view(Nv, Dv, Sv)
                v2_in = v2.permute(0, 2, 3, 1).contiguous().view(Nv, Dv, Sv)
                weight = w.view(1, 1, K).repeat(Dv, 1, 1)
                v1_blur = F.conv1d(v1_in, weight=weight, padding=L, groups=Dv)
                v2_blur = F.conv1d(v2_in, weight=weight, padding=L, groups=Dv)
                v1_blur = v1_blur.view(Bv, Hv, Dv, Sv).permute(0, 3, 1, 2).contiguous()
                v2_blur = v2_blur.view(Bv, Hv, Dv, Sv).permute(0, 3, 1, 2).contiguous()
                s = float(self.local_band_strength)
                v1 = (1.0 - s) * v1 + s * v1_blur
                v2 = (1.0 - s) * v2 + s * v2_blur

            dropout_p = 0.0
            softmax_scale = self.scaling
            use_flash_dtype = q1.dtype in (torch.float16, torch.bfloat16)

            if self.merge_qkv:
                # Merged path: concatenate v1,v2 along head_dim, 4 calls -> 2 calls
                v12 = torch.cat([v1, v2], dim=-1)

                if flash_attn_func is not None and use_flash_dtype:
                    out1 = flash_attn_func(q1, k1, v12, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
                    out2 = flash_attn_func(q2, k2, v12, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
                elif hasattr(F, "scaled_dot_product_attention"):
                    q1_t, q2_t = q1.transpose(1, 2), q2.transpose(1, 2)
                    k1_t2, k2_t2 = k1.transpose(1, 2), k2.transpose(1, 2)
                    v12_t = v12.transpose(1, 2)
                    attn_mask_exp = attn_mask.expand(bsz, self.num_heads, tgt_len, src_len) if attn_mask is not None else None
                    # Disable math backend, prefer mem_efficient (supports mask and is fast)
                    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
                        out1 = F.scaled_dot_product_attention(q1_t, k1_t2, v12_t, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
                        out2 = F.scaled_dot_product_attention(q2_t, k2_t2, v12_t, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
                else:
                    q1_t = q1.transpose(1, 2) * self.scaling
                    q2_t = q2.transpose(1, 2) * self.scaling
                    k1_t2, k2_t2 = k1.transpose(1, 2), k2.transpose(1, 2)
                    v12_t = v12.transpose(1, 2)
                    attn_mask_exp = attn_mask.expand(bsz, self.num_heads, tgt_len, src_len) if attn_mask is not None else torch.zeros(1, 1, tgt_len, src_len, dtype=q1.dtype, device=q1.device)
                    out1 = F.softmax(torch.matmul(q1_t, k1_t2.transpose(-1, -2)) + attn_mask_exp, dim=-1, dtype=torch.float32).type_as(q1).matmul(v12_t).transpose(1, 2)
                    out2 = F.softmax(torch.matmul(q2_t, k2_t2.transpose(-1, -2)) + attn_mask_exp, dim=-1, dtype=torch.float32).type_as(q2).matmul(v12_t).transpose(1, 2)

                out1_v1, out1_v2 = out1.split(self.head_dim, dim=-1)
                out2_v1, out2_v2 = out2.split(self.head_dim, dim=-1)
            else:
                # Original path: 4 separate attention calls
                if flash_attn_func is not None and use_flash_dtype:
                    out1_v1 = flash_attn_func(q1, k1, v1, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
                    out1_v2 = flash_attn_func(q1, k1, v2, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
                    out2_v1 = flash_attn_func(q2, k2, v1, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
                    out2_v2 = flash_attn_func(q2, k2, v2, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
                elif hasattr(F, "scaled_dot_product_attention"):
                    q1_t, q2_t = q1.transpose(1, 2), q2.transpose(1, 2)
                    k1_t2, k2_t2 = k1.transpose(1, 2), k2.transpose(1, 2)
                    v1_t2, v2_t2 = v1.transpose(1, 2), v2.transpose(1, 2)
                    attn_mask_exp = attn_mask.expand(bsz, self.num_heads, tgt_len, src_len) if attn_mask is not None else None
                    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
                        out1_v1 = F.scaled_dot_product_attention(q1_t, k1_t2, v1_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
                        out1_v2 = F.scaled_dot_product_attention(q1_t, k1_t2, v2_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
                        out2_v1 = F.scaled_dot_product_attention(q2_t, k2_t2, v1_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
                        out2_v2 = F.scaled_dot_product_attention(q2_t, k2_t2, v2_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
                else:
                    # No flash_attn, no SDPA — fall through to vanilla path below
                    pass

            if (flash_attn_func is not None and use_flash_dtype) or hasattr(F, "scaled_dot_product_attention") or self.merge_qkv:
                lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q1)
                lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q1)
                base_lambda = (lambda_1 - lambda_2 + self.lambda_init)
                if self.noise_gate:
                    q1n = torch.norm(q1, dim=-1).float()
                    hmean = q1n.mean(dim=(0, 1))
                    hmin = hmean.min()
                    hmax = hmean.max()
                    ent_hat = 1.0 - ((hmean - hmin) / (hmax - hmin + 1e-6))
                    alpha = torch.sigmoid(
                        torch.tensor(self.entropy_beta, dtype=q1.dtype, device=q1.device) * (ent_hat - self.entropy_threshold)
                    ).view(1, 1, -1, 1)
                    lambda_full = (1.0 - alpha) * base_lambda
                else:
                    lambda_full = base_lambda
                out_v1 = out1_v1 - lambda_full * out2_v1
                out_v2 = out1_v2 - lambda_full * out2_v2
                attn = torch.cat([out_v1, out_v2], dim=-1)
                attn = attn.transpose(1, 2)
                attn = self.subln(attn)
                attn = attn * (1 - self.lambda_init)
                attn = attn.transpose(1, 2).reshape(bsz, tgt_len, self.num_heads * 2 * self.head_dim)
                attn = self.out_proj(attn)
                return attn

        elif use_sdpa_path:
            if attn_mask is not None:
                m = attn_mask[:, 0]
                allow = m.eq(0)
                key_padding = (~allow.any(dim=1)).unsqueeze(-1).unsqueeze(-1)
                k = k.masked_fill(key_padding, 0.0)
                v = v.masked_fill(key_padding, 0.0)

            q1 = q[:, :, :self.num_heads]
            q2 = q[:, :, self.num_heads:]

            k_t = k.transpose(1, 2)
            k1_t = k_t[:, :self.num_kv_heads]
            k2_t = k_t[:, self.num_kv_heads:]
            k1_rep_t = repeat_kv(k1_t, self.n_rep)
            k2_rep_t = repeat_kv(k2_t, self.n_rep)
            k1 = k1_rep_t.transpose(1, 2)
            k2 = k2_rep_t.transpose(1, 2)

            v1 = v[:, :, :, :self.head_dim]
            v2 = v[:, :, :, self.head_dim:]
            v1_t = v1.transpose(1, 2)
            v2_t = v2.transpose(1, 2)
            v1_rep_t = repeat_kv(v1_t, self.n_rep)
            v2_rep_t = repeat_kv(v2_t, self.n_rep)
            v1 = v1_rep_t.transpose(1, 2)
            v2 = v2_rep_t.transpose(1, 2)

            q1_t = q1.transpose(1, 2)
            q2_t = q2.transpose(1, 2)
            k1_t2 = k1.transpose(1, 2)
            k2_t2 = k2.transpose(1, 2)
            v1_t2 = v1.transpose(1, 2)
            v2_t2 = v2.transpose(1, 2)

            if attn_mask is not None:
                attn_mask_exp = attn_mask.expand(bsz, self.num_heads, tgt_len, src_len)
            else:
                attn_mask_exp = torch.zeros(1, 1, tgt_len, src_len, dtype=q1.dtype, device=q1.device)
            if self.local_band_strength > 0.0:
                i = torch.arange(tgt_len, device=q1.device).view(1, 1, tgt_len, 1)
                j = torch.arange(src_len, device=q1.device).view(1, 1, 1, src_len)
                dist = (i - j).abs().float()
                sigma = max(1e-6, float(self.local_band_width))
                band = torch.exp(-(dist ** 2) / (2.0 * sigma * sigma)) * float(self.local_band_strength)
                attn_mask_exp = attn_mask_exp + band

            out1_v1 = F.scaled_dot_product_attention(q1_t, k1_t2, v1_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
            out1_v2 = F.scaled_dot_product_attention(q1_t, k1_t2, v2_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
            out2_v1 = F.scaled_dot_product_attention(q2_t, k2_t2, v1_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)
            out2_v2 = F.scaled_dot_product_attention(q2_t, k2_t2, v2_t2, attn_mask=attn_mask_exp, dropout_p=0.0, is_causal=causal).transpose(1, 2)

            lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q1)
            lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q1)
            lambda_full = (lambda_1 - lambda_2 + self.lambda_init)
            out_v1 = out1_v1 - lambda_full * out2_v1
            out_v2 = out1_v2 - lambda_full * out2_v2
            attn = torch.cat([out_v1, out_v2], dim=-1)
            attn = attn.transpose(1, 2)
            attn = self.subln(attn)
            attn = attn * (1 - self.lambda_init)
            attn = attn.transpose(1, 2).reshape(bsz, tgt_len, self.num_heads * 2 * self.head_dim)
            attn = self.out_proj(attn)
            return attn

        offset = src_len - tgt_len
        q = q.transpose(1, 2)
        k = repeat_kv(k.transpose(1, 2), self.n_rep)
        v = repeat_kv(v.transpose(1, 2), self.n_rep)
        q *= self.scaling
        attn_weights = torch.matmul(q, k.transpose(-1, -2))
        if attn_mask is None:
            attn_mask = torch.triu(
                torch.zeros([tgt_len, src_len])
                .float()
                .fill_(float("-inf"))
                .type_as(attn_weights),
                1 + offset,
            )
        attn_weights = torch.nan_to_num(attn_weights)
        if self.local_band_strength > 0.0:
            i = torch.arange(tgt_len, device=q.device).view(1, 1, tgt_len, 1)
            j = torch.arange(src_len, device=q.device).view(1, 1, 1, src_len)
            dist = (i - j).abs().float()
            sigma = max(1e-6, float(self.local_band_width))
            band = torch.exp(-(dist ** 2) / (2.0 * sigma * sigma)) * float(self.local_band_strength)
            attn_weights = attn_weights + band
        attn_weights += attn_mask   
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).type_as(attn_weights)

        attn_weights = attn_weights.view(bsz, self.num_heads, 2, tgt_len, src_len)

        if self.noise_gate:
            p_first = attn_weights[:, :, 0]
            eps = 1e-6
            ent = -(p_first * torch.log(p_first + eps)).sum(dim=-1)
            ent = ent / max(1e-6, math.log(max(2, src_len)))
            alpha = torch.sigmoid(
                torch.tensor(self.entropy_beta, dtype=q.dtype, device=q.device)
                * (ent.mean(dim=(0, 2)) - self.entropy_threshold)
            ).view(1, -1, 1, 1)
            lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
            lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
            lambda_base = (lambda_1 - lambda_2 + self.lambda_init)
            lambda_full = (1.0 - alpha) * lambda_base
        else:
            lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
            lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
            lambda_full = (lambda_1 - lambda_2 + self.lambda_init)

        attn_weights = attn_weights[:, :, 0] - lambda_full * attn_weights[:, :, 1]
        
        attn = torch.matmul(attn_weights, v)
        attn = self.subln(attn)
        attn = attn * (1 - self.lambda_init)
        attn = attn.transpose(1, 2).reshape(bsz, tgt_len, self.num_heads * 2 * self.head_dim)

        attn = self.out_proj(attn)
        return attn
