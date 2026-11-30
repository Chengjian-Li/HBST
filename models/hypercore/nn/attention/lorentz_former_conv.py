"""
LorentzMultiheadAttention module implements multi-head attention in Lorentzian geometry.
It supports both full attention (hyperbolic self attention) and linear focused attention.

Based on:
    - Hypformer: Exploring Efficient Hyperbolic Transformer Fully in Hyperbolic Space (https://arxiv.org/abs/2407.01290)
    - Fully Hyperbolic Neural Networks (https://arxiv.org/abs/2105.14686)
"""

import pdb
import math
import os
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.hypercore.nn.linear import LorentzLinear, LorentzCLS
from models.hypercore.nn.conv import LorentzLayerNorm, LorentzActivation, LorentzDropout, LorentzNormalization
from models.hypercore.manifolds import Lorentz
from models.hypercore.nn import LResNet

class LorentzMultiheadAttention(nn.Module):
    """
    Multi-head attention mechanism in Lorentzian (hyperbolic) geometry.

    Requires input dimension to be ***dimension per head***

    Args:
        manifold (Lorentz): Lorentzian manifold object for geometry operations.
        in_channels (int): Input dimensionality.
        out_channels (int): Output dimensionality.
        num_heads (int): Number of attention heads.
        use_weight (bool): Whether to use a trainable value projection (Wv).
        power_k (float): Exponent used in the linear focused approximation.
        attention_type (str): Either 'full' (self-attention) or 'linear_focused'.
        trans_heads_concat (bool): Whether to concatenate attention heads and linearly transform output.
        normalize (bool): Whether to normalize input queries and keys.
    """
    def __init__(self, manifold: Lorentz,  in_channels, out_channels, num_heads, use_weight=True, power_k=2.0, attention_type='linear_focused', trans_heads_concat=False, normalize=False):
        super().__init__()
        self.manifold = manifold
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.use_weight = use_weight
        self.attention_type = attention_type
        self.Wk = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))
        self.Wq = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))

        if use_weight:
            self.Wv = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))

        self.scale = nn.Parameter(torch.tensor([math.sqrt(num_heads * out_channels)]))
        self.bias = nn.Parameter(torch.zeros(()))
        if self.attention_type=='linear_focused':
            self.v_map_mlp = nn.Linear(in_channels - 1, out_channels, bias=True)
            self.norm_scale = nn.Parameter(torch.ones(()))
        self.power_k = power_k
        self.trans_heads_concat = trans_heads_concat
        if self.trans_heads_concat:
            self.final_linear = nn.Linear(self.num_heads * (self.out_channels), self.num_heads * self.out_channels - 1) 
        self.normalize = normalize

    @staticmethod
    def fp(x, p=2):
        norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)
        norm_x_p = torch.norm(x ** p, p=2, dim=-1, keepdim=True)
        return (norm_x / norm_x_p) * x ** p

    def project(self, x):
        x_space = x
        x_time = ((x_space ** 2).sum(dim=-1, keepdims=True) + self.manifold.c) ** 0.5
        x = torch.cat([x_time, x_space], dim=-1)
        return x

    def shape_mask(self, mask, batch_size: int, num_heads: int, seq_len: int):
        if mask is None:
            return None
        if mask.dim() == 4:
            if mask.shape == (batch_size, num_heads, seq_len, seq_len):
                return mask
            else:
                raise ValueError(f"Mask with 4 dims must be [B, H, N, N]")

        if mask.dim() == 2:
            m, n = mask.shape
            # [N, N]
            if (m == seq_len) and (n == seq_len):
                mask = mask.unsqueeze(0).unsqueeze(0)
            else: # [B, N]
                mask = mask.unsqueeze(1).unsqueeze(2)   # [B, 1, 1, N]
            return mask

        if mask.dim() == 3:
            b, m, n = mask.shape
            # [B, N, N]
            if (m == seq_len) and (n == seq_len):
                mask = mask.unsqueeze(1)  # [B, 1, N, N]
                return mask

            # [B, 1, N]
            if (m == 1) and (n == seq_len):
                mask = mask.squeeze(1)
                mask = mask.unsqueeze(1).unsqueeze(2)
                return mask

            # [B, H, N]
            if (m == num_heads) and (n == seq_len):
                mask = mask.unsqueeze(2)
                return mask
    
    def apply_rotary_embeddings(self, x, freqs_complex, device):
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
        x_rotated = x_complex * freqs_complex
        x_out = torch.view_as_real(x_rotated)
        x_out = x_out.reshape(*x.shape)
        return x_out.type_as(x).to(device)

    def full_attention(self, qs, ks, vs, output_attentions=False, mask=None):
        """
        Computes Lorentz full attention via hyperbolic inner products and centroid.

        Returns:
            attention_output (Tensor): Resulting attended output.
            att_weight (Tensor, optional): Attention weight matrix if output_attentions=True.
        """
        # reshape the inputs
        qs = self.project(qs)
        ks = self.project(ks)
        vs = self.project(vs)
        # normalize input
        if self.normalize:
            qs = LorentzNormalization(self.manifold)(qs)
            ks = LorentzNormalization(self.manifold)(ks)
        # negative squared distance (less than 0)
        att_weight = 2 * self.manifold.c + 2 * self.manifold.cinner(qs.transpose(1, 2), ks.transpose(1, 2))  # [B, H, N, N]
        att_weight = att_weight / self.scale + self.bias  # [B, H, N, N]
        if mask is not None:
            att_weight = att_weight.masked_fill(mask, -1e18)
        att_weight = nn.Softmax(dim=-1)(att_weight)  # [B, H, N, N]
        att_output = self.manifold.lorentzian_centroid(vs.transpose(1, 2), att_weight)  # [B, H, N, D]
        att_output = att_output.transpose(1, 2) # [B, N, H, D]
        if self.trans_heads_concat:
            att_output_space = self.final_linear(att_output.reshape(att_output.size(0), att_output.size(1), self.num_heads * self.out_channels))
            att_output_time = ((att_output_space**2).sum(dim=-1, keepdims=True) + self.manifold.c).sqrt()
            att_output = torch.cat([att_output_time, att_output_space], dim=-1)     
            att_output = att_output       
        else:
            att_output = self.manifold.lorentzian_centroid(att_output)
        if output_attentions:
            return att_output, att_weight
        else:
            return att_output

    def linear_focus_attention(self, hyp_qs, hyp_ks, hyp_vs, output_attentions=False, mask=None):
            """
            Computes linear focused attention in Lorentz geometry.
            """
            qs = hyp_qs[..., 1:]
            ks = hyp_ks[..., 1:]
            v = hyp_vs[..., 1:]
            phi_qs = (F.relu(qs) + 1e-6) / (self.norm_scale.abs() + 1e-6)  # [B, N, H, D]
            phi_ks = (F.relu(ks) + 1e-6) / (self.norm_scale.abs() + 1e-6)  # [B, N, H, D]

            phi_qs = self.fp(phi_qs, p=self.power_k)  # [B, N, H, D]
            phi_ks = self.fp(phi_ks, p=self.power_k)  # [B, N, H, D]

            k_transpose_v = torch.einsum('bnhm,bnhd->bhmd', phi_ks, v)  # [B, H, D, D]
            numerator = torch.einsum('bnhm,bhmd->bnhd', phi_qs, k_transpose_v)  # [B, N, H, D]
            denominator = torch.einsum('bnhd,bhd->bnh', phi_qs, torch.einsum('bnhd->bhd', phi_ks))  # [B, N, H]
            denominator = denominator.unsqueeze(-1)  #
            attn_output = numerator / (denominator + 1e-6)  # [B, N, H, D]
            vss = self.v_map_mlp(v)  # [B, N, H, D]
            attn_output = attn_output + vss  # preserve its rank, [B, N, H, D]

            if self.trans_heads_concat:
                attn_output = self.final_linear(attn_output.reshape(attn_output.size(0), -1, self.num_heads * self.out_channels))
            else:
                attn_output = attn_output.mean(dim=1)

            attn_output_time = ((attn_output ** 2).sum(dim=-1, keepdims=True) + self.manifold.c) ** 0.5
            attn_output = torch.cat([attn_output_time, attn_output], dim=-1)
            if output_attentions:
                return attn_output, attn_output
            else:
                return attn_output

    def forward(self, query_input, source_input, output_attentions=False, mask=None, rot_pos=None, edge_index=None, edge_weight=None):
        """
        Forward pass for Lorentz multi-head attention.

        Args:
            query_input (Tensor): Input query sequence of shape [B, N, D].
            source_input (Tensor): Input key/value source sequence.
            output_attentions (bool): If True, returns attention weights.
            mask (Tensor): Attention mask.
            rot_pos (Tensor): Rotary position encodings.

        Returns:
            final_output (Tensor): Attention output of shape [B, N, D].
            attn (Tensor, optional): Attention weights.
        """
        batch_size, seq_length, embed_dim = source_input.size()
        if mask is not None:
            mask = self.shape_mask(mask, batch_size, self.num_heads, seq_length)
        query = self.Wq(query_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1) # [B, N, H, D]
        key = self.Wk(source_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1) # [B, N, H, D]
        if rot_pos is not None:
            query = self.apply_rotary_embeddings(query, rot_pos, query.device)
            key = self.apply_rotary_embeddings(key, rot_pos, key.device)
        if self.use_weight:
            value = self.Wv(source_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1) # [B, N, H, D]
        else: 
            value = source_input.view(batch_size, seq_length, self.num_heads, self.out_channels) # [B, N, H, D]
        if output_attentions:
            if self.attention_type == 'linear_focused':
                attention_output, attn = self.linear_focus_attention(
                    query, key, value, output_attentions, mask)  # [B, N, H, D]
            elif self.attention_type == 'full':
                attention_output, attn = self.full_attention(
                    query, key, value, output_attentions, mask)
            else:
                raise NotImplementedError
        else:
            if self.attention_type == 'linear_focused':
                attention_output = self.linear_focus_attention(
                    query, key, value, output_attentions, mask)  # [B, N, H, D]
            elif self.attention_type == 'full':
                attention_output = self.full_attention(
                    query, key, value, output_attentions, mask)
            else:
                raise NotImplementedError


        final_output = attention_output

        if output_attentions:
            return final_output, attn
        else:
            return final_output


# -----------------------------------------------------------------------------
# 跨模态洛伦兹多头注意力（修正后）
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# 跨模态洛伦兹多头注意力（核心修正）
# -----------------------------------------------------------------------------

class LorentzCrossModalMultiheadAttention(nn.Module):
    def __init__(self, manifold: 'Lorentz', q_in_channels, kv_in_channels, out_channels, num_heads,
                 use_weight=True, power_k=2.0, attention_type='linear_focused',
                 trans_heads_concat=False, normalize=False, cross_modal_proj=True):
        super().__init__()
        self.manifold = manifold
        self.q_in_channels = q_in_channels
        self.kv_in_channels = kv_in_channels
        self.out_channels = out_channels
        self.out_space_dim = out_channels - 1
        self.num_heads = num_heads
        self.use_weight = use_weight
        self.attention_type = attention_type
        self.cross_modal_proj = cross_modal_proj

        # --- Query/Key/Value 投影（始终创建 Wq, Wk, Wv，避免运行时随机权重）---
        self.Wq = nn.Linear(num_heads * self.q_in_channels, num_heads * self.out_space_dim)
        self.Wkv = nn.Linear(num_heads * self.kv_in_channels, 2*num_heads * self.out_space_dim)
        # 一直创建 Wv，避免 forward 时动态创建随机权重（不确定且不可复现）
        # self.Wv = nn.Linear(num_heads * self.kv_in_channels, num_heads * self.out_space_dim)

        # 跨模态 Lorentz 投影（可选）
        if self.cross_modal_proj:
            # 这里假设 LorentzLinear(manifold, in_dim, out_dim, manifold?) 的签名与原来一致
            self.q_proj = LorentzLinear(manifold, self.out_space_dim, self.out_space_dim, manifold)
            self.k_proj = LorentzLinear(manifold, self.out_space_dim, self.out_space_dim, manifold)
            self.v_proj = LorentzLinear(manifold, self.out_space_dim, self.out_space_dim, manifold)
        else:
            self.q_proj = self.k_proj = self.v_proj = None

        # 缩放与偏置（使用每-head 的空间维度 sqrt(D)）
        self.scale = nn.Parameter(torch.tensor(math.sqrt(self.out_space_dim), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1))

        # 线性聚焦注意力专用层
        if self.attention_type == 'linear_focused':
            self.v_map_mlp = nn.Linear(self.out_space_dim, self.out_space_dim, bias=True)
            self.norm_scale = nn.Parameter(torch.ones(1))
        self.power_k = power_k
        self.trans_heads_concat = trans_heads_concat

        # 多头融合线性变换（拼接模式）
        if self.trans_heads_concat:
            self.final_linear = nn.Linear(self.num_heads * self.out_space_dim, self.out_space_dim)

        self.normalize = normalize

    @staticmethod
    def fp(x, p=2.0):
        """幂次聚焦变换：数值稳定写法"""
        # x: [..., D]
        eps = 1e-8
        # 先做 elementwise power，再做 L2 norm (保持正值)
        x_p = torch.sign(x) * (torch.abs(x) + eps) ** p
        norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)
        norm_x_p = torch.norm(x_p, p=2, dim=-1, keepdim=True)
        return (norm_x / (norm_x_p + eps)) * x_p

    def project(self, x_space):
        """把空间维补时间维投影到 Lorentz 空间
        x_space: [..., D] -> returns [..., D+1] (time first)
        """
        # sqrt(sum(x_space**2) + c) 保证正时间分量
        x_time = torch.sqrt((x_space ** 2).sum(dim=-1, keepdim=True) + self.manifold.c + 1e-8)
        return torch.cat([x_time, x_space], dim=-1)

    def shape_cross_modal_mask(self, mask, batch_size: int, num_heads: int, q_seq_len: int, kv_seq_len: int):
        """统一并返回布尔掩码，支持 2/3/4 维输入"""
        if mask is None:
            return None
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if mask.dim() == 4:
            if mask.shape == (batch_size, num_heads, q_seq_len, kv_seq_len):
                return mask
            raise ValueError(f"4维掩码需为 [B, H, q_seq_len, kv_seq_len]，当前形状：{mask.shape}")
        if mask.dim() == 3:
            # 可能为 [B, q_seq_len, kv_seq_len] 或 [B, H, kv_seq_len]
            b, m, n = mask.shape
            if b == batch_size and m == q_seq_len and n == kv_seq_len:
                return mask.unsqueeze(1)  # -> [B,1,qN,kN] 等价于 [B,H,qN,kN] 可广播
            if b == batch_size and m == num_heads and n == kv_seq_len:
                return mask.unsqueeze(2)  # -> [B,H,1,kN]
            raise ValueError(f"3维掩码需为 [B, q_seq_len, kv_seq_len] 或 [B, H, kv_seq_len]，当前形状：{mask.shape}")
        if mask.dim() == 2:
            m, n = mask.shape
            if m == q_seq_len and n == kv_seq_len:
                return mask.unsqueeze(0).unsqueeze(1)  # [1,1,qN,kN]
            if m == batch_size and n == kv_seq_len:
                return mask.unsqueeze(1).unsqueeze(2)  # [B,1,1,kN]
            raise ValueError(f"2维掩码需为 [q_seq_len, kv_seq_len] 或 [B, kv_seq_len]，当前形状：{mask.shape}")
        raise ValueError(f"不支持 {mask.dim()} 维掩码，仅支持2/3/4维")

    def apply_rotary_embeddings(self, x, freqs_complex, device):
        """旋转位置编码（假设 x 最后维是偶数，能够视为复数组）"""
        # x: [..., 2*L] -> 视作 complex [..., L]
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
        x_rotated = x_complex * freqs_complex
        x_out = torch.view_as_real(x_rotated).reshape(*x.shape)
        return x_out.type_as(x).to(device)

    def full_cross_attention(self, qs, ks, vs, q_seq_len, kv_seq_len, output_attentions=False, mask=None):
        """全注意力（使用 Lorentz inner product）"""
        # qs/ks/vs: [B, N, H, D] (D = out_space_dim)
        qs_lorentz = self.project(qs)
        ks_lorentz = self.project(ks)
        vs_lorentz = self.project(vs)

        if self.normalize:
            qs_lorentz = LorentzNormalization(self.manifold)(qs_lorentz)
            ks_lorentz = LorentzNormalization(self.manifold)(ks_lorentz)

        # 计算 attention weight，利用 manifold.cinner（假设该函数接受 [B,H,qN,out], [B,H,out,kN]）
        qs_trans = qs_lorentz.transpose(1, 2)  # [B, H, qN, out_channels]
        ks_trans = ks_lorentz.transpose(1, 2).transpose(2, 3)  # [B, H, out_channels, kN]
        att_weight = 2 * self.manifold.c + 2 * self.manifold.cinner(qs_trans, ks_trans)  # [B,H,qN,kN]
        att_weight = att_weight / (self.scale + 1e-8) + self.bias

        if mask is not None:
            # mask: [B, H, qN, kN] or broadcastable -> True for positions to mask
            att_weight = att_weight.masked_fill(mask, float('-inf'))

        att_weight = F.softmax(att_weight, dim=-1)

        vs_trans = vs_lorentz.transpose(1, 2)  # [B, H, kN, out_channels]
        att_output = self.manifold.lorentzian_centroid(vs_trans, att_weight)  # [B, H, qN, out_channels]
        att_output = att_output.transpose(1, 2)  # [B, qN, H, out_channels]

        # 多头融合（仅处理空间维）
        if self.trans_heads_concat:
            att_output_space = att_output[..., 1:].reshape(att_output.size(0), att_output.size(1), -1)
            att_output_space = self.final_linear(att_output_space)  # [B, qN, D]
            att_output = self.project(att_output_space)
        else:
            # 在 head 维上做 Lorentz centroid 聚合（假设 manifold 方法支持沿 dim=2 聚合）
            att_output = self.manifold.lorentzian_centroid(att_output, dim=2)

        return (att_output, att_weight) if output_attentions else att_output

    def linear_focus_cross_attention(self, qs, ks, vs, q_seq_len, kv_seq_len, output_attentions=False, mask=None):
        """线性聚焦注意力（维度严格匹配）"""
        assert qs.shape[-1] == self.out_space_dim and ks.shape[-1] == self.out_space_dim and vs.shape[-1] == self.out_space_dim

        # 跨模态 LorentzLinear 投影（注意：LorentzLinear 返回通常包含 time 维，如果返回的是 full Lorentz 向量，应提取空间维）
        if self.cross_modal_proj:
            qs = self.q_proj(qs) if self.q_proj is not None else qs
            ks = self.k_proj(ks) if self.k_proj is not None else ks
            vs = self.v_proj(vs) if self.v_proj is not None else vs
            # 如果 q_proj/k_proj/v_proj 返回的是完整 Lorentz 向量 (time + space)，请确保下面用到的都是空间维：
            # 例如：qs = qs[..., 1:] 
            if qs.shape[-1] == self.out_space_dim + 1:
                qs = qs[..., 1:]
            if ks.shape[-1] == self.out_space_dim + 1:
                ks = ks[..., 1:]
            if vs.shape[-1] == self.out_space_dim + 1:
                vs = vs[..., 1:]

        # 聚焦变换（relu + scale + 幂次）
        phi_qs = (F.relu(qs) + 1e-8) / (self.norm_scale.abs() + 1e-8)  # [B, qN, H, D]
        phi_ks = (F.relu(ks) + 1e-8) / (self.norm_scale.abs() + 1e-8)  # [B, kN, H, D]
        phi_qs = self.fp(phi_qs, p=self.power_k)
        phi_ks = self.fp(phi_ks, p=self.power_k)

        # 1) 构造 K^T * V 类型的张量：sum_n phi_ks[n] ⊗ vs[n] -> [B, H, D, D]
        # 使用 einsum: 'bnhd,bnhe->bhde'
        k_transpose_v = torch.einsum('bnhd,bnhe->bhde', phi_ks, vs) / max(kv_seq_len, 1)

        # 2) numerator = phi_qs @ (k_transpose_v) -> [B, qN, H, D]
        numerator = torch.einsum('bnhd,bhde->bnhe', phi_qs, k_transpose_v)  # -> [B, qN, H, D]

        # 3) 平均键向量 phi_ks_mean: [B, H, D]
        phi_ks_mean = phi_ks.mean(dim=1)  # [B, H, D]

        # 4) denominator = phi_qs dot phi_ks_mean -> [B, qN, H]
        denominator = torch.einsum('bnhd,bhd->bnh', phi_qs, phi_ks_mean)
        denominator = denominator.unsqueeze(-1) + 1e-8  # [B, qN, H, 1]

        # 掩码处理：把 mask 变成 [B, H, qN, 1]，与 numerator/denominator 维度匹配
        if mask is not None:
            # mask currently [B, H, qN, kN] or broadcastable; we convert to mask_q for query positions by checking if all kv positions masked
            # 若 mask 表示哪些 (q,k) 对要遮挡，我们在 linear attention 中将对应 q 的贡献置零（更保守）
            # 这里采用: mask_q = mask.any(dim=-1) -> [B,H,qN]
            if mask.dim() == 4:
                mask_q = mask.any(dim=-1)  # [B,H,qN]
            elif mask.dim() == 3 and mask.shape[1] == self.num_heads:
                # [B,H,kN] or [B, qN, kN] - 若是 [B,H,kN] 则对 q 全部有效
                if mask.shape[1] == self.num_heads and mask.shape[2] == kv_seq_len:
                    mask_q = torch.zeros((mask.shape[0], self.num_heads, q_seq_len), device=mask.device, dtype=torch.bool)
                else:
                    mask_q = mask.any(dim=-1)
            else:
                # 其它情况，尝试广播
                mask_q = mask.any(dim=-1)
            # mask_q -> [B,H,qN] -> unsqueeze last dim
            mask_q = mask_q.transpose(1, 2).unsqueeze(-1)  # -> [B, qN, H, 1]
            numerator = numerator.masked_fill(mask_q, 0.0)
            denominator = denominator.masked_fill(mask_q, 1e-8)

        # 注意力输出
        att_output = numerator / denominator  # [B, qN, H, D]

        # 残差增强：把 value 映射并与 att_output 合并
        vss = self.v_map_mlp(vs)  # [B, kN, H, D]
        vss_mean = vss.mean(dim=1)  # [B, H, D]
        att_output = att_output + vss_mean.unsqueeze(1)  # [B, qN, H, D]

        # 多头融合
        if self.trans_heads_concat:
            att_output_flat = att_output.reshape(att_output.size(0), att_output.size(1), -1)  # [B,qN,H*D]
            att_output_space = self.final_linear(att_output_flat)  # [B,qN,D]
        else:
            att_output_space = att_output.mean(dim=2)  # [B,qN,D]

        att_output = self.project(att_output_space)  # [B, qN, out_channels]

        # 若需要返回 attention weights，对于 linear_focused 没有明确的权重张量（是基于分子/分母的隐式注意力）
        # 这里构造一个可解释的权重近似：使用 denominator 的倒数归一化作为权重（仅作参考）
        if output_attentions:
            # approximate weights shape: [B, H, qN, kN] - 这里无法恢复原始 kN 维度的逐-k 权重，故返回 None 或者一个简化表示
            att_weight = None
            return (att_output, att_weight)
        return att_output

    def forward(self, query_input, kv_input, output_attentions=False, mask=None,
                q_rot_pos=None, kv_rot_pos=None):
        """前向传播（跨模态）"""
        batch_size = query_input.size(0)
        q_seq_len = query_input.size(1)
        kv_seq_len = kv_input.size(1)

        mask = self.shape_cross_modal_mask(mask, batch_size, self.num_heads, q_seq_len, kv_seq_len)

        # 投影并拆分成多头：[B, seq_len, num_heads, D]
        query = self.Wq(query_input).view(batch_size, q_seq_len, self.num_heads, self.out_space_dim)
        kv_proj = self.Wkv(kv_input)  # [B, kv_seq_len, 2×H×D]
        key = kv_proj[..., :self.num_heads * self.out_space_dim].view(batch_size, kv_seq_len, self.num_heads, self.out_space_dim)
        value = kv_proj[..., self.num_heads * self.out_space_dim:].view(batch_size, kv_seq_len, self.num_heads, self.out_space_dim)

        # 旋转位置编码（如果提供）
        if q_rot_pos is not None:
            query = self.apply_rotary_embeddings(query, q_rot_pos, query.device)
        if kv_rot_pos is not None:
            key = self.apply_rotary_embeddings(key, kv_rot_pos, key.device)

        if output_attentions:
            if self.attention_type == 'linear_focused':
                attention_output, att_weight = self.linear_focus_cross_attention(
                    query, key, value, q_seq_len, kv_seq_len, output_attentions, mask
                )
            elif self.attention_type == 'full':
                attention_output, att_weight = self.full_cross_attention(
                    query, key, value, q_seq_len, kv_seq_len, output_attentions, mask
                )
            else:
                raise NotImplementedError(f"不支持注意力类型：{self.attention_type}")
            return attention_output, att_weight
        else:
            if self.attention_type == 'linear_focused':
                attention_output = self.linear_focus_cross_attention(
                    query, key, value, q_seq_len, kv_seq_len, output_attentions, mask
                )
            elif self.attention_type == 'full':
                attention_output = self.full_cross_attention(
                    query, key, value, q_seq_len, kv_seq_len, output_attentions, mask
                )
            else:
                raise NotImplementedError(f"不支持注意力类型：{self.attention_type}")
            return attention_output
        



# class LorentzCrossModalMultiheadAttentionNew(nn.Module):
#     def __init__(self, manifold: 'Lorentz', q_in_channels, kv_in_channels, out_channels, num_heads,
#                  use_weight=True, power_k=2.0, attention_type='linear_focused',
#                  trans_heads_concat=False, normalize=False, cross_modal_proj=True):
#         """
#         Initializes a TransConvLayer instance.

#         Args:
#             manifold: The manifold to use for the layer.
#             in_channels: The number of input channels.
#             out_channels: The number of output channels.
#             num_heads: The number of attention heads.
#             use_weight: Whether to use weights for the attention mechanism. Defaults to True.
#             args: Additional arguments for the layer, including attention_type, power_k, and trans_heads_concat.

#         Returns:
#             None
#         """
#         super().__init__()
#         self.manifold = manifold
#         self.in_channels = q_in_channels
#         self.out_channels = out_channels
#         self.num_heads = num_heads
#         self.use_weight = use_weight
#         self.attention_type = attention_type

#         self.Wk = nn.ModuleList()
#         self.Wq = nn.ModuleList()
#         for i in range(self.num_heads):
#             self.Wk.append(LorentzLinear(self.manifold, self.in_channels, self.out_channels,self.manifold))
#             self.Wq.append(LorentzLinear(self.manifold, self.in_channels, self.out_channels,self.manifold))

#         if use_weight:
#             self.Wv = nn.ModuleList()
#             for i in range(self.num_heads):
#                 self.Wv.append(LorentzLinear(self.manifold, self.in_channels, self.out_channels,self.manifold))

#         self.scale = nn.Parameter(torch.tensor([math.sqrt(out_channels)], requires_grad=True))
#         self.bias = nn.Parameter(torch.zeros(()))
#         self.norm_scale = nn.Parameter(torch.ones(()))
#         self.v_map_mlp = nn.Linear(self.in_channels, out_channels, bias=True)
#         self.power_k = power_k
#         # self.trans_heads_concat = args.trans_heads_concat
#         self.trans_heads_concat=trans_heads_concat
#         if self.trans_heads_concat:
#             self.final_linear = nn.Linear(out_channels * self.num_heads, out_channels, bias=True)

#     def full_attention(self, qs, ks, vs, output_attn=False):
#         # normalize input
#         # qs = HypNormalization(self.manifold)(qs)
#         # ks = HypNormalization(self.manifold)(ks)

#         # negative squared distance (less than 0)
#         att_weight = 2 + 2 * self.manifold.cinner(qs.transpose(0, 1), ks.transpose(0, 1))  # [H, N, N]
#         att_weight = att_weight / self.scale + self.bias  # [H, N, N]

#         att_weight = nn.Softmax(dim=-1)(att_weight)  # [H, N, N]
#         att_output = self.manifold.mid_point(vs.transpose(0, 1), att_weight)  # [N, H, D]
#         att_output = att_output.transpose(0, 1)  # [N, H, D]

#         att_output = self.manifold.mid_point(att_output)
#         if output_attn:
#             return att_output, att_weight
#         else:
#             return att_output

#     @staticmethod
#     def fp(x, p=2):
#         norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)
#         norm_x_p = torch.norm(x ** p, p=2, dim=-1, keepdim=True)
#         return (norm_x / norm_x_p) * x ** p

#     def linear_focus_attention(self, hyp_qs, hyp_ks, hyp_vs, output_attn=False):
#         qs = hyp_qs[..., 1:]
#         ks = hyp_ks[..., 1:]
#         v = hyp_vs[..., 1:]

#         phi_qs = (F.relu(qs) + 1e-6) / self.norm_scale.abs()  # [N, H, D]
#         phi_ks = (F.relu(ks) + 1e-6) / self.norm_scale.abs()  # [N, H, D]
#         # v = (F.relu(v) + 1e-6) / self.norm_scale.abs()

#         phi_qs = self.fp(phi_qs, p=self.power_k)  # [N, H, D]
#         phi_ks = self.fp(phi_ks, p=self.power_k)  # [N, H, D]

#         # Step 1: Compute the kernel-transformed sum of K^T V across all N for each head
#         k_transpose_v = torch.einsum('nhm,nhd->hmd', phi_ks, v)  # [H, D, D] 

#         # Step 2: Compute the kernel-transformed dot product of Q with the above result
#         numerator = torch.einsum('nhm,hmd->nhd', phi_qs, k_transpose_v)  # [N, H, D]

#         # Step 3: Compute the normalizing factor as the kernel-transformed sum of K
#         denominator = torch.einsum('nhd,hd->nh', phi_qs, torch.einsum('nhd->hd', phi_ks))  # [N, H]
#         denominator = denominator.unsqueeze(-1)  # [N, H, D] for broadcasting

#         # Step 4: Normalize the numerator with the denominator
#         attn_output = numerator / (denominator + 1e-6)  # [N, H, D]

#         # Map vs through v_map_mlp and ensure it is the correct shape
#         vss = self.v_map_mlp(v)  # [N, H, D]
#         attn_output = attn_output + vss  # preserve its rank, [N, H, D]

#         if self.trans_heads_concat:
#             attn_output = self.final_linear(attn_output.reshape(-1, self.num_heads * self.out_channels))
#         else:
#             attn_output = attn_output.mean(dim=1)

#         attn_output_time = ((attn_output ** 2).sum(dim=-1, keepdims=True) + self.manifold.k) ** 0.5
#         attn_output = torch.cat([attn_output_time, attn_output], dim=-1)


#         if output_attn:
#             # Calculate attention weights
#             attention = torch.einsum('nhd,mhd->nmh', phi_qs, phi_ks)  # [N, M, H]
#             attention = attention / (denominator + 1e-6)  # Normalize

#             # Average attention across heads if needed
#             attention = attention.mean(dim=-1)  # [N, M]
#             return attn_output, attention
#         else:
#             return attn_output

#     def forward(self, query_input, source_input, edge_index=None, edge_weight=None, output_attn=False):
#         # feature transformation
#         q_list = []
#         k_list = []
#         v_list = []
#         for i in range(self.num_heads):
#             q_list.append(self.Wq[i](query_input))
#             k_list.append(self.Wk[i](source_input))
#             if self.use_weight:
#                 v_list.append(self.Wv[i](source_input))
#             else:
#                 v_list.append(source_input)

#         query = torch.stack(q_list, dim=1)  # [N, H, D]
#         key = torch.stack(k_list, dim=1)  # [N, H, D]
#         value = torch.stack(v_list, dim=1)  # [N, H, D]

#         if output_attn:
#             if self.attention_type == 'linear_focused':
#                 attention_output, attn = self.linear_focus_attention(
#                     query, key, value, output_attn)  # [N, H, D]
#             elif self.attention_type == 'full':
#                 attention_output, attn = self.full_attention(
#                     query, key, value, output_attn)
#             else:
#                 raise NotImplementedError
#         else:
#             if self.attention_type == 'linear_focused':
#                 attention_output = self.linear_focus_attention(
#                     query, key, value)  # [N, H, D]
#             elif self.attention_type == 'full':
#                 attention_output = self.full_attention(
#                     query, key, value)  # [N, H, D]

#         final_output = attention_output

#         if output_attn:
#             return final_output, attn
#         else:
#             return final_output




class LorentzCrossModalMultiheadAttentionNewNew(nn.Module):
    def __init__(self, manifold: Lorentz, q_in_channels, kv_in_channels, out_channels, num_heads,
                 use_weight=True, power_k=2.0, attention_type='linear_focused',
                 trans_heads_concat=False, normalize=False, cross_modal_proj=True,
                 euclidean_out_dim=None):
        super().__init__()
        self.manifold = manifold
        self.q_in_channels = q_in_channels
        self.kv_in_channels = kv_in_channels
        self.out_channels = out_channels  # 洛伦兹总维度（时间维+空间维）
        self.out_space_dim = out_channels - 1  # 空间维（不含时间维）
        self.num_heads = num_heads
        self.attention_type = attention_type

        # 确保多头维度可拆分
        assert self.out_channels % self.num_heads == 0, \
            f"out_space_dim ({self.out_space_dim}) 必须能被 num_heads ({self.num_heads}) 整除"
        self.head_dim = self.out_channels // self.num_heads  # 单头维度
        self.euclidean_out_dim = euclidean_out_dim if euclidean_out_dim is not None else self.out_channels

        # Query/Key/Value 投影层
        self.Wq = LorentzLinear(
            manifold_in=manifold,
            in_features=self.q_in_channels+1,
            out_features=self.num_heads * self.out_channels,
            num_heads=self.num_heads
        )
        self.Wk = LorentzLinear(
            manifold_in=manifold,
            in_features=self.kv_in_channels+1,
            out_features=self.num_heads * self.out_channels,
            num_heads=self.num_heads
        )
        self.Wv = LorentzLinear(
            manifold_in=manifold,
            in_features=self.kv_in_channels + 1,
            out_features=self.num_heads * self.out_space_dim,
            num_heads=self.num_heads
        )

        # 缩放因子
        self.scale = nn.Parameter(torch.tensor(math.sqrt(self.head_dim), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1))

        # 线性聚焦注意力专用层
        if self.attention_type == 'linear_focused':
            self.v_map_mlp = nn.Linear(self.head_dim, self.head_dim, bias=True)
            self.norm_scale = nn.Parameter(torch.ones(1))
        self.power_k = power_k
        self.trans_heads_concat = trans_heads_concat

        # 多头融合层
        if self.trans_heads_concat:
            self.final_linear = nn.Linear(self.num_heads * self.out_channels, self.out_channels)

        # 欧式空间投影层（输入为out_space_dim）
        # self.euclidean_proj = nn.Linear(self.out_channels, self.out_channels)
        self.normalize = normalize

    @staticmethod
    def fp(x, p=2.0):
        """幂次聚焦变换"""
        eps = 1e-8
        x_p = torch.sign(x) * (torch.abs(x) + eps) ** p
        norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)
        norm_x_p = torch.norm(x_p, p=2, dim=-1, keepdim=True)
        return (norm_x / (norm_x_p + eps)) * x_p


    def project(self, x_space):
        """投影到洛伦兹空间（补时间维）"""
        x_time = torch.sqrt((x_space ** 2).sum(dim=-1, keepdim=True) + self.manifold.c + 1e-8)
        return torch.cat([x_time, x_space], dim=-1)  # [time, space1, ..., spaceD]

    def shape_cross_modal_mask(self, mask, batch_size: int, num_heads: int, q_seq_len: int, kv_seq_len: int):
        """统一掩码形状"""
        if mask is None:
            return None
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if mask.dim() == 4:
            if mask.shape == (batch_size, num_heads, q_seq_len, kv_seq_len):
                return mask
            raise ValueError(f"4维掩码需为 [B, H, q_seq_len, kv_seq_len]，当前形状：{mask.shape}")
        if mask.dim() == 3:
            b, m, n = mask.shape
            if b == batch_size and m == q_seq_len and n == kv_seq_len:
                return mask.unsqueeze(1)
            if b == batch_size and m == num_heads and n == kv_seq_len:
                return mask.unsqueeze(2)
            raise ValueError(f"3维掩码需为 [B, q_seq_len, kv_seq_len] 或 [B, H, kv_seq_len]，当前形状：{mask.shape}")
        if mask.dim() == 2:
            m, n = mask.shape
            if m == q_seq_len and n == kv_seq_len:
                return mask.unsqueeze(0).unsqueeze(1)
            if m == batch_size and n == kv_seq_len:
                return mask.unsqueeze(1).unsqueeze(2)
            raise ValueError(f"2维掩码需为 [q_seq_len, kv_seq_len] 或 [B, kv_seq_len]，当前形状：{mask.shape}")
        raise ValueError(f"不支持 {mask.dim()} 维掩码")

    def apply_rotary_embeddings(self, x, freqs_complex, device):
        """旋转位置编码（适配多头维度）"""
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
        x_rotated = x_complex * freqs_complex
        x_out = torch.view_as_real(x_rotated).reshape(*x.shape)
        return x_out.type_as(x).to(device)

    def full_cross_attention(self, qs, ks, vs, q_seq_len, kv_seq_len, output_attentions=False, mask=None):
        """全注意力（手动剥离时间维）"""
        # qs/ks/vs: [B, qN/kN, num_heads, out_space_dim]
        qs_lorentz = self.project(qs)  # [B, qN, num_heads, out_channels]
        ks_lorentz = self.project(ks)  # [B, kN, num_heads, out_channels]
        vs_lorentz = self.project(vs)  # [B, kN, num_heads, out_channels]

        if self.normalize:
            qs_lorentz = LorentzNormalization(self.manifold)(qs_lorentz)
            ks_lorentz = LorentzNormalization(self.manifold)(ks_lorentz)

        # 计算注意力权重
        qs_trans = qs_lorentz.transpose(1, 2)  # [B, num_heads, qN, out_channels]
        ks_trans = ks_lorentz.transpose(1, 2).transpose(2, 3)  # [B, num_heads, out_channels, kN]
        att_weight = 2 * self.manifold.c + 2 * self.manifold.cinner(qs_trans, ks_trans)  # [B, num_heads, qN, kN]
        att_weight = att_weight / (self.scale + 1e-8) + self.bias

        if mask is not None:
            att_weight = att_weight.masked_fill(mask, float('-inf'))

        att_weight = F.softmax(att_weight, dim=-1)

        # 加权求和
        vs_trans = vs_lorentz.transpose(1, 2)  # [B, num_heads, kN, out_channels]
        att_output_lorentz = self.manifold.lorentzian_centroid(vs_trans, att_weight)  # [B, num_heads, qN, out_channels]
        att_output_lorentz = att_output_lorentz.transpose(1, 2)  # [B, qN, num_heads, out_channels]

        # 多头融合
        if self.trans_heads_concat:
            att_output_space = att_output_lorentz[..., 1:].reshape(-1, q_seq_len, self.num_heads * self.out_space_dim)
            att_output_space = self.final_linear(att_output_space)  # [B, qN, out_space_dim]
            att_output_lorentz = self.project(att_output_space)  # [B, qN, out_channels]
        else:
            att_output_lorentz = self.manifold.lorentzian_centroid(att_output_lorentz, dim=2)  # [B, qN, out_channels]

        # ------------------------------
        # 核心修正：调用logmap0后，手动剥离时间维（[..., 1:]）
        # ------------------------------
        att_output_euclidean = self.manifold.logmap0(att_output_lorentz)  # [B, qN, out_channels]（含时间维）
        att_output_euclidean = att_output_euclidean[..., 1:]  # 提取空间维 → [B, qN, out_space_dim]
        # 验证维度
        assert att_output_euclidean.shape[-1] == self.out_space_dim, \
            f"logmap0输出维度错误：预期 {self.out_space_dim}，实际 {att_output_euclidean.shape[-1]}"

        # 欧式空间投影
        att_output_euclidean = self.euclidean_proj(att_output_euclidean)  # [B, qN, euclidean_out_dim]

        return (att_output_euclidean, att_weight) if output_attentions else att_output_euclidean

    def linear_focus_cross_attention(self, qs, ks, vs, q_seq_len, kv_seq_len, output_attentions=False, mask=None):
        """线性注意力（手动剥离时间维）"""
        batch_size = qs.size(0)
        # q_seq_len=  qs.size(1)
        qs = qs[..., 1:].view(batch_size, q_seq_len, self.num_heads, self.out_channels)
        ks = ks[..., 1:].view(batch_size, kv_seq_len, self.num_heads, self.out_channels)
        v = vs[..., 1:].view(batch_size, kv_seq_len, self.num_heads, self.out_channels)
        phi_qs = (F.relu(qs) + 1e-6) / (self.norm_scale.abs() + 1e-6)  # [B, N, H, D]
        phi_ks = (F.relu(ks) + 1e-6) / (self.norm_scale.abs() + 1e-6)  # [B, N, H, D]

        phi_qs = self.fp(phi_qs, p=self.power_k)  # [B, N, H, D]
        phi_ks = self.fp(phi_ks, p=self.power_k)  # [B, N, H, D]

        k_transpose_v = torch.einsum('bnhm,bnhd->bhmd', phi_ks, v)  # [B, H, D, D]
        numerator = torch.einsum('bnhm,bhmd->bnhd', phi_qs, k_transpose_v)  # [B, N, H, D]
        denominator = torch.einsum('bnhd,bhd->bnh', phi_qs, torch.einsum('bnhd->bhd', phi_ks))  # [B, N, H]
        denominator = denominator.unsqueeze(-1)  #
        attn_output = numerator / (denominator + 1e-6)  # [B, N, H, D]
        vss = self.v_map_mlp(qs)  # [B, N, H, D]
        attn_output = vss+attn_output  # preserve its rank, [B, N, H, D]

        if self.trans_heads_concat:
            attn_output = self.final_linear(attn_output.reshape(attn_output.size(0), -1, self.num_heads * self.out_channels))
        else:
            attn_output = attn_output.mean(dim=1)

        attn_output_time = ((attn_output ** 2).sum(dim=-1, keepdims=True) + self.manifold.c) ** 0.5
        attn_output = torch.cat([attn_output_time, attn_output], dim=-1)
        att_output_euclidean = self.manifold.logmap0(attn_output) 
        attn_output=att_output_euclidean[..., 1:]
        # attn_output=self.euclidean_proj(attn_output)
        if output_attentions:
            return attn_output, attn_output
        else:
            return attn_output

    def forward(self, query_input, kv_input, output_attentions=False, mask=None,
                q_rot_pos=None, kv_rot_pos=None):
        batch_size = query_input.size(0)
        q_seq_len = query_input.size(1)
        kv_seq_len = kv_input.size(1)
        B = batch_size

        # 验证输入维度
        assert query_input.shape[-1] == self.q_in_channels, f"query_input 维度错误：{query_input.shape}"
        assert kv_input.shape[-1] == self.kv_in_channels, f"kv_input 维度错误：{kv_input.shape}"

        # # 手动拼接时间维并映射到洛伦兹空间
        # query_with_time = torch.cat([torch.ones_like(query_input[..., 0:1]), query_input], dim=-1)
        # query_with_time = self.manifold.expmap0(query_with_time)
        # kv_with_time = torch.cat([torch.ones_like(kv_input[..., 0:1]), kv_input], dim=-1)
        # kv_with_time = self.manifold.expmap0(kv_with_time)

        # 处理掩码
        mask = self.shape_cross_modal_mask(mask, batch_size, self.num_heads, q_seq_len, kv_seq_len)

        # 投影后拆分多头
        query= self.Wq(query_input, x_manifold='euc')
        # query = query_proj.view(B, q_seq_len, self.num_heads, self.out_channels)

        key = self.Wk(kv_input, x_manifold='euc')
        # key = key_proj.view(B, kv_seq_len, self.num_heads, self.out_channels)

        value = self.Wv(kv_input, x_manifold='euc')
        # value = value_proj.view(B, kv_seq_len, self.num_heads, self.out_channels)
  
        # 旋转位置编码
        if q_rot_pos is not None:
            query = self.apply_rotary_embeddings(query, q_rot_pos, query.device)
        if kv_rot_pos is not None:
            key = self.apply_rotary_embeddings(key, kv_rot_pos, key.device)

        # 注意力计算
        if output_attentions:
            if self.attention_type == 'linear_focused':
                attention_output, att_weight = self.linear_focus_cross_attention(
                    query, key, value, q_seq_len, kv_seq_len, output_attentions, mask
                )
            elif self.attention_type == 'full':
                attention_output, att_weight = self.full_cross_attention(
                    query, key, value, q_seq_len, kv_seq_len, output_attentions, mask
                )
            else:
                raise NotImplementedError(f"不支持 {self.attention_type}")
            return attention_output, att_weight
        else:
            if self.attention_type == 'linear_focused':
                return self.linear_focus_cross_attention(query, key, value, q_seq_len, kv_seq_len, output_attentions, mask)
            elif self.attention_type == 'full':
                return self.full_cross_attention(query, key, value, q_seq_len, kv_seq_len, output_attentions, mask)
            else:
                raise NotImplementedError(f"不支持 {self.attention_type}")
# # ------------------------------
# # 测试代码（确保可运行）
# # ------------------------------
# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"运行设备：{device}")

#     # # ------------------------------
#     # # 测试1：单模态洛伦兹多头注意力
#     # # ------------------------------
#     # print("\n" + "="*60)
#     # print("测试1：单模态洛伦兹多头注意力（full模式）")
#     # print("="*60)

#     # # 初始化流形和模型
#     manifold = Lorentz(c=1.0).to(device)
#     # unimodal_config = {
#     #     "manifold": manifold,
#     #     "in_channels": 16,
#     #     "out_channels": 32,
#     #     "num_heads": 4,
#     #     "use_weight": True,
#     #     "attention_type": "full",
#     #     "trans_heads_concat": True,
#     #     "normalize": True
#     # }
#     # unimodal_model = LorentzMultiheadAttention(**unimodal_config).to(device)

#     # # 构造数据
#     batch_size = 2
#     seq_len = 10
#     # total_in_dim = unimodal_config["num_heads"] * unimodal_config["in_channels"]
#     # x = torch.randn(batch_size, seq_len, total_in_dim).to(device)  # [2, 10, 64]

#     # # 构造掩码
#     # mask = torch.zeros(batch_size, seq_len, seq_len, dtype=torch.bool).to(device)
#     # mask[:, :, -3:] = True  # 遮挡后3个位置

#     # # 前向传播
#     # output, attn_weights = unimodal_model(x, x, output_attentions=True, mask=mask)

#     # # 验证输出
#     # print(f"输入形状：{x.shape}")
#     # print(f"输出形状：{output.shape}")  # 期望：[2, 10, 32]
#     # print(f"注意力权重形状：{attn_weights.shape}")  # 期望：[2, 4, 10, 10]

#     # # 验证洛伦兹约束
#     # t = output[..., 0:1]
#     # space = output[..., 1:]
#     # constraint = torch.square(t) - torch.sum(torch.square(space), dim=-1, keepdim=True)
#     # print(f"洛伦兹约束均值（期望≈1.0）：{constraint.mean().item():.4f}")
#     # print(f"被遮挡位置权重均值（期望≈0.0）：{attn_weights[:, :, :, -3:].mean().item():.4f}")

#     # # ------------------------------
#     # # 测试2：跨模态洛伦兹多头注意力
#     # # ------------------------------
#     # print("\n" + "="*60)
#     # print("测试2：跨模态洛伦兹多头注意力（linear_focused模式）")
#     # print("="*60)

#     # 初始化模型
#     cross_config = {
#         "manifold": manifold,
#         "q_in_channels": 12,
#         "kv_in_channels": 18,
#         "out_channels": 512,
#         "num_heads": 2,
#         "use_weight": True,
#         "attention_type": "linear_focused",
#         "trans_heads_concat": True,
#         "normalize": True,
#         "cross_modal_proj": True
#     }
#     cross_model = LorentzCrossModalMultiheadAttentionNewNew(**cross_config).to(device)

#     # 构造跨模态数据
#     q_seq_len = 8
#     kv_seq_len = 77
#     q_input = torch.randn(batch_size, q_seq_len, cross_config["num_heads"] * cross_config["q_in_channels"]).to(device)  # [2, 8, 72]
#     kv_input = torch.randn(batch_size, kv_seq_len, cross_config["num_heads"] * cross_config["kv_in_channels"]).to(device)  # [2, 15, 108]

#     # 构造跨模态掩码
#     cross_mask = torch.zeros(batch_size, q_seq_len, kv_seq_len, dtype=torch.bool).to(device)
#     cross_mask[:, :, -5:] = True  # 遮挡模态B后5个位置

#     # 前向传播
#     cross_output = cross_model(q_input, kv_input, output_attentions=False, mask=cross_mask)

#     # 验证输出
#     print(f"模态A输入形状：{q_input.shape}")
#     print(f"模态B输入形状：{kv_input.shape}")
#     print(f"跨模态输出形状：{cross_output.shape}")  # 期望：[2, 8, 40]

#     # 验证洛伦兹约束
#     t_cross = cross_output[..., 0:1]
#     space_cross = cross_output[..., 1:]
#     cross_constraint = torch.square(t_cross) - torch.sum(torch.square(space_cross), dim=-1, keepdim=True)
#     print(f"跨模态洛伦兹约束均值（期望≈1.0）：{cross_constraint.mean().item():.4f}")
#     print(f"输出时间维均值：{t_cross.mean().item():.4f}")
#     print(f"输出空间维均值：{space_cross.mean().item():.4f}")

#     print("\n所有测试完成！")