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
from ...nn.linear import LorentzLinear, LorentzCLS
from ...nn.conv import LorentzLayerNorm, LorentzActivation, LorentzDropout, LorentzNormalization
from ...manifolds import Lorentz
from ...nn import LResNet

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


import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...nn.linear import LorentzLinear, LorentzCLS
from ...nn.conv import LorentzLayerNorm, LorentzActivation, LorentzDropout, LorentzNormalization
from ...manifolds import Lorentz
from ...nn import LResNet

class LorentzCrossModalMultiheadAttention(nn.Module):
    """
    跨模态洛伦兹多头注意力：Query来自模态A，Key/Value来自模态B。
    支持全注意力和线性聚焦注意力，适配双曲空间跨模态交互。

    Args:
        manifold (Lorentz): 洛伦兹流形对象
        q_in_channels (int): Query模态（A）的输入维度（每个头）
        kv_in_channels (int): Key/Value模态（B）的输入维度（每个头）
        out_channels (int): 输出维度（洛伦兹空间：时间维+空间维，总维度=out_channels）
        num_heads (int): 注意力头数
        use_weight (bool): 是否使用可训练的值投影（Wv）
        power_k (float): 线性聚焦注意力的幂次参数
        attention_type (str): 注意力类型：'full'（全注意力）/'linear_focused'（线性聚焦）
        trans_heads_concat (bool): 多头输出是否拼接后线性变换
        normalize (bool): 是否对Query/Key进行双曲归一化
        cross_modal_proj (bool): 是否为Key/Value添加模态适配投影（处理模态维度差异）
    """
    def __init__(self, manifold: Lorentz, q_in_channels, kv_in_channels, out_channels, num_heads, 
                 use_weight=True, power_k=2.0, attention_type='linear_focused', 
                 trans_heads_concat=False, normalize=False, cross_modal_proj=True):
        super().__init__()
        self.manifold = manifold
        self.q_in_channels = q_in_channels  # Query模态输入维度（每个头）
        self.kv_in_channels = kv_in_channels  # Key/Value模态输入维度（每个头）
        self.out_channels = out_channels  # 输出总维度（洛伦兹空间：t + d，d=out_channels-1）
        self.num_heads = num_heads
        self.use_weight = use_weight
        self.attention_type = attention_type
        self.cross_modal_proj = cross_modal_proj

        # 1. 模态适配：将Query/Key/Value映射到统一的双曲空间维度（每个头的空间维=out_channels-1）
        # Query投影（模态A → 双曲空间查询）
        self.Wq = nn.Linear(
            num_heads * self.q_in_channels,  # 总输入维度=头数×每个头的模态A维度
            num_heads * (self.out_channels - 1)  # 总输出维度=头数×双曲空间空间维
        )
        # Key投影（模态B → 双曲空间键）
        self.Wk = nn.Linear(
            num_heads * self.kv_in_channels,
            num_heads * (self.out_channels - 1)
        )
        # Value投影（模态B → 双曲空间值，可选）
        if use_weight:
            self.Wv = nn.Linear(
                num_heads * self.kv_in_channels,
                num_heads * (self.out_channels - 1)
            )
        
        # 2. 跨模态适配投影（可选：处理模态维度差异导致的分布偏移）
        if self.cross_modal_proj:
            self.k_proj = LorentzLinear(
                manifold, self.out_channels - 1, self.out_channels - 1, manifold,
                bias=True  # 双曲空间线性变换，对齐模态分布
            )
            self.v_proj = LorentzLinear(
                manifold, self.out_channels - 1, self.out_channels - 1, manifold,
                bias=True
            )

        # 3. 注意力缩放与偏置
        self.scale = nn.Parameter(torch.tensor([math.sqrt(num_heads * out_channels)]))
        self.bias = nn.Parameter(torch.zeros(()))

        # 4. 线性聚焦注意力专用层
        if self.attention_type == 'linear_focused':
            self.v_map_mlp = nn.Linear(
                self.out_channels - 1, self.out_channels - 1, bias=True  # 适配跨模态值维度
            )
            self.norm_scale = nn.Parameter(torch.ones(()))
        
        self.power_k = power_k
        self.trans_heads_concat = trans_heads_concat
        
        # 5. 多头融合线性变换
        if self.trans_heads_concat:
            self.final_linear = nn.Linear(
                self.num_heads * self.out_channels,  # 拼接后维度=头数×输出总维度
                self.out_channels - 1  # 最终空间维（后续补充时间维）
            )
        
        self.normalize = normalize

    @staticmethod
    def fp(x, p=2):
        """幂次聚焦变换：增强局部相关性，适配跨模态稀疏交互"""
        norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)
        norm_x_p = torch.norm(x ** p, p=2, dim=-1, keepdim=True)
        return (norm_x / (norm_x_p + 1e-8)) * x ** p

    def project(self, x_space):
        """将空间维向量投影到洛伦兹空间（补充时间维t）"""
        x_time = ((x_space ** 2).sum(dim=-1, keepdims=True) + self.manifold.c) ** 0.5
        return torch.cat([x_time, x_space], dim=-1)  # [B, N, H, out_channels] 或 [B, M, H, out_channels]

    def shape_cross_modal_mask(self, mask, batch_size: int, num_heads: int, q_seq_len: int, kv_seq_len: int):
        """
        跨模态掩码适配：支持Query模态序列长度（q_seq_len）与Key/Value模态序列长度（kv_seq_len）不同
        支持掩码类型：
        - 4维：[B, H, q_seq_len, kv_seq_len]（标准跨模态掩码）
        - 3维：[B, q_seq_len, kv_seq_len]（批次级跨模态掩码）/ [B, H, kv_seq_len]（逐头KV掩码）
        - 2维：[q_seq_len, kv_seq_len]（全局跨模态掩码）/ [B, kv_seq_len]（批次级KV掩码）
        """
        if mask is None:
            return None

        # 4维掩码：直接校验格式
        if mask.dim() == 4:
            if mask.shape == (batch_size, num_heads, q_seq_len, kv_seq_len):
                return mask
            raise ValueError(f"4维掩码需为 [B, H, q_seq_len, kv_seq_len]，当前形状：{mask.shape}")

        # 2维掩码：扩展批次和头维度
        if mask.dim() == 2:
            m, n = mask.shape
            if m == q_seq_len and n == kv_seq_len:
                # 全局跨模态掩码 [qN, kN] → [B, 1, qN, kN]
                return mask.unsqueeze(0).unsqueeze(0)
            elif m == batch_size and n == kv_seq_len:
                # 批次级KV掩码 [B, kN] → [B, 1, 1, kN]
                return mask.unsqueeze(1).unsqueeze(2)
            raise ValueError(f"2维掩码需为 [q_seq_len, kv_seq_len] 或 [B, kv_seq_len]，当前形状：{mask.shape}")

        # 3维掩码：扩展头或序列维度
        if mask.dim() == 3:
            b, m, n = mask.shape
            if b == batch_size and m == q_seq_len and n == kv_seq_len:
                # 批次级跨模态掩码 [B, qN, kN] → [B, 1, qN, kN]
                return mask.unsqueeze(1)
            elif b == batch_size and m == num_heads and n == kv_seq_len:
                # 逐头KV掩码 [B, H, kN] → [B, H, 1, kN]
                return mask.unsqueeze(2)
            raise ValueError(f"3维掩码需为 [B, q_seq_len, kv_seq_len] 或 [B, H, kv_seq_len]，当前形状：{mask.shape}")

        raise ValueError(f"不支持 {mask.dim()} 维掩码，仅支持2/3/4维")

    def apply_rotary_embeddings(self, x, freqs_complex, device):
        """旋转位置编码：分别为Query（模态A）和Key（模态B）添加位置信息（支持不同序列长度）"""
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
        x_rotated = x_complex * freqs_complex
        x_out = torch.view_as_real(x_rotated).reshape(*x.shape)
        return x_out.type_as(x).to(device)

    def full_cross_attention(self, qs, ks, vs, q_seq_len, kv_seq_len, output_attentions=False, mask=None):
        """
        跨模态全注意力：在双曲空间中计算Query（模态A）与Key（模态B）的交互
        输入：qs [B, qN, H, Dk], ks [B, kN, H, Dk], vs [B, kN, H, Dv]
        输出：att_output [B, qN, out_channels]
        """
        # 1. 投影到洛伦兹空间
        qs_lorentz = self.project(qs)  # [B, qN, H, out_channels]
        ks_lorentz = self.project(ks)  # [B, kN, H, out_channels]
        vs_lorentz = self.project(vs)  # [B, kN, H, out_channels]

        # 2. 双曲归一化（可选）
        if self.normalize:
            qs_lorentz = LorentzNormalization(self.manifold)(qs_lorentz)
            ks_lorentz = LorentzNormalization(self.manifold)(ks_lorentz)

        # 3. 跨模态注意力分数计算（洛伦兹内积）
        # 调整维度：[B, H, qN, Dk] × [B, H, Dk, kN] → [B, H, qN, kN]
        qs_trans = qs_lorentz.transpose(1, 2)  # [B, H, qN, out_channels]
        ks_trans = ks_lorentz.transpose(1, 2).transpose(2, 3)  # [B, H, out_channels, kN]
        # 洛伦兹内积：cinner(a, b) = -a0*b0 + a1*b1 + ... + ad*bd
        att_weight = 2 * self.manifold.c + 2 * self.manifold.cinner(qs_trans, ks_trans)  # [B, H, qN, kN]
        att_weight = att_weight / self.scale + self.bias  # 缩放与偏置

        # 4. 跨模态掩码应用
        if mask is not None:
            att_weight = att_weight.masked_fill(mask, -1e18)

        # 5. 权重归一化
        att_weight = F.softmax(att_weight, dim=-1)  # [B, H, qN, kN]

        # 6. 双曲空间聚合（洛伦兹质心）
        vs_trans = vs_lorentz.transpose(1, 2)  # [B, H, kN, out_channels]
        att_output = self.manifold.lorentzian_centroid(vs_trans, att_weight)  # [B, H, qN, out_channels]
        att_output = att_output.transpose(1, 2)  # [B, qN, H, out_channels]

        # 7. 多头融合
        if self.trans_heads_concat:
            # 拼接多头：[B, qN, H*out_channels] → 线性变换到空间维 → 投影回双曲空间
            att_output_flat = att_output.reshape(att_output.size(0), att_output.size(1), -1)  # [B, qN, H*out_channels]
            att_output_space = self.final_linear(att_output_flat)  # [B, qN, out_channels-1]
            att_output = self.project(att_output_space)  # [B, qN, out_channels]
        else:
            # 多头平均（双曲质心）
            att_output = self.manifold.lorentzian_centroid(att_output, dim=2)  # [B, qN, out_channels]

        if output_attentions:
            return att_output, att_weight
        return att_output

    def linear_focus_cross_attention(self, qs, ks, vs, q_seq_len, kv_seq_len, output_attentions=False, mask=None):
        """
        跨模态线性聚焦注意力：低复杂度跨模态交互（O(qN·D + kN·D)）
        输入：qs [B, qN, H, Dk], ks [B, kN, H, Dk], vs [B, kN, H, Dv]
        输出：att_output [B, qN, out_channels]
        """
        # 1. 跨模态适配投影（可选）
        if self.cross_modal_proj:
            ks = self.k_proj(ks)  # [B, kN, H, Dk]
            vs = self.v_proj(vs)  # [B, kN, H, Dv]

        # 2. 聚焦变换（增强跨模态相关性）
        phi_qs = (F.relu(qs) + 1e-8) / (self.norm_scale.abs() + 1e-8)  # [B, qN, H, Dk]
        phi_ks = (F.relu(ks) + 1e-8) / (self.norm_scale.abs() + 1e-8)  # [B, kN, H, Dk]
        phi_qs = self.fp(phi_qs, p=self.power_k)
        phi_ks = self.fp(phi_ks, p=self.power_k)

        # 3. 线性聚合（避免 pairwise 计算）
        # 键-值映射：[B, H, Dk, Dv] = 平均(phi_ks ⊗ vs)
        k_transpose_v = torch.einsum('bkhmd,bkhmv->bhdv', phi_ks, vs) / kv_seq_len  # [B, H, Dk, Dv]
        # 查询-键值映射：[B, qN, H, Dv] = phi_qs × k_transpose_v
        numerator = torch.einsum('bqhmd,bhdv->bqhv', phi_qs, k_transpose_v)  # [B, qN, H, Dv]
        # 归一化项：[B, qN, H] = phi_qs × 平均(phi_ks)
        phi_ks_mean = torch.einsum('bkhmd->bhd', phi_ks) / kv_seq_len  # [B, H, Dk]
        denominator = torch.einsum('bqhmd,bhd->bqh', phi_qs, phi_ks_mean)  # [B, qN, H]
        denominator = denominator.unsqueeze(-1) + 1e-8  # [B, qN, H, 1]

        # 4. 跨模态掩码应用（对KV序列掩码）
        if mask is not None:
            # 掩码形状：[B, H, qN, kN] → 压缩为 [B, H, qN, 1]（对KV维度求和掩码）
            if mask.dim() == 4:
                mask = mask.sum(dim=-1, keepdim=True) > 0  # [B, H, qN, 1]
            numerator = numerator.masked_fill(mask.transpose(1, 2), 0.0)
            denominator = denominator.masked_fill(mask.transpose(1, 2), 1e-8)

        # 5. 注意力输出与残差增强
        att_output = numerator / denominator  # [B, qN, H, Dv]
        vss = self.v_map_mlp(vs)  # [B, kN, H, Dv]
        vss_mean = torch.einsum('bkhmv->bqhv', vss) / kv_seq_len  # 跨KV序列平均，适配Query长度
        att_output = att_output + vss_mean  # [B, qN, H, Dv]

        # 6. 多头融合与双曲投影
        if self.trans_heads_concat:
            att_output_flat = att_output.reshape(att_output.size(0), att_output.size(1), -1)  # [B, qN, H*Dv]
            att_output_space = self.final_linear(att_output_flat)  # [B, qN, out_channels-1]
        else:
            att_output_space = att_output.mean(dim=2)  # [B, qN, Dv]（多头平均）
        att_output = self.project(att_output_space)  # [B, qN, out_channels]

        if output_attentions:
            return att_output, att_output  # 线性聚焦模式无显式权重，返回输出占位
        return att_output

    def forward(self, query_input, kv_input, output_attentions=False, mask=None, 
                q_rot_pos=None, kv_rot_pos=None):
        """
        前向传播：跨模态注意力计算
        Args:
            query_input (Tensor): Query模态输入（模态A）→ [B, q_seq_len, total_q_dim]，total_q_dim = num_heads × q_in_channels
            kv_input (Tensor): Key/Value模态输入（模态B）→ [B, kv_seq_len, total_kv_dim]，total_kv_dim = num_heads × kv_in_channels
            output_attentions (bool): 是否返回注意力权重
            mask (Tensor): 跨模态掩码（支持2/3/4维）
            q_rot_pos (Tensor): Query模态旋转位置编码
            kv_rot_pos (Tensor): Key模态旋转位置编码
        Returns:
            final_output (Tensor): 跨模态注意力输出 → [B, q_seq_len, out_channels]
            att_weight (Tensor, optional): 注意力权重 → [B, H, q_seq_len, kv_seq_len]
        """
        batch_size = query_input.size(0)
        q_seq_len = query_input.size(1)  # Query模态序列长度
        kv_seq_len = kv_input.size(1)    # Key/Value模态序列长度

        # 1. 掩码适配（跨模态专用）
        mask = self.shape_cross_modal_mask(mask, batch_size, self.num_heads, q_seq_len, kv_seq_len)

        # 2. Query/Key/Value线性投影与维度拆分（多头）
        # Query：[B, qN, H×q_in] → [B, qN, H, Dk]（Dk=out_channels-1）
        query = self.Wq(query_input).view(batch_size, q_seq_len, self.num_heads, self.out_channels - 1)
        # Key：[B, kN, H×kv_in] → [B, kN, H, Dk]
        key = self.Wk(kv_input).view(batch_size, kv_seq_len, self.num_heads, self.out_channels - 1)
        # Value：[B, kN, H×kv_in] → [B, kN, H, Dv]（Dv=out_channels-1）
        if self.use_weight:
            value = self.Wv(kv_input).view(batch_size, kv_seq_len, self.num_heads, self.out_channels - 1)
        else:
            # 不使用额外投影：直接拆分输入维度
            value = kv_input.view(batch_size, kv_seq_len, self.num_heads, self.kv_in_channels)

        # 3. 旋转位置编码（分别适配两种模态）
        if q_rot_pos is not None:
            query = self.apply_rotary_embeddings(query, q_rot_pos, query.device)
        if kv_rot_pos is not None:
            key = self.apply_rotary_embeddings(key, kv_rot_pos, key.device)

        # 4. 跨模态注意力计算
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

        return (attention_output, att_weight) if output_attentions else attention_output


# 配套跨模态编码器（可选）
class LCrossModalEncoder(nn.Module):
    """跨模态洛伦兹编码器：堆叠跨模态注意力层，支持模态内残差与双曲正则化"""
    def __init__(self, manifold: Lorentz, q_in_channels, kv_in_channels, hidden_channels, 
                 num_layers=2, num_heads=1, dropout=0.5, use_residual=True, use_weight=True,
                 attention_type='linear_focused', trans_heads_concat=True, add_positional_encoding=True):
        super().__init__()
        self.manifold = manifold
        self.q_in_channels = q_in_channels
        self.kv_in_channels = kv_in_channels
        self.hidden_channels = hidden_channels  # 注意力输出维度
        self.num_layers = num_layers
        self.num_heads = num_heads

        # 模态输入投影（将原始模态维度映射到多头输入维度）
        self.q_proj = LorentzLinear(
            manifold, q_in_channels, num_heads * q_in_channels, manifold, x_manifold='euc'
        )
        self.kv_proj = LorentzLinear(
            manifold, kv_in_channels, num_heads * kv_in_channels, manifold, x_manifold='euc'
        )

        # 跨模态注意力层堆叠
        self.attn_layers = nn.ModuleList([
            LorentzCrossModalMultiheadAttention(
                manifold=manifold,
                q_in_channels=q_in_channels,
                kv_in_channels=kv_in_channels,
                out_channels=hidden_channels,
                num_heads=num_heads,
                use_weight=use_weight,
                attention_type=attention_type,
                trans_heads_concat=trans_heads_concat,
                cross_modal_proj=True
            ) for _ in range(num_layers)
        ])

        # 双曲正则化与残差
        self.layer_norms = nn.ModuleList([
            LorentzLayerNorm(manifold, hidden_channels) for _ in range(num_layers)
        ])
        self.dropout = LorentzDropout(manifold, dropout)
        self.activation = LorentzActivation(manifold, activation=F.relu)
        self.residual = LResNet(manifold) if use_residual else None

        # 位置编码（可选）
        self.add_pos_enc = add_positional_encoding
        self.q_pos_enc = LorentzLinear(manifold, q_in_channels, hidden_channels, manifold)
        self.kv_pos_enc = LorentzLinear(manifold, kv_in_channels, hidden_channels, manifold)

    def forward(self, q_input, kv_input, mask=None):
        """
        Args:
            q_input (Tensor): 原始Query模态输入 → [B, qN, q_in_channels]
            kv_input (Tensor): 原始Key/Value模态输入 → [B, kN, kv_in_channels]
            mask (Tensor): 跨模态掩码
        Returns:
            output (Tensor): 编码后输出 → [B, qN, hidden_channels]
        """
        # 1. 原始模态维度映射到多头输入维度
        q = self.q_proj(q_input)  # [B, qN, H×q_in]
        kv = self.kv_proj(kv_input)  # [B, kN, H×kv_in]

        # 2. 位置编码（双曲空间）
        if self.add_pos_enc:
            q_pos = self.q_pos_enc(q_input)  # [B, qN, hidden_channels]
            kv_pos = self.kv_pos_enc(kv_input)  # [B, kN, hidden_channels]
            q = self.residual(q, 0.1 * q_pos)  # 残差添加位置编码
            kv = self.residual(kv, 0.1 * kv_pos)

        # 3. 堆叠跨模态注意力
        for i, (attn, ln) in enumerate(zip(self.attn_layers, self.layer_norms)):
            residual = q
            q = attn(q, kv, mask=mask)  # [B, qN, hidden_channels]
            if self.residual is not None:
                q = self.residual(q, residual)
            q = ln(q)
            q = self.activation(q)
            q = self.dropout(q, training=self.training)

        return q

# class LTransEncoder(nn.Module):
#     def __init__(self, manifold_in: Lorentz, manifold_hidden: Lorentz, manifold_out: Lorentz, in_channels, hidden_channels, num_layers=2, num_heads=1,
#                  dropout=0.5, use_bn=True, use_residual=True, use_weight=True, use_act=True, add_positional_encoding=True, attention_type='linear focused', trans_heads_concat=True, device='cpu'):
#         super().__init__()
#         self.manifold_in = manifold_in
#         self.manifold_hidden = manifold_hidden
#         self.manifold_out = manifold_out
        
#         self.in_channels = in_channels
#         self.hidden_channels = hidden_channels
#         self.num_layers = num_layers
#         self.num_heads = num_heads
#         self.dropout_rate = dropout
#         self.use_bn = use_bn
#         self.residual = use_residual
#         self.use_act = use_act
#         self.use_weight = use_weight

#         self.convs = nn.ModuleList()
#         self.fcs = nn.ModuleList()
#         self.bns = nn.ModuleList()

#         self.fcs.append(LorentzLinear(self.manifold_in, self.in_channels, self.hidden_channels, self.manifold_hidden))
#         self.bns.append(LorentzLayerNorm(self.manifold_hidden, self.hidden_channels))

#         self.add_pos_enc = add_positional_encoding
#         self.positional_encoding = LorentzLinear(self.manifold_in, self.in_channels, self.hidden_channels, self.manifold_hidden)
#         self.epsilon = torch.tensor([1.0], device=device)

#         for i in range(self.num_layers):
#             self.convs.append(
#                 LorentzMultiheadAttention(self.manifold_hidden, self.hidden_channels, self.hidden_channels, num_heads=self.num_heads, use_weight=self.use_weight, attention_type=attention_type, trans_heads_concat=trans_heads_concat))
#             self.bns.append(LorentzLayerNorm(self.manifold_hidden, self.hidden_channels))

#         self.dropout = LorentzDropout(self.manifold_hidden, self.dropout_rate)
#         self.activation = LorentzActivation(self.manifold_hidden, activation=F.relu)

#         self.fcs.append(LorentzLinear(self.manifold_hidden, self.hidden_channels, self.hidden_channels, self.manifold_out))

#         self.residual = LResNet(self.manifold_hidden)

#     def forward(self, x_input):
#         layer_ = []
#         x = self.fcs[0](x_input, x_manifold='euc')
#         if self.add_pos_enc:
#             x_pos = self.positional_encoding(x_input, x_manifold='euc')
#             x = self.residual(x, self.epsilon*x_pos)
#         if self.use_bn:
#             x = self.bns[0](x)
#         if self.use_act:
#             x = self.activation(x)
#         x = self.dropout(x, training=self.training)
#         layer_.append(x)

#         for i, conv in enumerate(self.convs):
#             x = conv(x, x)
#             if self.residual:
#                 x = self.residual(x, layer_[i])
#             if self.use_bn:
#                 x = self.bns[i + 1](x)
#             if self.use_act:
#                 x = self.activation(x)
#             # # x = self.dropout(x, training=self.training)
#             layer_.append(x)

#         x = self.fcs[-1](x)
#         return x

#     def get_attentions(self, x):
#         layer_, attentions = [], []
#         x = self.fcs[0](x)
#         if self.use_bn:
#             x = self.bns[0](x)
#         x = self.activation(x)
#         layer_.append(x)
#         for i, conv in enumerate(self.convs):
#             x, attn = conv(x, x, output_attn=True)
#             attentions.append(attn)
#             if self.residual:
#                 x = self.residual(x, layer_[i])
#             if self.use_bn:
#                 x = self.bns[i + 1](x)
#             layer_.append(x)
#         return torch.stack(attentions, dim=0)  # [layer num, N, N]
