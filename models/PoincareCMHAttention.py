import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

# 请确保这些路径与你项目中的实际路径一致
from models.hypercore.manifolds import PoincareBall,Lorentz
from models.hypercore.nn import PoincareLinear


class PoincareCMHAttentionV1(nn.Module):
    """
    基于 Poincaré 球流形的跨模态注意力机制
    实现文本信息 (condition_tensor, text_condition_tensor) 和行为信息 (input_tensor) 的交互
    """
    def __init__(self, latent_dim, text_latent_dim, num_heads=6, dropout=0.0, c=1.0):
        super().__init__()
        self.num_head = num_heads
        self.c = c  # Poincaré 流形曲率参数

        # 初始化 Poincaré 流形
        self.manifold = PoincareBall(c=self.c)

        # 欧几里得空间投影层 (用于初始特征提取)
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

        # Query 投影
        self.query_euclidean = nn.Linear(latent_dim, latent_dim)

        # 行为信息 (token-level) 的 key/value 投影
        self.kv_linear_behavior = PoincareLinear(self.manifold, self.c, text_latent_dim, latent_dim)

        # 句子级文本的 key/value 投影
        self.kv_linear_sentence = PoincareLinear(self.manifold, self.c, text_latent_dim, latent_dim)

        # 输出投影 (Poincaré -> Euclidean)
        self.out_projection = nn.Linear(latent_dim, latent_dim)

        self.dropout = nn.Dropout(dropout)
        self.alpha = nn.Parameter(torch.ones(1))  # 句子级和token级注意力权重

        self.head_dim = latent_dim // num_heads
        self.scale = nn.Parameter(torch.ones(1))  # 可学习的缩放参数

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        """
        Args:
            input_tensor: 行为信息 (B, T, D) - motion/behavior features
            condition_tensor: 文本信息 token 级别 (B, N, D) - word-level text features
            text_condition_tensor: 句子级文本 (B, 1, D) - sentence-level text embedding
        Returns:
            out: 融合后的特征 (B, T, D)
        """
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H

        # 归一化输入
        input_normed = self.norm(input_tensor)
        condition_normed = self.text_norm(condition_tensor)
        text_cond_normed = self.text_norm(text_condition_tensor)

        # === Stage 1: 句子级交互 (Sentence-level interaction) ===
        # 使用 Poincaré 距离计算注意力
        # 将 query 投影到 Poincaré 空间
        q1 = self.query_euclidean(input_normed).view(B, T, H, head_dim)

        # 将句子级文本投影到 Poincaré 空间
        k1_poincare = self.kv_linear_sentence(text_cond_normed)  # (B, 1, D)
        v1_poincare = self.kv_linear_sentence(text_cond_normed)   # (B, 1, D)

        # 在 Poincaré 空间中计算注意力分数
        # 使用 mobius_add 将 query 和 key 结合
        q1_poincare = q1.view(B, T, D).unsqueeze(2).expand(-1, -1, 1, -1)  # (B, T, 1, D)

        # 计算 Poincaré 距离作为注意力分数
        dist_scores = -self.manifold.dist(q1_poincare, k1_poincare.unsqueeze(1), self.c).squeeze(-1)  # (B, T)
        dist_scores = dist_scores / self.scale.exp()

        # Softmax 归一化
        attn1 = F.softmax(dist_scores, dim=-1).unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1)

        # 使用加权中点聚合 value
        v1_expanded = v1_poincare.unsqueeze(1).expand(-1, T, -1, -1)  # (B, T, 1, D)
        y1 = self.manifold.weighted_midpoint_bmm(v1_expanded.view(B, T, D), attn1.squeeze(-1).squeeze(-1), self.c)  # (B, T, D)

        # === Stage 2: Token级交互 (Token-level interaction) ===
        # 使用 Poincaré 空间计算 token 级别的注意力
        query = self.query_euclidean(input_normed).view(B, T, H, head_dim)  # (B, T, H, hd)

        # 将行为条件投影到 Poincaré 空间
        kv_behavior = self.kv_linear_behavior(condition_normed)  # (B, N, D)

        # 计算 Poincaré 距离矩阵
        query_poincare = query.view(B, T, D).unsqueeze(2)  # (B, T, 1, D)
        key_poincare = kv_behavior.unsqueeze(1)  # (B, 1, N, D)

        # 计算注意力分数
        key_scores = -self.manifold.dist(query_poincare, key_poincare, self.c)  # (B, T, N)
        key_scores = key_scores / self.scale.exp()

        # Softmax over key dimension
        attn2 = F.softmax(key_scores, dim=-1)  # (B, T, N)

        # 使用加权中点聚合
        y = self.manifold.weighted_midpoint_bmm(kv_behavior, attn2, self.c)  # (B, T, D)

        # === 融合两个阶段的输出 ===
        # 将 Poincaré 空间的输出转换回欧几里得空间 (通过投影)
        y1_euclidean = self.out_projection(y1)
        y_euclidean = self.out_projection(y)

        # 加权融合
        out = self.alpha * y1_euclidean + (1 - self.alpha) * y_euclidean

        return out


class PoincareCMHAttentionV2(nn.Module):
    """
    基于 Poincaré 球流形的跨模态注意力机制 V2
    混合欧几里得和 Poincaré 空间操作，更稳定
    """
    def __init__(self, latent_dim, text_latent_dim, num_heads=6, dropout=0.0, c=1.0):
        super().__init__()
        self.num_head = num_heads
        self.c = c

        # 初始化 Poincaré 流形
        self.manifold = PoincareBall(c=self.c)

        # 归一化层
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

        # 欧几里得空间的投影层
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key_text = nn.Linear(text_latent_dim, latent_dim)
        self.value_text = nn.Linear(text_latent_dim, latent_dim)
        self.key_sentence = nn.Linear(text_latent_dim, latent_dim)
        self.value_sentence = nn.Linear(text_latent_dim, latent_dim)

        # Poincaré 空间投影
        self.to_poincare = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)
        self.from_poincare = nn.Linear(latent_dim, latent_dim)

        self.dropout = nn.Dropout(dropout)
        self.alpha = nn.Parameter(torch.ones(1))

        self.head_dim = latent_dim // num_heads
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H

        # 归一化
        input_normed = self.norm(input_tensor)
        condition_normed = self.text_norm(condition_tensor)
        text_cond_normed = self.text_norm(text_condition_tensor)

        # === Stage 1: 句子级注意力 ===
        # Euclidean attention
        q1 = self.query(input_normed).view(B, T, H, head_dim)
        k1 = self.key_sentence(text_cond_normed).view(B, 1, H, head_dim)
        v1 = self.value_sentence(text_cond_normed).view(B, 1, H, head_dim)

        attn1_euclidean = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale.exp()
        attn1 = F.softmax(attn1_euclidean, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)

        # === Stage 2: Token级注意力 (Poincaré) ===
        # 投影到 Poincaré 空间
        q_poincare = self.to_poincare(self.query(input_normed))
        kv_poincare = self.to_poincare(self.key_text(condition_normed))

        # Poincaré 距离注意力
        q_exp = q_poincare.unsqueeze(2)  # (B, T, 1, D)
        k_exp = kv_poincare.unsqueeze(1)  # (B, 1, N, D)

        dist_scores = -self.manifold.dist(q_exp, k_exp, self.c)  # (B, T, N)
        attn2 = F.softmax(dist_scores / self.scale.exp(), dim=-1)

        # 加权中点
        y = self.manifold.weighted_midpoint_bmm(kv_poincare, attn2, self.c)
        y = self.from_poincare(y)

        # === 融合 ===
        out = self.alpha * y1 + (1 - self.alpha) * y

        return out


class PoincareCMHAttentionV3(nn.Module):
    """
    基于 Poincaré 球流形的跨模态注意力机制 V3
    核心思想：将行为特征(input_tensor)、文本特征(condition_tensor)、句子级文本(text_condition_tensor)
    在双曲空间中进行对齐，然后映射回欧式空间输出
    """
    def __init__(self, latent_dim, text_latent_dim, num_heads=6, dropout=0.0, c=1.0):
        super().__init__()
        self.num_head = num_heads=6
        self.c = c  # Poincaré 流形曲率参数

        # 初始化 Poincaré 流形
        self.manifold = PoincareBall(c=self.c)

        # 归一化层
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

        self.head_dim = head_dim = latent_dim // num_heads
        self.scale = nn.Parameter(torch.ones(1))

        # === 投影到 Poincaré 空间 ===
        # 行为特征 input_tensor 的投影
        self.input_to_poincare = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)

        # 文本特征 condition_token 的投影
        self.condition_to_poincare = PoincareLinear(self.manifold, self.c, text_latent_dim, latent_dim)

        # 句子级文本 text_condition_tensor 的投影
        self.sentence_to_poincare = PoincareLinear(self.manifold, self.c, text_latent_dim, latent_dim)

        # === 在 Poincaré 空间中的 Query/Key/Value 投影 ===
        # 使用 Poincaré 空间中的线性层
        self.query_poincare = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)
        self.key_poincare = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)
        self.value_poincare = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)

        # === 对齐投影层 (用于跨模态对齐) ===
        # 将不同模态的特征映射到共享的 Poincaré 空间
        self.align_input = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)
        self.align_condition = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)
        self.align_sentence = PoincareLinear(self.manifold, self.c, latent_dim, latent_dim)

        # === 融合门控机制 ===
        self.fusion_gate = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.Sigmoid()
        )

        # === 输出投影 (Poincaré -> Euclidean) ===
        self.out_projection = nn.Linear(latent_dim, latent_dim)

        self.dropout = nn.Dropout(dropout)

        # 可学习的融合权重
        self.alpha = nn.Parameter(torch.ones(1))  # 句子级注意力权重

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        """
        Args:
            input_tensor: 行为信息 (B, T, D) - motion/behavior features
            condition_tensor: 文本信息 token 级别 (B, N, D_text) - word-level text features
            text_condition_tensor: 句子级文本 (B, 1, D_text) - sentence-level text embedding
        Returns:
            out: 融合后的特征 (B, T, D)
        """
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = self.head_dim

        # 归一化输入
        input_normed = self.norm(input_tensor)  # (B, T, D)
        condition_normed = self.text_norm(condition_tensor)  # (B, N, D_text)
        text_cond_normed = self.text_norm(text_condition_tensor)  # (B, 1, D_text)

        # === Stage 1: 将三种特征映射到 Poincaré 空间 ===
        # 行为特征 -> Poincaré
        input_poincare = self.input_to_poincare(input_normed)  # (B, T, D)

        # 文本特征 -> Poincaré
        condition_poincare = self.condition_to_poincare(condition_normed)  # (B, N, D)

        # 句子级文本 -> Poincaré
        sentence_poincare = self.sentence_to_poincare(text_cond_normed)  # (B, 1, D)

        # === Stage 2: 在 Poincaré 空间中进行跨模态对齐 ===
        # 对齐到共享的 Poincaré 空间
        aligned_input = self.align_input(input_poincare)  # (B, T, D)
        aligned_condition = self.align_condition(condition_poincare)  # (B, N, D)
        aligned_sentence = self.align_sentence(sentence_poincare)  # (B, 1, D)

        # 计算对齐损失（使用 Poincaré 距离作为相似度度量）
        # 对齐 input 和 condition
        input_exp = aligned_input.unsqueeze(2)  # (B, T, 1, D)
        condition_exp = aligned_condition.unsqueeze(1)  # (B, 1, N, D)

        # 计算 token 级别的对齐注意力
        align_scores = -self.manifold.dist(input_exp, condition_exp)  # (B, T, N)
        align_attn = F.softmax(align_scores / self.scale.exp(), dim=-1)  # (B, T, N)

        # 使用 Poincaré 加权中点聚合
        aligned_condition_pooled = self.manifold.weighted_midpoint_bmm(
            aligned_condition, align_attn, self.c
        )  # (B, T, D)

        # 对齐 input 和 sentence
        align_sentence_scores = -self.manifold.dist(
            aligned_input, aligned_sentence.expand(-1, T, -1)
        )  # (B, T)
        align_sentence_attn = F.softmax(align_sentence_scores / self.scale.exp(), dim=-1)  # (B, T)

        aligned_sentence_pooled = self.manifold.weighted_midpoint_bmm(
            aligned_sentence.expand(-1, T, -1),
            align_sentence_attn,
            self.c
        )  # (B, T, D)

        # === Stage 5: 融合所有特征 ===
        aligned_condition_pooled = self.out_projection(aligned_condition_pooled)
        aligned_sentence_pooled = self.out_projection(aligned_sentence_pooled)

        # 门控融合
        fused = self.alpha  * aligned_condition_pooled + (1 - self.alpha ) * aligned_sentence_pooled

        return fused


class PoincareCMHAttentionV4(nn.Module):
    """
    基于官方 Poincaré 球流形的跨模态注意力机制 V4 (从原代码中的 V3 衍生)
    完全兼容官方 PoincareBall 的 Stereographic 运算及 batch matmul 机制
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.0, c=1.0):
        super().__init__()
        num_heads=6
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.c = c
        
        # 初始化官方的 Poincare 流形
        self.manifold = PoincareBall(c=c)

        # 归一化层
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        
        # 缩放参数，使用 1/sqrt(head_dim) 进行初始化有助于防止 Softmax 饱和
        self.scale = nn.Parameter(torch.ones(1) * (self.head_dim ** -0.5))

        # === 投影层 (使用官方 PoincareLinear) ===
        # 将 768 和 256 维的输入全部映射到统一的 768 维 Poincare 空间
        self.input_to_p = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.cond_to_p = PoincareLinear(self.manifold, c, text_latent_dim, latent_dim)
        self.sent_to_p = PoincareLinear(self.manifold, c, text_latent_dim, latent_dim)

        # === Q/K/V 投影 ===
        self.q_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.k_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.v_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)

        # === 输出与融合 ===
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.alpha = nn.Parameter(torch.ones(1) * 0.5)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        """
        输入尺寸预设:
        input_tensor: [B, T, D]
        condition_tensor: [B, N, D_text]
        text_condition_tensor: [B, 1, D_text]
        """
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_heads
        d_k = self.head_dim

        # 1. 映射到 Poincaré 空间
        x_p = self.input_to_p(self.norm(input_tensor))      # (B, T, D)
        c_p = self.cond_to_p(self.text_norm(condition_tensor)) # (B, N, D)
        s_p = self.sent_to_p(self.text_norm(text_condition_tensor)) # (B, 1, D)

        # 2. 多头拆分与展平
        # 将 (B, SeqLen, H * d_k) 转换为 (B * H, SeqLen, d_k)
        q = self.q_proj(x_p).view(B, T, H, d_k).transpose(1, 2).reshape(B * H, T, d_k)
        k = self.k_proj(c_p).view(B, N, H, d_k).transpose(1, 2).reshape(B * H, N, d_k)
        v = self.v_proj(c_p).view(B, N, H, d_k).transpose(1, 2).reshape(B * H, N, d_k)

        # 3. Token-level Attention (在 B*H 维度上并行)
        # q_exp: (B*H, T, 1, d_k), k_exp: (B*H, 1, N, d_k)
        dist_sq = self.manifold.sqdist(q.unsqueeze(2), k.unsqueeze(1), dim=-1)
        # 取平方根得到真实距离
        dist = dist_sq.clamp_min(1e-10).sqrt()
        
        attn_weights = F.softmax(-dist / torch.exp(self.scale), dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 聚合
        attn_out_p = self.manifold.weighted_midpoint_bmm(v, attn_weights, dim=-1) 
        
        # 还原多头维度: (B*H, T, d_k) -> (B, H, T, d_k) -> (B, T, D)
        aligned_cond_pooled = attn_out_p.view(B, H, T, d_k).transpose(1, 2).reshape(B, T, D)

        # 4. Sentence-level Attention
        # 将句子特征展平到多头空间 (B*H, 1, d_k)
        s_p_h = s_p.view(B, 1, H, d_k).transpose(1, 2).reshape(B * H, 1, d_k)
        
        # 构建一个全为 1 的 weight 矩阵 (B*H, T, 1) 给官方函数使用。
        sent_weights = torch.ones(B * H, T, 1, device=q.device, dtype=q.dtype)
        
        # 聚合
        aligned_sent_p = self.manifold.weighted_midpoint_bmm(s_p_h, sent_weights, dim=-1)
        aligned_sent_pooled = aligned_sent_p.view(B, H, T, d_k).transpose(1, 2).reshape(B, T, D)

        # 5. 欧式空间融合
        e_cond = self.out_projection(self.manifold.logmap0(aligned_cond_pooled))
        e_sent = self.out_projection(self.manifold.logmap0(aligned_sent_pooled))

        # 最终线性融合
        fused = self.alpha * e_cond + (1.0 - self.alpha) * e_sent

        return fused



class PoincareCMHAttentionV5(nn.Module):
    """
    基于官方 Poincaré 球流形的跨模态注意力机制 V5
    核心逻辑：仅实现行为特征 (input_tensor) 与句子级全局文本 (text_condition_tensor) 的双曲交互
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.c = c
        
        # 初始化官方的 Poincare 流形
        self.manifold = PoincareBall(c=c)

        # 归一化层
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        
        # 缩放参数，用于防止 Softmax 饱和
        self.scale = nn.Parameter(torch.ones(1) * (self.head_dim ** -0.5))

        # === 投影层 (使用 PoincareLinear 保证线性变换在流形内) ===
        self.input_to_p = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.sent_to_p = PoincareLinear(self.manifold, c, text_latent_dim, latent_dim)

        # === Q/V 投影 (针对全局交互简化) ===
        self.q_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.v_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)

        # === 输出投影 ===
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        """
        Args:
            input_tensor: (B, T, D) - 行为序列
            condition_tensor: (B, N, D_text) - Token级文本 (V5中不使用)
            text_condition_tensor: (B, 1, D_text) - 句子级全局文本
        """
        B, T, D = input_tensor.shape
        H = self.num_heads
        d_k = self.head_dim

        # 1. 映射到 Poincaré 空间
        x_p = self.input_to_p(self.norm(input_tensor))       # (B, T, D)
        s_p = self.sent_to_p(self.text_norm(text_condition_tensor)) # (B, 1, D)

        # 2. 多头拆分与展平
        # q: 每一帧动作的 Query -> (B * H, T, d_k)
        q = self.q_proj(x_p).view(B, T, H, d_k).transpose(1, 2).reshape(B * H, T, d_k)
        
        # s: 全局文本的语义中心 -> (B * H, 1, d_k)
        s = self.v_proj(s_p).view(B, 1, H, d_k).transpose(1, 2).reshape(B * H, 1, d_k)

        # 3. 计算双曲距离权重 (Sentence-level Attention)
        # q_exp: (B*H, T, 1, d_k), s_exp: (B*H, 1, 1, d_k)
        # 计算每一帧动作与全局文本锚点之间的庞加莱距离
        dist_sq = self.manifold.sqdist(q.unsqueeze(2), s.unsqueeze(1), dim=-1)
        dist = dist_sq.clamp_min(1e-10).sqrt() # (B*H, T, 1)
        
        # 距离越近，权重越大
        attn_weights = F.softmax(-dist / torch.exp(self.scale), dim=-1) # (B*H, T, 1)
        attn_weights = self.dropout(attn_weights)

        # 4. 双曲空间加权中点聚合 (Weighted Midpoint)
        # 每一帧动作根据与全局语义的匹配度，吸收全局文本特征
        # s 被视为 Value，根据 attn_weights 在流形上聚合
        aligned_sent_p = self.manifold.weighted_midpoint_bmm(s, attn_weights, dim=-1) # (B*H, T, d_k)
        
        # 5. 还原多头并投影回欧式空间输出
        aligned_sent_pooled = aligned_sent_p.view(B, H, T, d_k).transpose(1, 2).reshape(B, T, D)
        
        # Logmap0 将庞加莱球点转回欧式切空间
        fused = self.out_projection(self.manifold.logmap0(aligned_sent_pooled))

        return fused
    
class PoincareCMHAttentionV6(nn.Module):
    """
    基于官方 Poincaré 球流形的跨模态注意力机制 V4 (从原代码中的 V3 衍生)
    完全兼容官方 PoincareBall 的 Stereographic 运算及 batch matmul 机制
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.0, c=1.0):
        super().__init__()
        num_heads=6
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.c = c
        
        # 初始化官方的 Poincare 流形
        self.manifold = PoincareBall(c=c)

        # 归一化层
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        
        # 缩放参数，使用 1/sqrt(head_dim) 进行初始化有助于防止 Softmax 饱和
        self.scale = nn.Parameter(torch.ones(1) * (self.head_dim ** -0.5))

        # === 投影层 (使用官方 PoincareLinear) ===
        # 将 768 和 256 维的输入全部映射到统一的 768 维 Poincare 空间
        self.input_to_p = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.cond_to_p = PoincareLinear(self.manifold, c, text_latent_dim, latent_dim)
        self.sent_to_p = PoincareLinear(self.manifold, c, text_latent_dim, latent_dim)

        # === Q/K/V 投影 ===
        self.q_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.k_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)
        self.v_proj = PoincareLinear(self.manifold, c, latent_dim, latent_dim)

        # === 输出与融合 ===
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.alpha = nn.Parameter(torch.ones(1) * 0.5)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        """
        输入尺寸预设:
        input_tensor: [B, T, D]
        condition_tensor: [B, N, D_text]
        text_condition_tensor: [B, 1, D_text]
        """
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_heads
        d_k = self.head_dim

        # 1. 映射到 Poincaré 空间
        x_p = self.input_to_p(self.norm(input_tensor))      # (B, T, D)
        c_p = self.cond_to_p(self.text_norm(condition_tensor)) # (B, N, D)
        s_p = self.sent_to_p(self.text_norm(text_condition_tensor)) # (B, 1, D)

        # 2. 多头拆分与展平
        # 将 (B, SeqLen, H * d_k) 转换为 (B * H, SeqLen, d_k)
        q = self.q_proj(x_p).view(B, T, H, d_k).transpose(1, 2).reshape(B * H, T, d_k)
        k = self.k_proj(c_p).view(B, N, H, d_k).transpose(1, 2).reshape(B * H, N, d_k)
        v = self.v_proj(c_p).view(B, N, H, d_k).transpose(1, 2).reshape(B * H, N, d_k)

        # 3. Token-level Attention (在 B*H 维度上并行)
        # q_exp: (B*H, T, 1, d_k), k_exp: (B*H, 1, N, d_k)
        dist_sq = self.manifold.sqdist(q.unsqueeze(2), k.unsqueeze(1), dim=-1)
        # 取平方根得到真实距离
        dist = dist_sq.clamp_min(1e-10).sqrt()
        
        attn_weights = F.softmax(-dist / torch.exp(self.scale), dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 聚合
        attn_out_p = self.manifold.weighted_midpoint_bmm(v, attn_weights, dim=-1) 
        
        # 还原多头维度: (B*H, T, d_k) -> (B, H, T, d_k) -> (B, T, D)
        aligned_cond_pooled = attn_out_p.view(B, H, T, d_k).transpose(1, 2).reshape(B, T, D)

        # # 4. Sentence-level Attention
        # # 将句子特征展平到多头空间 (B*H, 1, d_k)
        # s_p_h = s_p.view(B, 1, H, d_k).transpose(1, 2).reshape(B * H, 1, d_k)
        
        # # 构建一个全为 1 的 weight 矩阵 (B*H, T, 1) 给官方函数使用。
        # sent_weights = torch.ones(B * H, T, 1, device=q.device, dtype=q.dtype)
        
        # # 聚合
        # aligned_sent_p = self.manifold.weighted_midpoint_bmm(s_p_h, sent_weights, dim=-1)
        # aligned_sent_pooled = aligned_sent_p.view(B, H, T, d_k).transpose(1, 2).reshape(B, T, D)

        # 5. 欧式空间融合
        e_cond = self.out_projection(self.manifold.logmap0(aligned_cond_pooled))
        # e_sent = self.out_projection(self.manifold.logmap0(aligned_sent_pooled))

        # 最终线性融合
        # fused = self.alpha * e_cond + (1.0 - self.alpha) * e_sent
        fused=e_cond
        return fused


class PoincareCMHAttentionV7(nn.Module):
    """
    基于官方 Lorentz 流形类的跨模态注意力机制 V7
    使用闵可夫斯基内积 (l_inner) 计算注意力权重，利用切空间进行加权聚合。
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.0, c=1.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.c = c
        
        # 实例化你提供的官方 Lorentz 类
        self.manifold = Lorentz(c=c)
        self.fusionway=["Local","Global", "Hybrid"][1]
        # 欧几里得投影层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        
        # 缩放因子 (exp(scale) 增加训练稳定性)
        self.scale = nn.Parameter(torch.ones(1) * (self.head_dim ** -0.5))
        
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        """
        Args:
            input_tensor: 行为特征 (B, T, D)
            condition_tensor: 文本 Token 特征 (B, N, D_text)
        """
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_heads
        d_k = self.head_dim

        # 1. 欧式空间预处理
        q_e = self.q_linear(self.norm(input_tensor))
        k_e = self.k_linear(self.text_norm(condition_tensor))
        v_e = self.v_linear(self.text_norm(condition_tensor))

        # 2. 映射到洛伦兹流形并分头
        # 洛伦兹维度为 d_k + 1 (包含一个时间维)
        def to_lorentz_heads(x, seq_len):
            # 将 D 维拆分为 H 个 head_dim 块
            x = x.view(B, seq_len, H, d_k).transpose(1, 2) # (B, H, seq, d_k)
            # 使用官方 expmap0 将其映射到双曲面
            # 注意：expmap0 内部会自动处理从 d 到 d+1 维的映射
            return self.manifold.expmap0(x) # (B, H, seq, d_k + 1)

        q_lh = to_lorentz_heads(q_e, T)
        k_lh = to_lorentz_heads(k_e, N)
        v_lh = to_lorentz_heads(v_e, N)

        # 3. 计算基于洛伦兹内积的注意力
        # Score = - <q, k>_L
        # 使用 unsqueeze 构造广播，利用官方 l_inner 计算
        # q: (B, H, T, 1, d_k+1), k: (B, H, 1, N, d_k+1)
        inner_prod = self.manifold.l_inner(q_lh.unsqueeze(3), k_lh.unsqueeze(2)) # (B, H, T, N, 1)
        attn_scores = -inner_prod.squeeze(-1) * torch.exp(self.scale)
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 4. 洛伦兹空间聚合
        # 根据 HyboNet 策略：Logmap(v) -> 欧式加权聚合 -> Expmap(out)
        # 这种方式在 Transformer 结构中比 Weighted Centroid 更稳定且高效
        v_eh = self.manifold.logmap0(v_lh) # (B, H, N, d_k)
        
        # 执行矩阵乘法聚合
        # (B, H, T, N) @ (B, H, N, d_k) -> (B, H, T, d_k)
        agg_eh = torch.matmul(attn_weights, v_eh)
        
        # 5. 回到欧几里得空间输出
        # 将聚合后的切空间特征拼接并映射回 D 维
        out_e = agg_eh.transpose(1, 2).reshape(B, T, D)
        return self.out_projection(out_e)


import torch
import torch.nn as nn
import torch.nn.functional as F

class PoincareCMHAttentionV8(nn.Module):
    """
    基于 Lorentz 流形的跨模态注意力机制 V7
    支持三种策略：Local (Token级), Global (句子级), Hybrid (动量融合)
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.0, c=1.0, momentum=0.1):
        super().__init__()
        num_heads=6
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        self.c = c

        # 实例化 Lorentz 流形类 (假设已定义)
        self.manifold = Lorentz(c=c)

        # 策略调控: 0: Local, 1: Global, 2: Hybrid
        self.fusion_options = ["Local", "Global", "Hybrid"]
        self.fusionway = self.fusion_options[1] # 默认 Hybrid

        # 欧几里得投影层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        # 局部 Token 投影
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        # 全局句子投影 (若共用 linear 可节省参数，这里独立定义以增强表达力)
        # self.k_global_linear = nn.Linear(text_latent_dim, latent_dim)
        # self.v_global_linear = nn.Linear(text_latent_dim, latent_dim)

        # 缩放因子与动量融合参数
        self.scale = self.head_dim ** -0.5
        # alpha 控制 Global 的占比，初始设为 momentum 对应的 logits
        self.alpha = nn.Parameter(torch.tensor([float(torch.logit(torch.tensor(momentum)))]))

        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

    def to_lorentz_heads(self, x, B, L):
        """将欧式特征映射到 Lorentz 分头空间 (B, H, L, d_k + 1)"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        return self.manifold.expmap0(x)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        """
        Args:
            input_tensor: 行为特征 (B, T, D)
            condition_tensor: 文本 Token 序列 (B, N, D_text)
            text_condition_tensor: 文本全局向量 (B, 1, D_text) 或 (B, D_text)
        """
        B, T, D = input_tensor.shape

        # 1. Query 映射 (所有模式共有)
        q_e = self.q_linear(self.norm(input_tensor))
        q_lh = self.to_lorentz_heads(q_e, B, T)

        agg_local_eh = None
        agg_global_eh = None

        # --- 路径 A: Local Interaction (Token-level) ---
        if self.fusionway in ["Local", "Hybrid"]:
            k_local_e = self.k_linear(self.text_norm(condition_tensor))
            v_local_e = self.v_linear(self.text_norm(condition_tensor))

            k_local_lh = self.to_lorentz_heads(k_local_e, B, condition_tensor.size(1))
            v_local_eh = self.manifold.logmap0(self.to_lorentz_heads(v_local_e, B, condition_tensor.size(1)))

            # 计算洛伦兹内积权重
            inner_local = self.manifold.l_inner(q_lh.unsqueeze(3), k_local_lh.unsqueeze(2)).squeeze(-1)
            attn_local = F.softmax(-inner_local * torch.exp(self.scale), dim=-1)
            agg_local_eh = torch.matmul(self.dropout(attn_local), v_local_eh)

        # --- 路径 B: Global Interaction (Sentence-level) ---
        if self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None:
            if text_condition_tensor.dim() == 2:
                text_condition_tensor = text_condition_tensor.unsqueeze(1)

            k_global_e = self.k_linear(self.text_norm(text_condition_tensor))
            v_global_e = self.v_linear(self.text_norm(text_condition_tensor))

            k_global_lh = self.to_lorentz_heads(k_global_e, B, text_condition_tensor.size(1))
            v_global_eh = self.manifold.logmap0(self.to_lorentz_heads(v_global_e, B, text_condition_tensor.size(1)))

            inner_global = self.manifold.l_inner(q_lh.unsqueeze(3), k_global_lh.unsqueeze(2)).squeeze(-1)
            attn_global = F.softmax(-inner_global * torch.exp(self.scale), dim=-1)
            agg_global_eh = torch.matmul(attn_global.unsqueeze(3), v_global_eh)

        # --- 2. 动量融合逻辑 ---
        if self.fusionway == "Hybrid" and agg_local_eh is not None and agg_global_eh is not None:
            # 使用可学习的 sigmoid(alpha) 作为动量权重
            m = torch.sigmoid(self.alpha)
            # 在切空间进行加权线性组合
            combined_eh = (1 - m) * agg_local_eh + m * agg_global_eh
        elif self.fusionway == "Global" and agg_global_eh is not None:
            combined_eh = agg_global_eh
        else:
            combined_eh = agg_local_eh

        # 3. 输出投影 (由于聚合是在切空间完成的，拼接后直接通过 Linear 处理)
        out_e = combined_eh.transpose(1, 2).reshape(B, T, D)
        return self.out_projection(out_e)


class PoincareCMHAttentionV9(nn.Module):
    """
    基于 Poincare Ball / 庞加莱圆盘模型的跨模态注意力机制 V9
    支持三种策略：Local (Token级), Global (句子级), Hybrid (动量融合)
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.0, c=1.0, momentum=0.1):
        super().__init__()
        num_heads = 6
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        self.c = c

        self.manifold = PoincareBall(c=c)

        self.fusion_options = ["Local", "Global", "Hybrid"]
        self.fusionway = self.fusion_options[2]

        self.q_linear = nn.Linear(latent_dim, latent_dim)

        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)

        self.k_global_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_global_linear = nn.Linear(text_latent_dim, latent_dim)

        self.scale = nn.Parameter(torch.ones(1) * (self.head_dim ** -0.5))
        momentum = min(max(momentum, 1e-4), 1 - 1e-4)
        self.alpha = nn.Parameter(torch.tensor([float(torch.logit(torch.tensor(momentum)))]))

        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

    def to_poincare_heads(self, x, B, L):
        """将欧式特征映射到 Poincare 分头空间 (B*H, L, d_k)"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        x = x.reshape(B * self.num_heads, L, self.head_dim)
        x = self.manifold.expmap0(x, dim=-1)
        x = self.manifold.proj(x, dim=-1)
        return x

    def hyperbolic_attention(self, q_p, k_p, v_p):
        """
        q_p: (B*H, T, d_k)
        k_p: (B*H, N, d_k)
        v_p: (B*H, N, d_k)
        return: (B, H, T, d_k)
        """
        BH, T, d_k = q_p.shape
        N = k_p.size(1)
        H = self.num_heads
        B = BH // H

        dist_sq = self.manifold.sqdist(
            q_p.unsqueeze(2),
            k_p.unsqueeze(1),
            dim=-1,
        )
        dist = dist_sq.clamp_min(1e-10).sqrt()

        attn = F.softmax(-dist * torch.exp(self.scale), dim=-1)
        attn = self.dropout(attn)

        agg_p = self.manifold.weighted_midpoint_bmm(v_p, attn, dim=-1)
        agg_e = self.manifold.logmap0(agg_p, dim=-1)
        agg_e = agg_e.view(B, H, T, d_k)
        return agg_e

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        """
        Args:
            input_tensor: 行为特征 (B, T, D)
            condition_tensor: 文本 Token 序列 (B, N, D_text)
            text_condition_tensor: 文本全局向量 (B, 1, D_text) 或 (B, D_text)
        """
        B, T, D = input_tensor.shape

        q_e = self.q_linear(self.norm(input_tensor))
        q_p = self.to_poincare_heads(q_e, B, T)

        agg_local_eh = None
        agg_global_eh = None

        if self.fusionway in ["Local", "Hybrid"]:
            k_local_e = self.k_linear(self.text_norm(condition_tensor))
            v_local_e = self.v_linear(self.text_norm(condition_tensor))

            k_local_p = self.to_poincare_heads(k_local_e, B, condition_tensor.size(1))
            v_local_p = self.to_poincare_heads(v_local_e, B, condition_tensor.size(1))

            agg_local_eh = self.hyperbolic_attention(q_p, k_local_p, v_local_p)

        if self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None:
            if text_condition_tensor.dim() == 2:
                text_condition_tensor = text_condition_tensor.unsqueeze(1)

            k_global_e = self.k_global_linear(self.text_norm(text_condition_tensor))
            v_global_e = self.v_global_linear(self.text_norm(text_condition_tensor))

            k_global_p = self.to_poincare_heads(k_global_e, B, text_condition_tensor.size(1))
            v_global_p = self.to_poincare_heads(v_global_e, B, text_condition_tensor.size(1))

            agg_global_eh = self.hyperbolic_attention(q_p, k_global_p, v_global_p)

        if self.fusionway == "Hybrid" and agg_local_eh is not None and agg_global_eh is not None:
            m = torch.sigmoid(self.alpha)
            combined_eh = (1 - m) * agg_local_eh + m * agg_global_eh
        elif self.fusionway == "Global" and agg_global_eh is not None:
            combined_eh = agg_global_eh
        else:
            combined_eh = agg_local_eh

        out_e = combined_eh.transpose(1, 2).reshape(B, T, D)
        return self.out_projection(out_e)



class PoincareCMHAttentionV10(nn.Module):
    """
    基于 Lorentz 流形的跨模态注意力机制 V9 (优化版)
    优化点：多头动量、可学习曲率、洛伦兹距离度量、欧式残差
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        
        # 1. 可学习曲率：让模型决定流形的弯曲程度
        self.c = nn.Parameter(torch.tensor(c))
        # 假设 Lorentz 类支持传入参数 c，或者动态读取 self.c
        # from hyptorch.pmanifolds import Lorentz # 假设使用 hyptorch 或自定义实现
        self.manifold = Lorentz(c=self.c)

        # 策略调控
        self.fusion_options = ["Local", "Global", "Hybrid"]
        self.fusionway = self.fusion_options[1]
        # 投影层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        
        # 跨模态 Gate：增强 Query 对全局文本的感知
        self.text_gate = nn.Linear(text_latent_dim, latent_dim)

        # 2. 多头动量参数：(1, num_heads, 1, 1) 让每个头自主选择融合策略
        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, num_heads, 1, 1), init_alpha))

        # 3. 可学习的温度系数
        self.tau = nn.Parameter(torch.tensor([1.0]))

        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

    def to_lorentz_heads(self, x, B, L):
        """映射到 Lorentz 分头空间 (B, H, L, d_k + 1)"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # 注意：expmap0 内部应使用当前的 self.c
        return self.manifold.expmap0(x)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        """
        Args:
            input_tensor: 行为特征 (B, T, D)
            condition_tensor: 文本 Token 序列 (B, N, D_text)
            text_condition_tensor: 文本全局向量 (B, D_text)
        """
        B, T, D = input_tensor.shape
        # residual = input_tensor # 保留残差

        # --- 0. Pre-conditioning ---
        norm_input = self.norm(input_tensor)
        # if text_condition_tensor is not None:
        #     # 简单的门控机制，让行为 Query 提前感知文本主旨
        #     gate = torch.sigmoid(self.text_gate(text_condition_tensor))
        #     if gate.dim() == 2:
        #         gate = gate.unsqueeze(1)
        #     norm_input = norm_input * gate

        # --- 1. Query 映射 ---
        q_e = self.q_linear(norm_input)
        q_lh = self.to_lorentz_heads(q_e, B, T)

        agg_local_eh = 0
        agg_global_eh = 0

        # --- 2. Local Interaction (基于洛伦兹距离) ---
        if self.fusionway in ["Local", "Hybrid"]:
            k_local_e = self.k_linear(self.text_norm(condition_tensor))
            v_local_e = self.v_linear(self.text_norm(condition_tensor))

            k_local_lh = self.to_lorentz_heads(k_local_e, B, condition_tensor.size(1))
            # 在切空间进行值聚合
            v_local_eh = self.manifold.logmap0(self.to_lorentz_heads(v_local_e, B, condition_tensor.size(1)))

            # 计算洛伦兹距离: d^2 = -2c - 2<x,y>_L
            inner_local = self.manifold.l_inner(q_lh.unsqueeze(3), k_local_lh.unsqueeze(2))
            dist_local = -2 * self.c - 2 * inner_local
            
            attn_local = F.softmax(-dist_local * self.tau, dim=-1)
            agg_local_eh = torch.matmul(self.dropout(attn_local), v_local_eh)

        # --- 3. Global Interaction ---
        if self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None:
            g_tensor = text_condition_tensor.unsqueeze(1) if text_condition_tensor.dim() == 2 else text_condition_tensor
            
            k_global_e = self.k_linear(self.text_norm(g_tensor))
            v_global_e = self.v_linear(self.text_norm(g_tensor))

            k_global_lh = self.to_lorentz_heads(k_global_e, B, g_tensor.size(1))
            v_global_eh = self.manifold.logmap0(self.to_lorentz_heads(v_global_e, B, g_tensor.size(1)))

            inner_global = self.manifold.l_inner(q_lh.unsqueeze(3), k_global_lh.unsqueeze(2))
            dist_global = -2 * self.c - 2 * inner_global
            
            attn_global = F.softmax(-dist_global * self.tau, dim=-1)
            agg_global_eh = torch.matmul(attn_global, v_global_eh)

        # --- 4. 动量融合 (多头粒度) ---
        m = torch.sigmoid(self.alpha) # (1, H, 1, 1)
        if self.fusionway == "Hybrid":
            combined_eh = (1 - m) * agg_local_eh + m * agg_global_eh
        elif self.fusionway == "Global":
            combined_eh = agg_global_eh
        else:
            combined_eh = agg_local_eh

        # --- 5. 输出投影与残差 ---
        out_e = combined_eh.transpose(1, 2).reshape(B, T, D)
        out_e = self.out_projection(out_e)
        
        return out_e # 加上欧式残差，对 FID 极其重要


class PoincareCMHAttentionV11(nn.Module):
    """
    基于 Lorentz 流形的跨模态注意力机制 V11 (精简稳定版)
    优化点：多头全局锚点注入、切空间归一化稳定性、可学习曲率(softplus保护)
    注：不采用欧式残差，依靠流形内演化与切空间归一化实现对齐。
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads=6
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7 
        
        # 1. 可学习曲率：使用 raw_c 确保梯度平滑，curr_c 供计算使用
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        
        # 使用你定义的流形类，假设它能实时响应 self.curr_c 或在 forward 中调用
        # 这里按照你初始代码的逻辑，假设 self.manifold 已存在并可用
        self.manifold = Lorentz(c=self.curr_c) 

        # 2. 策略调控
        self.fusion_options = ["Local", "Global", "Hybrid"]
        self.fusionway = self.fusion_options[1] 

        # 3. 投影层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 4. 多头动态参数
        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, num_heads, 1, 1), init_alpha))
        self.tau = nn.Parameter(torch.tensor([1.0]))
        self.head_scale_bias = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

        # 5. 输出处理（无残差设计，强化 Norm）
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim) 

    @property
    def curr_c(self):
        """动态获取当前受保护的曲率值"""
        return F.softplus(self.raw_c) + self.eps

    def to_lorentz_heads(self, x, B, L):
        """映射到 Lorentz 多头空间并进行范数裁剪防止数值爆炸"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 范数裁剪：确保切空间向量模长不会导致 expmap 后超出流形边界
        max_v = 1.0 / torch.sqrt(self.curr_c)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        
        return self.manifold.expmap0(x)

    def get_safe_dist(self, x, y):
        """计算数值安全的洛伦兹距离平方根"""
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        # d^2 = 2c + 2<x,y>_L，强制非负处理
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, D = input_tensor.shape
        
        # --- 1. Pre-processing ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_lh = self.to_lorentz_heads(q_e, B, T)

        # 初始化聚合容器
        agg_local_eh = torch.zeros(B, self.num_heads, T, self.head_dim, device=input_tensor.device)
        agg_global_eh = torch.zeros(B, self.num_heads, T, self.head_dim, device=input_tensor.device)

        # 动态缩放因子：调节注意力敏感度
        scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)

        # --- 2. Local Interaction (Token-to-Token) ---
        if self.fusionway in ["Local", "Hybrid"]:
            norm_cond = self.layer_norm_t(condition_tensor)
            k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
            v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
            
            # 在切空间进行加权聚合
            v_local_eh = self.manifold.logmap0(v_local_lh) 
            dist_local = self.get_safe_dist(q_lh, k_local_lh) # (B, H, T, N)
            
            attn_local = F.softmax(-dist_local * scale, dim=-1)
            agg_local_eh = torch.matmul(self.dropout(attn_local), v_local_eh)

        # --- 3. Global Interaction (Anchor-to-Sequence) ---
        if self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None:
            # 映射全局文本为单一锚点 (B, 1, D)
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1) # (B, H, 1, d_k+1)
            
            # 计算序列每个点到全局锚点的距离 (B, H, T, 1)
            dist_global = self.get_safe_dist(q_lh, k_global_lh) 
            
            # 对时间维度进行权重分配
            attn_global = F.softmax(-dist_global * scale, dim=-2)
            
            # 广播注入：将全局切空间特征 v_global_eh (B, H, 1, d_k) 注入到序列
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh 

        # --- 4. 混合融合 (多头动量) ---
        m = torch.sigmoid(self.alpha) 
        if self.fusionway == "Hybrid":
            combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh
        elif self.fusionway == "Global":
            combined_eh = agg_global_eh
        else:
            combined_eh = agg_local_eh

        # --- 5. 输出投影 ---
        # 1. 还原维度
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, D)
        
        # 2. 切空间归一化：补偿由于缺少残差连接带来的分布偏移
        out_e = self.tangent_norm(out_e) 
        
        # 3. 线性投影输出
        out_e = self.out_projection(out_e)
        
        return out_e


class PoincareCMHAttentionV12(nn.Module):
    """
    V12-CondEfficient:
    - Local 按需计算（节省算力）
    - Global-only 使用 lightweight proxy 保持 motion 结构
    - distance + cosine attention（提升语义一致性 + FID）
    """

    def __init__(self, latent_dim=768, text_latent_dim=256,
                 num_heads=6, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()

        self.latent_dim = latent_dim
        self.num_heads = num_heads=6
        assert latent_dim % num_heads == 0
        self.head_dim = latent_dim // num_heads

        self.eps = 1e-7

        # ===== 曲率 =====
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))

        # ===== fusion 控制 =====
        self.fusion_options = ["Local", "Global", "Hybrid"]
        self.fusionway = self.fusion_options[1]  # 默认 Hybrid

        # ===== 投影 =====
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)

        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # ===== 多头控制 =====
        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, num_heads, 1, 1), init_alpha))

        self.tau = nn.Parameter(torch.tensor([1.0]))
        self.head_scale_bias = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

        # ⭐ cosine 权重
        self.lambda_dir = nn.Parameter(torch.tensor([0.5]))

        # ⭐ Global-only proxy 强度
        self.proxy_scale = nn.Parameter(torch.tensor([0.05]))

        # ===== 输出 =====
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)

        # ===== manifold =====
        self.manifold = Lorentz(c=self.curr_c)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    # =========================
    # Lorentz mapping
    # =========================
    def to_lorentz_heads(self, x, B, L):
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        max_v = 1.0 / torch.sqrt(self.curr_c)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * torch.clamp(max_v / x_norm, max=1.0)

        return self.manifold.expmap0(x)

    # =========================
    # Lorentz distance
    # =========================
    def get_safe_dist(self, x, y):
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    # =========================
    # ⭐ distance + cosine attention
    # =========================
    def direction_aware_attention(self, q_lh, k_lh, v_lh, scale):

        # distance
        dist = self.get_safe_dist(q_lh, k_lh)

        # tangent
        q_eh = self.manifold.logmap0(q_lh)
        k_eh = self.manifold.logmap0(k_lh)
        v_eh = self.manifold.logmap0(v_lh)

        # cosine
        q_norm = F.normalize(q_eh, dim=-1)
        k_norm = F.normalize(k_eh, dim=-1)

        cos_sim = torch.matmul(q_norm, k_norm.transpose(-2, -1))

        # fusion
        attn = (-dist + self.lambda_dir * cos_sim) * scale
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(self.dropout(attn), v_eh)

        return out

    # =========================
    # forward
    # =========================
    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, D = input_tensor.shape

        # ===== Q =====
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_lh = self.to_lorentz_heads(q_e, B, T)

        # ===== scale =====
        scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)

        # ===== 是否使用 Local / Global =====
        use_local = self.fusionway in ["Local", "Hybrid"]
        use_global = self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None

        # ===== Local（按需计算）=====
        if use_local:
            norm_cond = self.layer_norm_t(condition_tensor)

            k_local_lh = self.to_lorentz_heads(
                self.k_linear(norm_cond), B, norm_cond.size(1)
            )
            v_local_lh = self.to_lorentz_heads(
                self.v_linear(norm_cond), B, norm_cond.size(1)
            )

            agg_local = self.direction_aware_attention(
                q_lh, k_local_lh, v_local_lh, scale
            )
        else:
            agg_local = None

        # ===== Global（按需计算）=====
        if use_global:
            g_e = self.global_anchor_map(
                self.layer_norm_t(text_condition_tensor)
            ).unsqueeze(1)

            k_global_lh = self.to_lorentz_heads(g_e, B, 1)

            agg_global = self.direction_aware_attention(
                q_lh, k_global_lh, k_global_lh, scale
            )
        else:
            agg_global = None

        # ===== 融合 =====
        if self.fusionway == "Local":
            combined = agg_local

        elif self.fusionway == "Global":
            # ⭐ 关键：使用 lightweight proxy 保持 motion 结构
            q_eh = self.manifold.logmap0(q_lh)
            proxy = self.proxy_scale * q_eh

            if agg_global is not None:
                combined = agg_global + proxy
            else:
                combined = proxy

        elif self.fusionway == "Hybrid":
            m = torch.sigmoid(self.alpha)

            if agg_global is None:
                combined = agg_local
            elif agg_local is None:
                q_eh = self.manifold.logmap0(q_lh)
                combined = agg_global + self.proxy_scale * q_eh
            else:
                combined = (1 - m) * agg_local + m * agg_global

        else:
            raise ValueError(f"Unknown fusionway: {self.fusionway}")

        # ===== reshape =====
        out = combined.transpose(1, 2).contiguous().view(B, T, D)

        # ===== norm + proj =====
        out = self.tangent_norm(out)
        out = self.out_projection(out)

        return out
    


class PoincareCMHAttentionV13(nn.Module):
    def __init__(self, latent_dim=768, text_latent_dim=256,
                 num_heads=6, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()

        self.latent_dim = latent_dim
        self.num_heads = num_heads=6
        assert latent_dim % num_heads == 0
        self.head_dim = latent_dim // num_heads

        self.eps = 1e-7

        self.raw_c = nn.Parameter(torch.tensor([float(c)]))

        self.fusion_options = ["Local", "Global", "Hybrid"]
        self.fusionway = self.fusion_options[1]  # 真正默认 Hybrid

        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)

        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, num_heads, 1, 1), init_alpha))

        self.tau = nn.Parameter(torch.tensor([1.0]))
        self.head_scale_bias = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

        self.lambda_dir = nn.Parameter(torch.tensor([0.5]))
        self.proxy_scale = nn.Parameter(torch.tensor([0.05]))

        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)

        self.manifold = Lorentz(c=self.curr_c)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _split_clip_heads(self, x, B, L, c):
        # [B, L, D] -> [B, H, L, Dh]
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        max_v = torch.rsqrt(c)
        x_norm = x.square().sum(dim=-1, keepdim=True).clamp_min(self.eps).sqrt()
        scale = (max_v / x_norm).clamp(max=1.0)

        # 这是 expmap0 之前的 tangent 表示，后面可直接复用
        return x * scale

    def get_safe_dist(self, x, y, c):
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        dist_sq = (2 * c + 2 * inner).clamp_min(self.eps)
        return dist_sq.sqrt()

    def direction_aware_attention(self, q_lh, q_eh, k_lh, k_eh, v_eh, scale, c):
        dist = self.get_safe_dist(q_lh, k_lh, c)

        q_norm = F.normalize(q_eh, dim=-1)
        k_norm = F.normalize(k_eh, dim=-1)
        cos_sim = torch.matmul(q_norm, k_norm.transpose(-2, -1))

        logits = (-dist + self.lambda_dir * cos_sim) * scale
        attn = F.softmax(logits, dim=-1)

        if self.training and self.dropout.p > 0:
            attn = self.dropout(attn)

        return torch.matmul(attn, v_eh)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, D = input_tensor.shape
        c = self.curr_c

        # ===== Q =====
        q_proj = self.q_linear(self.layer_norm_q(input_tensor))
        q_eh = self._split_clip_heads(q_proj, B, T, c)   # tangent heads
        q_lh = self.manifold.expmap0(q_eh)               # Lorentz heads

        # ===== scale =====
        scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)

        use_local = self.fusionway in ["Local", "Hybrid"]
        use_global = self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None

        agg_local = None
        agg_global = None

        # ===== Local =====
        if use_local:
            norm_cond = self.layer_norm_t(condition_tensor)
            S = norm_cond.size(1)

            k_local_proj = self.k_linear(norm_cond)
            v_local_proj = self.v_linear(norm_cond)

            k_local_eh = self._split_clip_heads(k_local_proj, B, S, c)
            v_local_eh = self._split_clip_heads(v_local_proj, B, S, c)
            k_local_lh = self.manifold.expmap0(k_local_eh)

            agg_local = self.direction_aware_attention(
                q_lh=q_lh,
                q_eh=q_eh,
                k_lh=k_local_lh,
                k_eh=k_local_eh,
                v_eh=v_local_eh,
                scale=scale,
                c=c,
            )

        # ===== Global =====
        if use_global:
            # 原来这里是单 key attention；实际上输出恒等于唯一 value
            g_proj = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            g_eh = self._split_clip_heads(g_proj, B, 1, c)

            # [B, H, 1, Dh] -> [B, H, T, Dh]
            agg_global = g_eh.expand(-1, -1, T, -1)

        # ===== Fusion =====
        if self.fusionway == "Local":
            combined = agg_local

        elif self.fusionway == "Global":
            proxy = self.proxy_scale * q_eh
            combined = agg_global + proxy if agg_global is not None else proxy

        elif self.fusionway == "Hybrid":
            m = torch.sigmoid(self.alpha)

            if agg_global is None:
                combined = agg_local
            elif agg_local is None:
                combined = agg_global + self.proxy_scale * q_eh
            else:
                combined = (1 - m) * agg_local + m * agg_global
        else:
            raise ValueError(f"Unknown fusionway: {self.fusionway}")

        out = combined.transpose(1, 2).contiguous().view(B, T, D)
        out = self.tangent_norm(out)
        out = self.out_projection(out)
        return out


# class PoincareCMHAttentionV11Hybrid(nn.Module):
#     """
#     基于 Lorentz 流形的跨模态注意力机制 V11 (精简稳定版)
#     优化点：多头全局锚点注入、切空间归一化稳定性、可学习曲率(softplus保护)
#     注：不采用欧式残差，依靠流形内演化与切空间归一化实现对齐。
#     """
#     def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.1, c=1.0, momentum=0.1):
#         super().__init__()
#         self.latent_dim = latent_dim
#         self.num_heads = num_heads=6
#         assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
#         self.head_dim = latent_dim // num_heads
#         self.eps = 1e-7 
        
#         # 1. 可学习曲率：使用 raw_c 确保梯度平滑，curr_c 供计算使用
#         self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        
#         # 使用你定义的流形类，假设它能实时响应 self.curr_c 或在 forward 中调用
#         # 这里按照你初始代码的逻辑，假设 self.manifold 已存在并可用
#         self.manifold = Lorentz(c=self.curr_c) 

#         # 2. 策略调控
#         self.fusion_options = ["Local", "Global", "Hybrid"]
#         self.fusionway = self.fusion_options[2] 

#         # 3. 投影层
#         self.q_linear = nn.Linear(latent_dim, latent_dim)
#         self.k_linear = nn.Linear(text_latent_dim, latent_dim)
#         self.v_linear = nn.Linear(text_latent_dim, latent_dim)
#         self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

#         # 4. 多头动态参数
#         init_alpha = float(torch.logit(torch.tensor(momentum)))
#         self.alpha = nn.Parameter(torch.full((1, num_heads, 1, 1), init_alpha))
#         self.tau = nn.Parameter(torch.tensor([1.0]))
#         self.head_scale_bias = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

#         # 5. 输出处理（无残差设计，强化 Norm）
#         self.out_projection = nn.Linear(latent_dim, latent_dim)
#         self.dropout = nn.Dropout(dropout)
#         self.layer_norm_q = nn.LayerNorm(latent_dim)
#         self.layer_norm_t = nn.LayerNorm(text_latent_dim)
#         self.tangent_norm = nn.LayerNorm(latent_dim) 

#     @property
#     def curr_c(self):
#         """动态获取当前受保护的曲率值"""
#         return F.softplus(self.raw_c) + self.eps

#     def to_lorentz_heads(self, x, B, L):
#         """映射到 Lorentz 多头空间并进行范数裁剪防止数值爆炸"""
#         x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
#         # 范数裁剪：确保切空间向量模长不会导致 expmap 后超出流形边界
#         max_v = 1.0 / torch.sqrt(self.curr_c)
#         x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
#         x = x * (torch.clamp(max_v / x_norm, max=1.0))
        
#         return self.manifold.expmap0(x)

#     def get_safe_dist(self, x, y):
#         """计算数值安全的洛伦兹距离平方根"""
#         inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
#         # d^2 = 2c + 2<x,y>_L，强制非负处理
#         dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
#         return torch.sqrt(dist_sq)

#     def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
#         B, T, D = input_tensor.shape
        
#         # --- 1. Pre-processing ---
#         q_e = self.q_linear(self.layer_norm_q(input_tensor))
#         q_lh = self.to_lorentz_heads(q_e, B, T)

#         # 初始化聚合容器
#         agg_local_eh = torch.zeros(B, self.num_heads, T, self.head_dim, device=input_tensor.device)
#         agg_global_eh = torch.zeros(B, self.num_heads, T, self.head_dim, device=input_tensor.device)

#         # 动态缩放因子：调节注意力敏感度
#         scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)

#         # --- 2. Local Interaction (Token-to-Token) ---
#         if self.fusionway in ["Local", "Hybrid"]:
#             norm_cond = self.layer_norm_t(condition_tensor)
#             k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
#             v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
            
#             # 在切空间进行加权聚合
#             v_local_eh = self.manifold.logmap0(v_local_lh) 
#             dist_local = self.get_safe_dist(q_lh, k_local_lh) # (B, H, T, N)
            
#             attn_local = F.softmax(-dist_local * scale, dim=-1)
#             agg_local_eh = torch.matmul(self.dropout(attn_local), v_local_eh)

#         # --- 3. Global Interaction (Anchor-to-Sequence) ---
#         if self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None:
#             # 映射全局文本为单一锚点 (B, 1, D)
#             g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
#             k_global_lh = self.to_lorentz_heads(g_e, B, 1) # (B, H, 1, d_k+1)
            
#             # 计算序列每个点到全局锚点的距离 (B, H, T, 1)
#             dist_global = self.get_safe_dist(q_lh, k_global_lh) 
            
#             # 对时间维度进行权重分配
#             attn_global = F.softmax(-dist_global * scale, dim=-2)
            
#             # 广播注入：将全局切空间特征 v_global_eh (B, H, 1, d_k) 注入到序列
#             v_global_eh = self.manifold.logmap0(k_global_lh)
#             agg_global_eh = attn_global * v_global_eh 

#         # --- 4. 混合融合 (多头动量) ---
#         m = torch.sigmoid(self.alpha) 
#         if self.fusionway == "Hybrid":
#             combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh
#         elif self.fusionway == "Global":
#             combined_eh = agg_global_eh
#         else:
#             combined_eh = agg_local_eh

#         # --- 5. 输出投影 ---
#         # 1. 还原维度
#         out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, D)
        
#         # 2. 切空间归一化：补偿由于缺少残差连接带来的分布偏移
#         out_e = self.tangent_norm(out_e) 
        
#         # 3. 线性投影输出
#         out_e = self.out_projection(out_e)
        
#         return out_e


class PoincareCMHAttentionV11Hybrid(nn.Module):
    """
    基于 Lorentz 流形的跨模态注意力机制 V11 (精简稳定版)
    优化点：多头全局锚点注入、切空间归一化稳定性、可学习曲率(softplus保护)
    注：不采用欧式残差，依靠流形内演化与切空间归一化实现对齐。
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=8, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads=11
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7 
        
        # 1. 可学习曲率：使用 raw_c 确保梯度平滑，curr_c 供计算使用
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        
        # 使用你定义的流形类，假设它能实时响应 self.curr_c 或在 forward 中调用
        # 这里按照你初始代码的逻辑，假设 self.manifold 已存在并可用
        self.manifold = Lorentz(c=self.curr_c) 

        # 2. 策略调控
        self.fusion_options = ["Local", "Global", "Hybrid"]
        self.fusionway = self.fusion_options[2] 

        # 3. 投影层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 4. 多头动态参数
        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, num_heads, 1, 1), init_alpha))
        self.tau = nn.Parameter(torch.tensor([1.0]))
        self.head_scale_bias = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

        # 5. 输出处理（无残差设计，强化 Norm）
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim) 

    @property
    def curr_c(self):
        """动态获取当前受保护的曲率值"""
        return F.softplus(self.raw_c) + self.eps

    def to_lorentz_heads(self, x, B, L):
        """映射到 Lorentz 多头空间并进行范数裁剪防止数值爆炸"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 范数裁剪：确保切空间向量模长不会导致 expmap 后超出流形边界
        max_v = 1.0 / torch.sqrt(self.curr_c)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        
        return self.manifold.expmap0(x)

    def get_safe_dist(self, x, y):
        """计算数值安全的洛伦兹距离平方根"""
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        # d^2 = 2c + 2<x,y>_L，强制非负处理
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, D = input_tensor.shape
        
        # --- 1. Pre-processing ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_lh = self.to_lorentz_heads(q_e, B, T)

        # 初始化聚合容器
        agg_local_eh = torch.zeros(B, self.num_heads, T, self.head_dim, device=input_tensor.device)
        agg_global_eh = torch.zeros(B, self.num_heads, T, self.head_dim, device=input_tensor.device)

        # 动态缩放因子：调节注意力敏感度
        scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)

        # --- 2. Local Interaction (Token-to-Token) ---
        if self.fusionway in ["Local", "Hybrid"]:
            norm_cond = self.layer_norm_t(condition_tensor)
            k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
            v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
            
            # 在切空间进行加权聚合
            v_local_eh = self.manifold.logmap0(v_local_lh) 
            dist_local = self.get_safe_dist(q_lh, k_local_lh) # (B, H, T, N)
            
            attn_local = F.softmax(-dist_local * scale, dim=-1)
            agg_local_eh = torch.matmul(self.dropout(attn_local), v_local_eh)

        # --- 3. Global Interaction (Anchor-to-Sequence) ---
        if self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None:
            # 映射全局文本为单一锚点 (B, 1, D)
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1) # (B, H, 1, d_k+1)
            
            # 计算序列每个点到全局锚点的距离 (B, H, T, 1)
            dist_global = self.get_safe_dist(q_lh, k_global_lh) 
            
            # 对时间维度进行权重分配
            attn_global = F.softmax(-dist_global * scale, dim=-2)
            
            # 广播注入：将全局切空间特征 v_global_eh (B, H, 1, d_k) 注入到序列
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh 

        # --- 4. 混合融合 (多头动量) ---
        m = torch.sigmoid(self.alpha) 
        if self.fusionway == "Hybrid":
            combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh
        elif self.fusionway == "Global":
            combined_eh = agg_global_eh
        else:
            combined_eh = agg_local_eh

        # --- 5. 输出投影 ---
        # 1. 还原维度
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, D)
        
        # 2. 切空间归一化：补偿由于缺少残差连接带来的分布偏移
        out_e = self.tangent_norm(out_e) 
        
        # 3. 线性投影输出
        out_e = self.out_projection(out_e)
        
        return out_e


class PoincareCMHAttentionV14Hybrid(nn.Module):
    """
    V14 Hybrid (Poincare Hierarchical Graph + Cross Attention)

    参考 V15 的 11 节点分层结构：
    ['root', 'backbone', 'head', 'r_lu', 'r_ll', 'l_lu', 'l_ll', 'r_au', 'r_al', 'l_au', 'l_al']

    在 Poincare 球上进行双曲图卷积，再通过 Local/Global/Hybrid 交叉注意力对齐文本。
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0,
                 momentum=0.1, fusionway="Global"):
        super().__init__()
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.num_heads = num_heads
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-6

        self.part_names = [
            "root", "backbone", "head", "r_lu", "r_ll", "l_lu", "l_ll", "r_au", "r_al", "l_au", "l_al"
        ]
        self.num_parts = len(self.part_names)

        self.fusion_options = ["Local", "Global", "Hybrid"]
        if fusionway not in self.fusion_options:
            raise ValueError(f"fusionway must be one of {self.fusion_options}, got {fusionway}")
        self.fusionway = fusionway

        momentum = min(max(momentum, 1e-4), 1 - 1e-4)
        self.manifold = PoincareBall(c=c)

        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

        # motion_feat -> 11 parts
        self.part_proj = nn.Linear(latent_dim, self.num_parts * latent_dim)
        self.part_bias = nn.Parameter(torch.randn(1, 1, self.num_parts, latent_dim) * 0.02)
        self.part_refine = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Poincare graph conv
        self.graph_linears = nn.ModuleList([
            nn.Linear(latent_dim, latent_dim),
            nn.Linear(latent_dim, latent_dim),
        ])
        self.graph_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim),
            nn.LayerNorm(latent_dim),
        ])

        # text alignment
        self.motion_query = nn.Linear(latent_dim, latent_dim)
        self.text_key = nn.Linear(text_latent_dim, latent_dim)
        self.text_value = nn.Linear(text_latent_dim, latent_dim)
        self.sentence_key = nn.Linear(text_latent_dim, latent_dim)
        self.sentence_value = nn.Linear(text_latent_dim, latent_dim)
        self.node_pool = nn.Linear(latent_dim, 1)
        self.tau = nn.Parameter(torch.tensor([1.0]))

        # output fusion
        self.alpha = nn.Parameter(torch.tensor([float(torch.logit(torch.tensor(momentum)))]))
        self.local_global_gate = nn.Parameter(torch.tensor([0.0]))
        self.fusion_gate = nn.Linear(latent_dim * 3, latent_dim)
        self.out_projection = nn.Linear(latent_dim, latent_dim)

        self.register_buffer("hierarchy_adj", self._build_hierarchy_adj())

    def _build_hierarchy_adj(self):
        adj = torch.eye(self.num_parts)
        idx = {name: i for i, name in enumerate(self.part_names)}
        edges = [
            ("root", "backbone"),
            ("root", "r_lu"),
            ("root", "l_lu"),
            ("backbone", "head"),
            ("backbone", "r_au"),
            ("backbone", "l_au"),
            ("r_au", "r_al"),
            ("l_au", "l_al"),
            ("r_lu", "r_ll"),
            ("l_lu", "l_ll"),
        ]
        for a, b in edges:
            i, j = idx[a], idx[b]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / degree

    def _reshape_heads(self, x):
        B, L, D = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        B, H, L, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * Dh)

    def _to_poincare(self, x):
        x = self.manifold.expmap0(x, dim=-1)
        return self.manifold.proj(x, dim=-1)

    def _from_poincare(self, x):
        return self.manifold.logmap0(x, dim=-1)

    def _build_hierarchy_nodes(self, motion_feat):
        B, T, D = motion_feat.shape
        part_nodes = self.part_proj(motion_feat).view(B, T, self.num_parts, D)
        return self.part_refine(part_nodes + self.part_bias)

    def _poincare_graph_conv(self, node_tensor):
        B, T, N, D = node_tensor.shape
        x_tan = node_tensor.reshape(B * T, N, D)
        x_p = self._to_poincare(x_tan)
        adj = self.hierarchy_adj.to(device=x_tan.device, dtype=x_tan.dtype).unsqueeze(0).expand(B * T, -1, -1)

        for linear, norm in zip(self.graph_linears, self.graph_norms):
            agg_t = torch.matmul(adj, self._from_poincare(x_p))
            x_t = self._from_poincare(x_p)
            x_t = norm(x_t + F.gelu(linear(agg_t)))
            x_t = self.dropout(x_t)
            x_p = self._to_poincare(x_t)

        return self._from_poincare(x_p).view(B, T, N, D)

    def _attend_local(self, q_p, text_feat, scale):
        k = self._reshape_heads(self.text_key(text_feat))
        v = self._reshape_heads(self.text_value(text_feat))
        k_p = self._to_poincare(k)
        v_t = self._from_poincare(self._to_poincare(v))

        logits = -self.manifold.sqdist(q_p.unsqueeze(3), k_p.unsqueeze(2), dim=-1)
        attn = F.softmax(logits * scale, dim=-1)
        out_t = torch.matmul(self.dropout(attn), v_t)
        return self._merge_heads(out_t)

    def _attend_global(self, q_p, sentence_feat, scale):
        k = self._reshape_heads(self.sentence_key(sentence_feat))
        v = self._reshape_heads(self.sentence_value(sentence_feat))
        k_p = self._to_poincare(k)
        v_t = self._from_poincare(self._to_poincare(v))

        logits = -self.manifold.sqdist(q_p.unsqueeze(3), k_p.unsqueeze(2), dim=-1)
        attn = F.softmax(logits * scale, dim=-1)
        out_t = torch.matmul(self.dropout(attn), v_t)
        return self._merge_heads(out_t)

    def _poincare_cross_attention(self, motion_feat, hierarchy_feat, text_feat, sentence_feat):
        q = self._reshape_heads(self.motion_query(motion_feat + hierarchy_feat))
        q_p = self._to_poincare(q)
        scale = self.tau / math.sqrt(self.head_dim)

        if self.fusionway == "Local":
            return self._attend_local(q_p, text_feat, scale)
        if self.fusionway == "Global":
            return self._attend_global(q_p, sentence_feat, scale)

        local_feat = self._attend_local(q_p, text_feat, scale)
        global_feat = self._attend_global(q_p, sentence_feat, scale)
        lg_alpha = torch.sigmoid(self.local_global_gate)
        return (1.0 - lg_alpha) * local_feat + lg_alpha * global_feat

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        motion_feat = self.norm(input_tensor)
        text_feat = self.text_norm(condition_tensor)

        if text_condition_tensor is None:
            text_condition_tensor = condition_tensor.mean(dim=1, keepdim=True)
        elif text_condition_tensor.dim() == 2:
            text_condition_tensor = text_condition_tensor.unsqueeze(1)

        sentence_feat = self.text_norm(text_condition_tensor)

        hierarchy_nodes = self._build_hierarchy_nodes(motion_feat)
        hierarchy_nodes = self._poincare_graph_conv(hierarchy_nodes)

        node_scores = self.node_pool(hierarchy_nodes).squeeze(-1)
        node_weights = F.softmax(node_scores, dim=-1)
        hierarchy_feat = torch.sum(node_weights.unsqueeze(-1) * hierarchy_nodes, dim=2)

        aligned_text = self._poincare_cross_attention(
            motion_feat=motion_feat,
            hierarchy_feat=hierarchy_feat,
            text_feat=text_feat,
            sentence_feat=sentence_feat,
        )

        mix = torch.cat([motion_feat, hierarchy_feat, aligned_text], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(mix))
        alpha = torch.sigmoid(self.alpha)

        if self.fusionway == "Local":
            blend_feat = aligned_text
        elif self.fusionway == "Global":
            blend_feat = hierarchy_feat
        else:
            blend_feat = (1.0 - alpha) * hierarchy_feat + alpha * aligned_text

        fused = motion_feat + gate * blend_feat
        fused = self.tangent_norm(fused)
        return self.out_projection(fused)


class PoincareCMHAttentionV15Hybrid(nn.Module):
    """
    V15 Hybrid (Lorentz Hierarchical Graph + Cross Attention)

    motion_feat 拆分为 11 个部位节点：
    ['root', 'backbone', 'head', 'r_lu', 'r_ll', 'l_lu', 'l_ll', 'r_au', 'r_al', 'l_au', 'l_al']

    层次关系：
    - L1: root
    - L2: backbone, r_lu, l_lu
    - L3: head, r_au, l_au
    - L4: r_ll, l_ll, r_al, l_al

    图连接：
    - root <-> backbone, r_lu, l_lu
    - backbone <-> head, r_au, l_au
    - r_au <-> r_al
    - l_au <-> l_al
    - r_lu <-> r_ll
    - l_lu <-> l_ll

    在该树图上执行 Lorentz 双曲图卷积，随后通过交叉注意力对齐文本。
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0, momentum=0.1, fusionway="Global"):
        super().__init__()
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.num_heads = num_heads
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-6

        self.part_names = [
            "root", "backbone", "head", "r_lu", "r_ll", "l_lu", "l_ll", "r_au", "r_al", "l_au", "l_al"
        ]
        self.num_parts = len(self.part_names)
        self.total_nodes = self.num_parts

        self.fusion_options = ["Local", "Global", "Hybrid"]
        if fusionway not in self.fusion_options:
            raise ValueError(f"fusionway must be one of {self.fusion_options}, got {fusionway}")
        self.fusionway = fusionway

        momentum = min(max(momentum, 1e-4), 1 - 1e-4)
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

        # ===== motion_feat -> 11 部位节点 =====
        self.part_proj = nn.Linear(latent_dim, self.num_parts * latent_dim)
        self.part_bias = nn.Parameter(torch.randn(1, 1, self.num_parts, latent_dim) * 0.02)
        self.part_refine = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # ===== Lorentz 双曲图卷积 =====
        self.graph_linears = nn.ModuleList([
            nn.Linear(latent_dim, latent_dim),
            nn.Linear(latent_dim, latent_dim),
        ])
        self.graph_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim),
            nn.LayerNorm(latent_dim),
        ])

        # ===== 文本对齐 =====
        self.motion_query = nn.Linear(latent_dim, latent_dim)
        self.text_key = nn.Linear(text_latent_dim, latent_dim)
        self.text_value = nn.Linear(text_latent_dim, latent_dim)
        self.sentence_key = nn.Linear(text_latent_dim, latent_dim)
        self.sentence_value = nn.Linear(text_latent_dim, latent_dim)
        self.node_pool = nn.Linear(latent_dim, 1)
        self.tau = nn.Parameter(torch.tensor([1.0]))

        # ===== 输出融合 =====
        self.alpha = nn.Parameter(torch.tensor([float(torch.logit(torch.tensor(momentum)))]))
        self.local_global_gate = nn.Parameter(torch.tensor([0.0]))
        self.fusion_gate = nn.Linear(latent_dim * 3, latent_dim)
        self.out_projection = nn.Linear(latent_dim, latent_dim)

        self.register_buffer("hierarchy_adj", self._build_hierarchy_adj())

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_hierarchy_adj(self):
        adj = torch.eye(self.total_nodes)
        idx = {name: i for i, name in enumerate(self.part_names)}

        edges = [
            ("root", "backbone"),
            ("root", "r_lu"),
            ("root", "l_lu"),
            ("backbone", "head"),
            ("backbone", "r_au"),
            ("backbone", "l_au"),
            ("r_au", "r_al"),
            ("l_au", "l_al"),
            ("r_lu", "r_ll"),
            ("l_lu", "l_ll"),
        ]

        for a, b in edges:
            i, j = idx[a], idx[b]
            adj[i, j] = 1.0
            adj[j, i] = 1.0

        degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / degree

    def _reshape_heads(self, x):
        B, L, D = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        B, H, L, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * Dh)

    def _to_lorentz(self, x):
        zeros = torch.zeros(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        max_norm = torch.rsqrt(self.curr_c).to(dtype=x.dtype, device=x.device)
        x = x * torch.clamp(max_norm / x_norm, max=1.0)
        tangent = torch.cat([zeros, x], dim=-1)
        return self.manifold.proj(self.manifold.expmap0(tangent))

    def _from_lorentz(self, x):
        tangent = self.manifold.logmap0(x)
        return tangent[..., 1:]

    def _build_hierarchy_nodes(self, motion_feat):
        B, T, D = motion_feat.shape
        part_nodes = self.part_proj(motion_feat).view(B, T, self.num_parts, D)
        part_nodes = self.part_refine(part_nodes + self.part_bias)
        return part_nodes

    def _lorentz_graph_conv(self, node_tensor):
        B, T, N, D = node_tensor.shape
        x_tan = node_tensor.reshape(B * T, N, D)
        x_lorentz = self._to_lorentz(x_tan)
        adj = self.hierarchy_adj.to(device=x_tan.device, dtype=x_tan.dtype).unsqueeze(0).expand(B * T, -1, -1)

        for linear, norm in zip(self.graph_linears, self.graph_norms):
            agg_lorentz = self.manifold.lorentzian_centroid(x_lorentz, adj)
            agg_tan = self._from_lorentz(agg_lorentz)
            x_tan = self._from_lorentz(x_lorentz)
            x_tan = norm(x_tan + F.gelu(linear(agg_tan)))
            x_tan = self.dropout(x_tan)
            x_lorentz = self._to_lorentz(x_tan)

        return self._from_lorentz(x_lorentz).view(B, T, N, D)

    def _lorentz_cross_attention(self, motion_feat, hierarchy_feat, text_feat, sentence_feat):
        q = self._reshape_heads(self.motion_query(motion_feat + hierarchy_feat))
        q_l = self._to_lorentz(q)
        scale = self.tau / math.sqrt(self.head_dim)

        local_aligned = None
        global_aligned = None

        if self.fusionway in ["Local", "Hybrid"]:
            k_local = self._reshape_heads(self.text_key(text_feat))
            v_local = self._reshape_heads(self.text_value(text_feat))
            k_local_l = self._to_lorentz(k_local)
            v_local_l = self._to_lorentz(v_local)

            local_logits = 2 * self.curr_c + 2 * self.manifold.l_inner(q_l.unsqueeze(3), k_local_l.unsqueeze(2))
            local_attn = F.softmax(local_logits * scale, dim=-1)
            local_attn = self.dropout(local_attn)
            local_l = self.manifold.lorentzian_centroid(v_local_l, local_attn)
            local_aligned = self._merge_heads(self._from_lorentz(local_l))

        if self.fusionway in ["Global", "Hybrid"]:
            k_global = self._reshape_heads(self.sentence_key(sentence_feat))
            v_global = self._reshape_heads(self.sentence_value(sentence_feat))
            k_global_l = self._to_lorentz(k_global)
            v_global_l = self._to_lorentz(v_global)

            global_logits = 2 * self.curr_c + 2 * self.manifold.l_inner(q_l.unsqueeze(3), k_global_l.unsqueeze(2))
            global_attn = F.softmax(global_logits * scale, dim=-1)
            global_attn = self.dropout(global_attn)
            global_l = self.manifold.lorentzian_centroid(v_global_l, global_attn)
            global_aligned = self._merge_heads(self._from_lorentz(global_l))

        if self.fusionway == "Local":
            return local_aligned
        if self.fusionway == "Global":
            return global_aligned

        lg_alpha = torch.sigmoid(self.local_global_gate)
        return (1.0 - lg_alpha) * local_aligned + lg_alpha * global_aligned

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        motion_feat = self.norm(input_tensor)
        text_feat = self.text_norm(condition_tensor)

        if text_condition_tensor is None:
            text_condition_tensor = condition_tensor.mean(dim=1, keepdim=True)
        elif text_condition_tensor.dim() == 2:
            text_condition_tensor = text_condition_tensor.unsqueeze(1)

        sentence_feat = self.text_norm(text_condition_tensor)

        hierarchy_nodes = self._build_hierarchy_nodes(motion_feat)
        hierarchy_nodes = self._lorentz_graph_conv(hierarchy_nodes)

        node_scores = self.node_pool(hierarchy_nodes).squeeze(-1)
        node_weights = F.softmax(node_scores, dim=-1)
        hierarchy_feat = torch.sum(node_weights.unsqueeze(-1) * hierarchy_nodes, dim=2)

        aligned_text = self._lorentz_cross_attention(
            motion_feat=motion_feat,
            hierarchy_feat=hierarchy_feat,
            text_feat=text_feat,
            sentence_feat=sentence_feat,
        )

        mix = torch.cat([motion_feat, hierarchy_feat, aligned_text], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(mix))
        alpha = torch.sigmoid(self.alpha)

        if self.fusionway == "Local":
            blend_feat = aligned_text
        elif self.fusionway == "Global":
            blend_feat = hierarchy_feat
        else:
            blend_feat = (1.0 - alpha) * hierarchy_feat + alpha * aligned_text

        fused = motion_feat + gate * blend_feat
        fused = self.tangent_norm(fused)
        return self.out_projection(fused)


class PoincareCMHAttentionV16Lite(nn.Module):
    """
    V16 Lite (Low-Memory):
    - 同 V15 的 11 节点 Lorentz 层次图结构
    - 更少图卷积层（默认 1 层）
    - 优先单路文本对齐（默认 Global）
    - 通过轻量化设计减少 GPU 占用
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0,
                 momentum=0.1, fusionway="Global", graph_layers=1):
        super().__init__()
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.num_heads = num_heads
        assert latent_dim % num_heads == 0, "latent_dim 必须能被 num_heads 整除"
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-6

        self.part_names = [
            "root", "backbone", "head", "r_lu", "r_ll", "l_lu", "l_ll", "r_au", "r_al", "l_au", "l_al"
        ]
        self.num_parts = len(self.part_names)

        self.fusion_options = ["Local", "Global", "Hybrid"]
        if fusionway not in self.fusion_options:
            raise ValueError(f"fusionway must be one of {self.fusion_options}, got {fusionway}")
        self.fusionway = fusionway

        momentum = min(max(momentum, 1e-4), 1 - 1e-4)
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.part_proj = nn.Linear(latent_dim, self.num_parts * latent_dim)
        self.part_bias = nn.Parameter(torch.randn(1, 1, self.num_parts, latent_dim) * 0.02)
        self.part_refine = nn.Linear(latent_dim, latent_dim)

        graph_layers = max(1, int(graph_layers))
        self.graph_linears = nn.ModuleList([nn.Linear(latent_dim, latent_dim) for _ in range(graph_layers)])
        self.graph_norms = nn.ModuleList([nn.LayerNorm(latent_dim) for _ in range(graph_layers)])

        self.motion_query = nn.Linear(latent_dim, latent_dim)
        self.text_key = nn.Linear(text_latent_dim, latent_dim)
        self.text_value = nn.Linear(text_latent_dim, latent_dim)
        self.sentence_key = nn.Linear(text_latent_dim, latent_dim)
        self.sentence_value = nn.Linear(text_latent_dim, latent_dim)
        self.node_pool = nn.Linear(latent_dim, 1)
        self.tau = nn.Parameter(torch.tensor([1.0]))

        self.alpha = nn.Parameter(torch.tensor([float(torch.logit(torch.tensor(momentum)))]))
        self.local_global_gate = nn.Parameter(torch.tensor([0.0]))
        self.fusion_gate = nn.Linear(latent_dim * 3, latent_dim)
        self.out_projection = nn.Linear(latent_dim, latent_dim)

        self.register_buffer("hierarchy_adj", self._build_hierarchy_adj())

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_hierarchy_adj(self):
        adj = torch.eye(self.num_parts)
        idx = {name: i for i, name in enumerate(self.part_names)}
        edges = [
            ("root", "backbone"),
            ("root", "r_lu"),
            ("root", "l_lu"),
            ("backbone", "head"),
            ("backbone", "r_au"),
            ("backbone", "l_au"),
            ("r_au", "r_al"),
            ("l_au", "l_al"),
            ("r_lu", "r_ll"),
            ("l_lu", "l_ll"),
        ]
        for a, b in edges:
            i, j = idx[a], idx[b]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / degree

    def _reshape_heads(self, x):
        B, L, D = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        B, H, L, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * Dh)

    def _to_lorentz(self, x):
        zeros = torch.zeros(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        max_norm = torch.rsqrt(self.curr_c).to(dtype=x.dtype, device=x.device)
        x = x * torch.clamp(max_norm / x_norm, max=1.0)
        tangent = torch.cat([zeros, x], dim=-1)
        return self.manifold.proj(self.manifold.expmap0(tangent))

    def _from_lorentz(self, x):
        return self.manifold.logmap0(x)[..., 1:]

    def _build_hierarchy_nodes(self, motion_feat):
        B, T, D = motion_feat.shape
        part_nodes = self.part_proj(motion_feat).view(B, T, self.num_parts, D)
        return self.part_refine(part_nodes + self.part_bias)

    def _lorentz_graph_conv(self, node_tensor):
        B, T, N, D = node_tensor.shape
        x_tan = node_tensor.reshape(B * T, N, D)
        x_l = self._to_lorentz(x_tan)
        adj = self.hierarchy_adj.to(device=x_tan.device, dtype=x_tan.dtype).unsqueeze(0).expand(B * T, -1, -1)

        for linear, norm in zip(self.graph_linears, self.graph_norms):
            agg_l = self.manifold.lorentzian_centroid(x_l, adj)
            agg_t = self._from_lorentz(agg_l)
            x_t = self._from_lorentz(x_l)
            x_t = norm(x_t + linear(agg_t))
            x_t = self.dropout(x_t)
            x_l = self._to_lorentz(x_t)

        return self._from_lorentz(x_l).view(B, T, N, D)

    def _attend_local(self, q_l, text_feat, scale):
        k = self._reshape_heads(self.text_key(text_feat))
        v = self._reshape_heads(self.text_value(text_feat))
        k_l = self._to_lorentz(k)
        v_l = self._to_lorentz(v)
        logits = 2 * self.curr_c + 2 * self.manifold.l_inner(q_l.unsqueeze(3), k_l.unsqueeze(2))
        attn = F.softmax(logits * scale, dim=-1)
        out_l = self.manifold.lorentzian_centroid(v_l, self.dropout(attn))
        return self._merge_heads(self._from_lorentz(out_l))

    def _attend_global(self, q_l, sentence_feat, scale):
        k = self._reshape_heads(self.sentence_key(sentence_feat))
        v = self._reshape_heads(self.sentence_value(sentence_feat))
        k_l = self._to_lorentz(k)
        v_l = self._to_lorentz(v)
        logits = 2 * self.curr_c + 2 * self.manifold.l_inner(q_l.unsqueeze(3), k_l.unsqueeze(2))
        attn = F.softmax(logits * scale, dim=-1)
        out_l = self.manifold.lorentzian_centroid(v_l, self.dropout(attn))
        return self._merge_heads(self._from_lorentz(out_l))

    def _lorentz_cross_attention(self, motion_feat, hierarchy_feat, text_feat, sentence_feat):
        q = self._reshape_heads(self.motion_query(motion_feat + hierarchy_feat))
        q_l = self._to_lorentz(q)
        scale = self.tau / math.sqrt(self.head_dim)

        if self.fusionway == "Local":
            return self._attend_local(q_l, text_feat, scale)
        if self.fusionway == "Global":
            return self._attend_global(q_l, sentence_feat, scale)

        local_feat = self._attend_local(q_l, text_feat, scale)
        global_feat = self._attend_global(q_l, sentence_feat, scale)
        lg_alpha = torch.sigmoid(self.local_global_gate)
        return (1.0 - lg_alpha) * local_feat + lg_alpha * global_feat

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        motion_feat = self.norm(input_tensor)
        text_feat = self.text_norm(condition_tensor)

        if text_condition_tensor is None:
            text_condition_tensor = condition_tensor.mean(dim=1, keepdim=True)
        elif text_condition_tensor.dim() == 2:
            text_condition_tensor = text_condition_tensor.unsqueeze(1)

        sentence_feat = self.text_norm(text_condition_tensor)

        hierarchy_nodes = self._build_hierarchy_nodes(motion_feat)
        hierarchy_nodes = self._lorentz_graph_conv(hierarchy_nodes)
        node_scores = self.node_pool(hierarchy_nodes).squeeze(-1)
        node_weights = F.softmax(node_scores, dim=-1)
        hierarchy_feat = torch.sum(node_weights.unsqueeze(-1) * hierarchy_nodes, dim=2)

        aligned_text = self._lorentz_cross_attention(
            motion_feat=motion_feat,
            hierarchy_feat=hierarchy_feat,
            text_feat=text_feat,
            sentence_feat=sentence_feat,
        )

        mix = torch.cat([motion_feat, hierarchy_feat, aligned_text], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(mix))
        alpha = torch.sigmoid(self.alpha)

        if self.fusionway == "Local":
            blend_feat = aligned_text
        elif self.fusionway == "Global":
            blend_feat = hierarchy_feat
        else:
            blend_feat = (1.0 - alpha) * hierarchy_feat + alpha * aligned_text

        fused = motion_feat + gate * blend_feat
        fused = self.tangent_norm(fused)
        return self.out_projection(fused)



class PoincareCMHAttentionV17OT(nn.Module):
    """
    V17 OT:
    - 使用 Poincare 双曲图卷积建模行为层次特征
    - 使用熵正则最优传输（Sinkhorn）对齐文本特征与行为特征
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0,
                 momentum=0.1, sinkhorn_iters=6, ot_epsilon=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.num_heads = num_heads
        self.eps = 1e-6
        self.sinkhorn_iters = sinkhorn_iters
        self.ot_epsilon = ot_epsilon

        self.part_names = [
            "root", "backbone", "head", "r_lu", "r_ll", "l_lu", "l_ll", "r_au", "r_al", "l_au", "l_al"
        ]
        self.num_parts = len(self.part_names)

        momentum = min(max(momentum, 1e-4), 1 - 1e-4)
        self.manifold = PoincareBall(c=c)

        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.part_proj = nn.Linear(latent_dim, self.num_parts * latent_dim)
        self.part_bias = nn.Parameter(torch.randn(1, 1, self.num_parts, latent_dim) * 0.02)
        self.part_refine = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        self.graph_linears = nn.ModuleList([
            nn.Linear(latent_dim, latent_dim),
            nn.Linear(latent_dim, latent_dim),
        ])
        self.graph_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim),
            nn.LayerNorm(latent_dim),
        ])

        self.behavior_proj = nn.Linear(latent_dim, latent_dim)
        self.text_key = nn.Linear(text_latent_dim, latent_dim)
        self.text_value = nn.Linear(text_latent_dim, latent_dim)
        self.ot_temperature = nn.Parameter(torch.tensor([0.0]))

        self.node_pool = nn.Linear(latent_dim, 1)
        self.alpha = nn.Parameter(torch.tensor([float(torch.logit(torch.tensor(momentum)))]))
        self.fusion_gate = nn.Linear(latent_dim * 3, latent_dim)
        self.out_projection = nn.Linear(latent_dim, latent_dim)

        self.register_buffer("hierarchy_adj", self._build_hierarchy_adj())

    def _build_hierarchy_adj(self):
        adj = torch.eye(self.num_parts)
        idx = {name: i for i, name in enumerate(self.part_names)}
        edges = [
            ("root", "backbone"),
            ("root", "r_lu"),
            ("root", "l_lu"),
            ("backbone", "head"),
            ("backbone", "r_au"),
            ("backbone", "l_au"),
            ("r_au", "r_al"),
            ("l_au", "l_al"),
            ("r_lu", "r_ll"),
            ("l_lu", "l_ll"),
        ]
        for a, b in edges:
            i, j = idx[a], idx[b]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / degree

    def _to_poincare(self, x):
        x = self.manifold.expmap0(x, dim=-1)
        return self.manifold.proj(x, dim=-1)

    def _from_poincare(self, x):
        return self.manifold.logmap0(x, dim=-1)

    def _build_hierarchy_nodes(self, motion_feat):
        B, T, D = motion_feat.shape
        part_nodes = self.part_proj(motion_feat).view(B, T, self.num_parts, D)
        return self.part_refine(part_nodes + self.part_bias)

    def _hyperbolic_graph_conv(self, node_tensor):
        B, T, N, D = node_tensor.shape
        x_t = node_tensor.reshape(B * T, N, D)
        x_p = self._to_poincare(x_t)
        adj = self.hierarchy_adj.to(device=x_t.device, dtype=x_t.dtype).unsqueeze(0).expand(B * T, -1, -1)

        for linear, norm in zip(self.graph_linears, self.graph_norms):
            agg_t = torch.matmul(adj, self._from_poincare(x_p))
            cur_t = self._from_poincare(x_p)
            cur_t = norm(cur_t + F.gelu(linear(agg_t)))
            cur_t = self.dropout(cur_t)
            x_p = self._to_poincare(cur_t)

        return self._from_poincare(x_p).view(B, T, N, D)

    def _sinkhorn_transport(self, cost):
        # cost: [B, T, M]
        B, T, M = cost.shape
        log_a = -math.log(max(T, 1)) * torch.ones(B, T, device=cost.device, dtype=cost.dtype)
        log_b = -math.log(max(M, 1)) * torch.ones(B, M, device=cost.device, dtype=cost.dtype)

        log_K = -cost / (self.ot_epsilon + self.eps)
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)

        for _ in range(self.sinkhorn_iters):
            u = log_a - torch.logsumexp(log_K + v.unsqueeze(1), dim=-1)
            v = log_b - torch.logsumexp(log_K + u.unsqueeze(-1), dim=1)

        log_pi = log_K + u.unsqueeze(-1) + v.unsqueeze(1)
        pi = torch.exp(log_pi)
        return pi / pi.sum(dim=-1, keepdim=True).clamp_min(self.eps)

    def _ot_align(self, behavior_feat, text_tokens):
        q = self.behavior_proj(behavior_feat)
        k = self.text_key(text_tokens)
        v = self.text_value(text_tokens)

        q_p = self._to_poincare(q)
        k_p = self._to_poincare(k)

        cost = self.manifold.sqdist(q_p.unsqueeze(2), k_p.unsqueeze(1), dim=-1)
        cost = cost * torch.exp(self.ot_temperature)
        pi = self._sinkhorn_transport(cost)
        return torch.matmul(pi, v)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        motion_feat = self.norm(input_tensor)
        text_feat = self.text_norm(condition_tensor)

        if text_condition_tensor is None:
            text_condition_tensor = condition_tensor.mean(dim=1, keepdim=True)
        elif text_condition_tensor.dim() == 2:
            text_condition_tensor = text_condition_tensor.unsqueeze(1)

        sentence_feat = self.text_norm(text_condition_tensor)

        hierarchy_nodes = self._build_hierarchy_nodes(motion_feat)
        hierarchy_nodes = self._hyperbolic_graph_conv(hierarchy_nodes)

        node_scores = self.node_pool(hierarchy_nodes).squeeze(-1)
        node_weights = F.softmax(node_scores, dim=-1)
        hierarchy_feat = torch.sum(node_weights.unsqueeze(-1) * hierarchy_nodes, dim=2)

        text_tokens = torch.cat([sentence_feat, text_feat], dim=1)
        aligned_text = self._ot_align(hierarchy_feat, text_tokens)

        mix = torch.cat([motion_feat, hierarchy_feat, aligned_text], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(mix))
        alpha = torch.sigmoid(self.alpha)

        fused = motion_feat + gate * ((1.0 - alpha) * hierarchy_feat + alpha * aligned_text)
        fused = self.tangent_norm(fused)
        return self.out_projection(fused)


class PoincareCMHAttentionV18Lorentz(nn.Module):
    """
    V18 Lorentz + OT:
    - 使用 Lorentz 双曲图卷积建模行为层次特征
    - 使用熵正则最优传输（Sinkhorn）对齐文本特征与行为特征
    """
    def __init__(self, latent_dim=768, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0,
                 momentum=0.1, sinkhorn_iters=6, ot_epsilon=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.num_heads = num_heads
        self.eps = 1e-6
        self.sinkhorn_iters = sinkhorn_iters
        self.ot_epsilon = ot_epsilon

        self.part_names = [
            "root", "backbone", "head", "r_lu", "r_ll", "l_lu", "l_ll", "r_au", "r_al", "l_au", "l_al"
        ]
        self.num_parts = len(self.part_names)

        momentum = min(max(momentum, 1e-4), 1 - 1e-4)
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.part_proj = nn.Linear(latent_dim, self.num_parts * latent_dim)
        self.part_bias = nn.Parameter(torch.randn(1, 1, self.num_parts, latent_dim) * 0.02)
        self.part_refine = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        self.graph_linears = nn.ModuleList([
            nn.Linear(latent_dim, latent_dim),
            nn.Linear(latent_dim, latent_dim),
        ])
        self.graph_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim),
            nn.LayerNorm(latent_dim),
        ])

        self.behavior_proj = nn.Linear(latent_dim, latent_dim)
        self.text_key = nn.Linear(text_latent_dim, latent_dim)
        self.text_value = nn.Linear(text_latent_dim, latent_dim)
        self.ot_temperature = nn.Parameter(torch.tensor([0.0]))

        self.node_pool = nn.Linear(latent_dim, 1)
        self.alpha = nn.Parameter(torch.tensor([float(torch.logit(torch.tensor(momentum)))]))
        self.fusion_gate = nn.Linear(latent_dim * 3, latent_dim)
        self.out_projection = nn.Linear(latent_dim, latent_dim)

        self.register_buffer("hierarchy_adj", self._build_hierarchy_adj())

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_hierarchy_adj(self):
        adj = torch.eye(self.num_parts)
        idx = {name: i for i, name in enumerate(self.part_names)}
        edges = [
            ("root", "backbone"),
            ("root", "r_lu"),
            ("root", "l_lu"),
            ("backbone", "head"),
            ("backbone", "r_au"),
            ("backbone", "l_au"),
            ("r_au", "r_al"),
            ("l_au", "l_al"),
            ("r_lu", "r_ll"),
            ("l_lu", "l_ll"),
        ]
        for a, b in edges:
            i, j = idx[a], idx[b]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / degree

    def _to_lorentz(self, x):
        zeros = torch.zeros(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        max_norm = torch.rsqrt(self.curr_c).to(dtype=x.dtype, device=x.device)
        x = x * torch.clamp(max_norm / x_norm, max=1.0)
        tangent = torch.cat([zeros, x], dim=-1)
        return self.manifold.proj(self.manifold.expmap0(tangent))

    def _from_lorentz(self, x):
        return self.manifold.logmap0(x)[..., 1:]

    def _build_hierarchy_nodes(self, motion_feat):
        B, T, D = motion_feat.shape
        part_nodes = self.part_proj(motion_feat).view(B, T, self.num_parts, D)
        return self.part_refine(part_nodes + self.part_bias)

    def _hyperbolic_graph_conv(self, node_tensor):
        B, T, N, D = node_tensor.shape
        x_t = node_tensor.reshape(B * T, N, D)
        x_l = self._to_lorentz(x_t)
        adj = self.hierarchy_adj.to(device=x_t.device, dtype=x_t.dtype).unsqueeze(0).expand(B * T, -1, -1)

        for linear, norm in zip(self.graph_linears, self.graph_norms):
            agg_l = self.manifold.lorentzian_centroid(x_l, adj)
            agg_t = self._from_lorentz(agg_l)
            cur_t = self._from_lorentz(x_l)
            cur_t = norm(cur_t + F.gelu(linear(agg_t)))
            cur_t = self.dropout(cur_t)
            x_l = self._to_lorentz(cur_t)

        return self._from_lorentz(x_l).view(B, T, N, D)

    def _sinkhorn_transport(self, cost):
        # cost: [B, T, M]
        B, T, M = cost.shape
        log_a = -math.log(max(T, 1)) * torch.ones(B, T, device=cost.device, dtype=cost.dtype)
        log_b = -math.log(max(M, 1)) * torch.ones(B, M, device=cost.device, dtype=cost.dtype)

        log_K = -cost / (self.ot_epsilon + self.eps)
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)

        for _ in range(self.sinkhorn_iters):
            u = log_a - torch.logsumexp(log_K + v.unsqueeze(1), dim=-1)
            v = log_b - torch.logsumexp(log_K + u.unsqueeze(-1), dim=1)

        log_pi = log_K + u.unsqueeze(-1) + v.unsqueeze(1)
        pi = torch.exp(log_pi)
        return pi / pi.sum(dim=-1, keepdim=True).clamp_min(self.eps)

    def _ot_align(self, behavior_feat, text_tokens):
        q = self.behavior_proj(behavior_feat)
        k = self.text_key(text_tokens)
        v = self.text_value(text_tokens)

        q_l = self._to_lorentz(q)
        k_l = self._to_lorentz(k)

        # Lorentz 代价矩阵，使用负内积变体并做正化
        cost = -(2 * self.curr_c + 2 * self.manifold.l_inner(q_l.unsqueeze(2), k_l.unsqueeze(1)))
        cost = F.relu(cost) * torch.exp(self.ot_temperature)

        pi = self._sinkhorn_transport(cost)
        return torch.matmul(pi, v)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        motion_feat = self.norm(input_tensor)
        text_feat = self.text_norm(condition_tensor)

        if text_condition_tensor is None:
            text_condition_tensor = condition_tensor.mean(dim=1, keepdim=True)
        elif text_condition_tensor.dim() == 2:
            text_condition_tensor = text_condition_tensor.unsqueeze(1)

        sentence_feat = self.text_norm(text_condition_tensor)

        hierarchy_nodes = self._build_hierarchy_nodes(motion_feat)
        hierarchy_nodes = self._hyperbolic_graph_conv(hierarchy_nodes)

        node_scores = self.node_pool(hierarchy_nodes).squeeze(-1)
        node_weights = F.softmax(node_scores, dim=-1)
        hierarchy_feat = torch.sum(node_weights.unsqueeze(-1) * hierarchy_nodes, dim=2)

        text_tokens = torch.cat([sentence_feat, text_feat], dim=1)
        aligned_text = self._ot_align(hierarchy_feat, text_tokens)

        mix = torch.cat([motion_feat, hierarchy_feat, aligned_text], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(mix))
        alpha = torch.sigmoid(self.alpha)

        fused = motion_feat + gate * ((1.0 - alpha) * hierarchy_feat + alpha * aligned_text)
        fused = self.tangent_norm(fused)
        return self.out_projection(fused)


class PoincareCMHAttentionV11HybridGCN(nn.Module):
    """
    基于 Lorentz 流形的跨模态注意力机制 V11 (精简稳定版)
    适配输入维度 384，头数 6，去除了融合后的图卷积
    """
    def __init__(self, latent_dim=384, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads=6
        
        assert latent_dim % num_heads == 0, f"latent_dim ({latent_dim}) 必须能被 num_heads ({num_heads}) 整除"
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7

        # 超曲率参数
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        # 实际使用时需确保外部定义了 Lorentz 类
        # self.manifold = Lorentz(c=self.curr_c) 

        self.fusionway = "Hybrid" 

        # 线性映射层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 混合权重与缩放
        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, num_heads, 1, 1), init_alpha))
        self.tau = nn.Parameter(torch.tensor([1.0]))
        self.head_scale_bias = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

        # 头间图卷积 (仅用于 Query 的特征提取)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_head_graph_adj())

        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_head_graph_adj(self):
        adj = torch.eye(self.num_heads)
        edges = [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5)]
        for i, j in edges:
            if i < self.num_heads and j < self.num_heads:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def _head_graph_conv(self, x):
        """输入 x 形状: [B, H, T, Dh]"""
        B, H, T, Dh = x.shape
        # 为了矩阵乘法，转为 [B, T, H, Dh]
        x_bt = x.permute(0, 2, 1, 3) 
        adj = self.head_graph_adj # [H, H]
        
        # 聚合邻居头的信息
        agg = torch.einsum('ij,btjd->btid', adj, x_bt)
        out = self.head_graph_norm(x_bt + F.gelu(self.head_graph_linear(agg)))
        return out.permute(0, 2, 1, 3) # 回到 [B, H, T, Dh]

    def get_safe_dist(self, x, y):
        """
        计算双曲/欧氏距离。
        x: [B, H, T, Dh], y: [B, H, S, Dh]
        输出: [B, H, T, S]
        """
        # 注意：这里简化为欧氏，如果是庞加莱/洛伦兹，请替换为对应的 dist 逻辑
        return torch.cdist(x, y) 

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, D = input_tensor.shape
        
        # 1. Query 处理与头间通信
        q_proj = self.q_linear(self.layer_norm_q(input_tensor)) 
        # 切分为多头: [B, T, D] -> [B, T, H, Dh] -> [B, H, T, Dh]
        q_heads = q_proj.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q_heads = self._head_graph_conv(q_heads) 

        # 准备缩放因子
        scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)
        
        agg_local_eh = torch.zeros_like(q_heads)
        agg_global_eh = torch.zeros_like(q_heads)

        # 2. Local Fusion (局部模态交互)
        if self.fusionway in ["Local", "Hybrid"]:
            norm_cond = self.layer_norm_t(condition_tensor)
            k_local = self.k_linear(norm_cond).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
            v_local = self.v_linear(norm_cond).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

            dist_local = self.get_safe_dist(q_heads, k_local)
            attn_local = F.softmax(-dist_local * scale, dim=-1)
            agg_local_eh = torch.matmul(self.dropout(attn_local), v_local)

        # 3. Global Fusion (全局模态交互)
        if self.fusionway in ["Global", "Hybrid"] and text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor))
            # 这里的 k_global 形状为 [B, H, 1, Dh]
            k_global = g_e.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

            dist_global = self.get_safe_dist(q_heads, k_global) # [B, H, T, 1]
            attn_global = F.softmax(-dist_global * scale, dim=-2)
            agg_global_eh = attn_global * k_global

        # 4. 混合特征
        m = torch.sigmoid(self.alpha)
        if self.fusionway == "Hybrid":
            combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh
        elif self.fusionway == "Global":
            combined_eh = agg_global_eh
        else:
            combined_eh = agg_local_eh

        # 5. 残差与输出重塑
        # 将 input_tensor 提取的原始行为特征叠加回去
        # 关键重塑步骤：[B, H, T, Dh] -> [B, T, H, Dh] -> [B, T, D]
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        
        out_e = self.tangent_norm(out_e)
        out_e = self.out_projection(out_e)
        
        return out_e
    


class PoincareCMHAttentionV19HybridGCN(nn.Module):
    """
    基于 Lorentz 流形的跨模态注意力机制 V19 (部位节点拓扑版)
    核心逻辑：11个头分别对应人体的11个细粒度部位，并通过图卷积(GCN)实现部位间的物理约束通信。
    """
    def __init__(self, latent_dim=384, text_latent_dim=256, num_heads=6, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()
        # 强制 11 个头，对应 11 个部位节点
        self.num_heads = 11
        self.latent_dim = latent_dim
        
        # 自动计算每块的维度，确保能够整除
        assert latent_dim % self.num_heads == 0, f"latent_dim {latent_dim} 必须能被 11 整除"
        self.head_dim = latent_dim // self.num_heads
        self.eps = 1e-7 

        # 1. 可学习曲率与流形定义
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        # 假设 Lorentz 类支持传入当前曲率
        # self.manifold = Lorentz(c=self.curr_c) 

        # 2. 投影层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 3. 部位节点图卷积组件 (Inter-head GCN)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # 4. 动态参数
        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), init_alpha))
        self.tau = nn.Parameter(torch.tensor([1.0]))
        self.head_scale_bias = nn.Parameter(torch.zeros(1, self.num_heads, 1, 1))

        # 5. 归一化与输出
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_body_topology(self):
        """构建 11 节点的部位连接邻接矩阵"""
        # 节点顺序映射: 0:root, 1:backbone, 2:head, 3:r_lu, 4:r_ll, 5:l_lu, 6:l_ll, 7:r_au, 8:r_al, 9:l_au, 10:l_al
        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms: au -> al
            (3, 4), (5, 6)              # legs: lu -> ll
        ]
        for i, j in edges:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
        
        # 度归一化 (D^-1 * A)
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def _head_graph_conv(self, x):
        """
        在部位头之间进行信息交互
        x: [B, H, T, Dh]
        """
        B, H, T, Dh = x.shape
        x_bt = x.permute(0, 2, 1, 3) # [B, T, H, Dh]
        adj = self.head_graph_adj
        
        # 执行图卷积聚合部位邻居信息
        agg = torch.einsum('ij,btjd->btid', adj, x_bt)
        out = self.head_graph_norm(x_bt + F.gelu(self.head_graph_linear(agg)))
        return out.permute(0, 2, 1, 3) # [B, H, T, Dh]

    def to_lorentz_heads(self, x, B, L):
        """将线性特征切分为 11 个部位头并投影到流形"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        max_v = 1.0 / torch.sqrt(self.curr_c)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * torch.clamp(max_v / x_norm, max=1.0)
        # return self.manifold.expmap0(x)
        return x

    def get_safe_dist(self, x, y):
        """计算部位间的语义距离"""
        # 占位实现，实际应调用 Lorentz 距离
        return torch.cdist(x, y)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, D = input_tensor.shape
        
        # --- 1. Query 处理与部位间通信 ---
        # 这里的 input_tensor 已经是 [B, T, 384]
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        # 划分部位头并进行 GCN 交互 (让 Root 知道腿在动，Backbone 知道手在动)
        q_heads = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q_heads = self._head_graph_conv(q_heads) 
        
        # --- 2. 跨模态注意力融合 ---
        scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)
        agg_local_eh = torch.zeros_like(q_heads)
        agg_global_eh = torch.zeros_like(q_heads)

        # Local Fusion
        norm_cond = self.layer_norm_t(condition_tensor)
        k_local = self.k_linear(norm_cond).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v_local = self.v_linear(norm_cond).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        dist_local = self.get_safe_dist(q_heads, k_local)
        attn_local = F.softmax(-dist_local * scale, dim=-1)
        agg_local_eh = torch.matmul(self.dropout(attn_local), v_local)

        # Global Fusion
        if text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor))
            k_global = g_e.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
            dist_global = self.get_safe_dist(q_heads, k_global)
            attn_global = F.softmax(-dist_global * scale, dim=-2)
            agg_global_eh = attn_global * k_global

        # --- 3. 混合与部位增强 ---
        m = torch.sigmoid(self.alpha)
        combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh
        
        # 融合后的部位特征再次进行 GCN 通信 (确保部位间的一致性)
        # combined_eh = self._head_graph_conv(combined_eh)
        
        # 部位残差：将部位交互后的特征与原始行为 Query 叠加
        # combined_eh = combined_eh + q_heads

        # --- 4. 输出投影 ---
        # 严格执行 view 还原，确保输出维度是 self.latent_dim (384)
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.tangent_norm(out_e)
        out_e = self.out_projection(out_e)
        
        return out_e



class PoincareCMHAttentionV19HybridHGCN(nn.Module):
    """
    基于 Lorentz 流形的跨模态注意力机制 V19 (部位节点拓扑 + 严格流形映射版)
    核心逻辑：
    1. 11个头对应人体11个部位，通过 GCN 实现物理拓扑通信。
    2. 引入 V11 的范数裁剪与 Expmap0 映射，确保特征在双曲流形内的稳定性。
    3. 跨模态注意力在 Lorentz 空间计算，权重聚合在切空间完成。
    """
    def __init__(self, latent_dim=384, text_latent_dim=256, num_heads=11, dropout=0.1, c=1.0, momentum=0.1):
        super().__init__()
        self.num_heads = 11  # 固定为 11 部位
        self.latent_dim = latent_dim
        
        assert latent_dim % self.num_heads == 0, f"latent_dim {latent_dim} 必须能被 11 整除"
        self.head_dim = latent_dim // self.num_heads
        self.eps = 1e-7 

        # 1. 可学习曲率
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        # 假设 Lorentz 类已定义，能处理当前曲率
        self.manifold = Lorentz(c=self.curr_c) 

        # 2. 投影层
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 3. 部位节点图卷积组件 (切空间交互)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # 4. 多头动态参数
        init_alpha = float(torch.logit(torch.tensor(momentum)))
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), init_alpha))
        self.tau = nn.Parameter(torch.tensor([1.0]))
        self.head_scale_bias = nn.Parameter(torch.zeros(1, self.num_heads, 1, 1))

        # 5. 归一化与输出
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.tangent_norm = nn.LayerNorm(latent_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_body_topology(self):
        """构建 11 节点的部位连接邻接矩阵 (人体物理骨架简图)"""
        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms: upper -> lower
            (3, 4), (5, 6)             # legs: upper -> lower
        ]
        for i, j in edges:
            adj[i, j] = 1.0; adj[j, i] = 1.0
        
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def to_lorentz_heads(self, x, B, L):
        """
        核心模仿 V11：
        1. 划分多头
        2. 范数裁剪防止数值爆炸
        3. 指数映射到 Lorentz 流形
        """
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # 范数裁剪：确保切空间向量模长在安全范围内
        max_v = 1.0 / torch.sqrt(self.curr_c)
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        
        # 映射至流形 (这里假设 self.manifold.expmap0 已实现)
        return self.manifold.expmap0(x)

    def get_safe_dist(self, x, y):
        """计算数值安全的洛伦兹距离 (基于 V11 逻辑)"""
        # 洛伦兹内积 <x, y>_L = -x0y0 + x1y1 + ... + xny n
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        # 根据 Lorentz 距离公式处理
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def _head_graph_conv(self, x_heads):
        """
        在切空间进行部位间通信
        x_heads: [B, H, T, Dh]
        """
        B, H, T, Dh = x_heads.shape
        x_bt = x_heads.permute(0, 2, 1, 3) # [B, T, H, Dh]
        
        # 图卷积聚合部位邻居信息
        agg = torch.einsum('ij,btjd->btid', self.head_graph_adj, x_bt)
        out = self.head_graph_norm(x_bt + F.gelu(self.head_graph_linear(agg)))
        return out.permute(0, 2, 1, 3) # [B, H, T, Dh]

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, _ = input_tensor.shape
        
        # --- 1. Query 处理：切空间 GCN 交互 -> 映射至流形 ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_heads_tangent = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 部位间拓扑交互（在欧式切空间完成，因为 GCN 权重是欧式的）
        q_heads_tangent = self._head_graph_conv(q_heads_tangent)
        
        # 严格执行 V11 的流形映射
        q_lh = self.to_lorentz_heads(q_heads_tangent.transpose(1, 2).reshape(B, T, -1), B, T)

        # --- 2. 跨模态特征处理 ---
        scale = (self.tau * torch.exp(self.head_scale_bias)) / (self.head_dim ** 0.5)
        
        # Local 模态投影与映射
        norm_cond = self.layer_norm_t(condition_tensor)
        k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
        v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
        # 准备切空间值向量用于加权聚合
        v_local_eh = self.manifold.logmap0(v_local_lh) 

        # --- 3. 跨模态注意力计算 ---
        # Local Attention
        dist_local = self.get_safe_dist(q_lh, k_local_lh)
        attn_local = F.softmax(-dist_local * scale, dim=-1)
        agg_local_eh = torch.matmul(self.dropout(attn_local), v_local_eh)

        # Global Attention (锚点注入)
        agg_global_eh = torch.zeros_like(agg_local_eh)
        if text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1)
            
            dist_global = self.get_safe_dist(q_lh, k_global_lh)
            attn_global = F.softmax(-dist_global * scale, dim=-2)
            
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh

        # --- 4. 混合融合与输出 ---
        m = torch.sigmoid(self.alpha)
        combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh
        
        # 还原维度并进行切空间归一化 (V11 核心稳定性设计)
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.tangent_norm(out_e)
        out_e = self.out_projection(out_e)
        
        return out_e



class PoincareCMHOTAttentionV20_Concat(nn.Module):
    """
    V20 Hybrid HGCN-OT: 
    1. 11节点物理骨架切空间 GCN
    2. Lorentz 流形投影与范数裁剪
    3. 基于 Sinkhorn 迭代的双曲最优传输跨模态对齐
    """
    def __init__(self, latent_dim=384, text_latent_dim=256, num_heads=11, dropout=0.1, c=1.0):
        super().__init__()
        self.num_heads = num_heads=11
        self.latent_dim = latent_dim
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7

        # 1. 几何参数
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        # 2. 投影层 (Query/Key/Value)
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 3. 部位节点图卷积 (切空间拓扑通信)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # 4. 最优传输 (OT) 参数
        self.ot_eps = nn.Parameter(torch.tensor([0.05])) # 熵正则化系数
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.1)) # 混合门控
        self.tau = nn.Parameter(torch.tensor([1.0]))
        # 5. 归一化与输出
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)
        self.fusion_projection = nn.Linear(2 * self.head_dim, self.head_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_body_topology(self):
        """构建 11 节点的部位连接邻接矩阵 (人体物理骨架简图)"""
        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms: upper -> lower
            (3, 4), (5, 6)             # legs: upper -> lower
        ]
        for i, j in edges:
            adj[i, j] = 1.0; adj[j, i] = 1.0
        
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def to_lorentz_heads(self, x, B, L):
        """将切空间特征映射到 Lorentz 多头结构"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # 范数裁剪
        max_v = 1.0 / torch.sqrt(self.curr_c.clamp_min(1e-5))
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        return self.manifold.expmap0(x)

    def get_lorentz_dist(self, x, y):
        """计算数值安全的洛伦兹距离矩阵"""
        # x: [B, H, Tq, D], y: [B, H, Tk, D]
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def _sinkhorn_alignment(self, C, eps, max_iter=15):
        """双曲 Sinkhorn 迭代生成传输矩阵 P"""
        # C: 距离矩阵 [B, H, Tq, Tk]
        K = torch.exp(-C / eps)
        B, H, N, M = K.shape
        u = K.new_ones((B, H, N)) / N
        v = K.new_ones((B, H, M)) / M
        
        for _ in range(max_iter):
            u = 1.0 / (torch.matmul(K, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
            v = 1.0 / (torch.matmul(K.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)
        
        return u.unsqueeze(-1) * K * v.unsqueeze(-2)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, _ = input_tensor.shape
        # self.manifold.c = self.curr_c # 更新流形曲率

        # --- 1. Query: 切空间 GCN + Lorentz 映射 ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_heads_t = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 部位节点通信 (欧式切空间)
        agg = torch.einsum('ij,btjd->btid', self.head_graph_adj, q_heads_t.permute(0, 2, 1, 3))
        q_heads_t = self.head_graph_norm(q_heads_t + F.gelu(self.head_graph_linear(agg.permute(0, 2, 1, 3))))
        
        q_lh = self.to_lorentz_heads(q_heads_t.transpose(1, 2).reshape(B, T, -1), B, T)

        # --- 2. Key/Value: 跨模态局部特征 ---
        norm_cond = self.layer_norm_t(condition_tensor)
        k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
        v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
        v_local_eh = self.manifold.logmap0(v_local_lh)

        # --- 3. 基于最优传输的局部对齐 ---
        dist_matrix = self.get_lorentz_dist(q_lh, k_local_lh)
        # 使用 Sinkhorn 算子生成对齐权重
        ot_eps = F.softplus(self.ot_eps) + 1e-5
        ot_plan = self._sinkhorn_alignment(dist_matrix, eps=ot_eps)
        
        # 聚合 (注意 OT 权重是分布式的，通常需乘上序列长度 T 以匹配能量级)
        agg_local_eh = torch.matmul(self.dropout(ot_plan) * T, v_local_eh)

        # --- 4. 全局锚点注入 (可选) ---
        agg_global_eh = torch.zeros_like(agg_local_eh)
        if text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1)
            
            dist_global = self.get_lorentz_dist(q_lh, k_global_lh)
            attn_global = F.softmax(-dist_global / (self.tau * (self.head_dim**0.5)), dim=-2)
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh

        # --- 5. 混合输出 ---
        combined_eh = self.fusion_projection(
            torch.cat([agg_local_eh, agg_global_eh], dim=-1)
        )
        
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.out_projection(self.tangent_norm(out_e))
        
        return out_e


class PoincareCMHOTAttentionV20_Addition(nn.Module):
    """
    V20 Hybrid HGCN-OT: 
    1. 11节点物理骨架切空间 GCN
    2. Lorentz 流形投影与范数裁剪
    3. 基于 Sinkhorn 迭代的双曲最优传输跨模态对齐
    """
    def __init__(self, latent_dim=384, text_latent_dim=256, num_heads=11, dropout=0.1, c=1.0):
        super().__init__()
        self.num_heads = num_heads=11
        self.latent_dim = latent_dim
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7

        # 1. 几何参数
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        # 2. 投影层 (Query/Key/Value)
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 3. 部位节点图卷积 (切空间拓扑通信)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # 4. 最优传输 (OT) 参数
        self.ot_eps = nn.Parameter(torch.tensor([0.05])) # 熵正则化系数
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.1)) # 混合门控
        self.tau = nn.Parameter(torch.tensor([1.0]))

        # 5. 归一化与输出
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_body_topology(self):
        """构建 11 节点的部位连接邻接矩阵 (人体物理骨架简图)"""
        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms: upper -> lower
            (3, 4), (5, 6)             # legs: upper -> lower
        ]
        for i, j in edges:
            adj[i, j] = 1.0; adj[j, i] = 1.0
        
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def to_lorentz_heads(self, x, B, L):
        """将切空间特征映射到 Lorentz 多头结构"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # 范数裁剪
        max_v = 1.0 / torch.sqrt(self.curr_c.clamp_min(1e-5))
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        return self.manifold.expmap0(x)

    def get_lorentz_dist(self, x, y):
        """计算数值安全的洛伦兹距离矩阵"""
        # x: [B, H, Tq, D], y: [B, H, Tk, D]
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def _sinkhorn_alignment(self, C, eps, max_iter=15):
        """双曲 Sinkhorn 迭代生成传输矩阵 P"""
        # C: 距离矩阵 [B, H, Tq, Tk]
        K = torch.exp(-C / eps)
        B, H, N, M = K.shape
        u = K.new_ones((B, H, N)) / N
        v = K.new_ones((B, H, M)) / M
        
        for _ in range(max_iter):
            u = 1.0 / (torch.matmul(K, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
            v = 1.0 / (torch.matmul(K.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)
        
        return u.unsqueeze(-1) * K * v.unsqueeze(-2)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, _ = input_tensor.shape
        # self.manifold.c = self.curr_c # 更新流形曲率

        # --- 1. Query: 切空间 GCN + Lorentz 映射 ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_heads_t = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 部位节点通信 (欧式切空间)
        agg = torch.einsum('ij,btjd->btid', self.head_graph_adj, q_heads_t.permute(0, 2, 1, 3))
        q_heads_t = self.head_graph_norm(q_heads_t + F.gelu(self.head_graph_linear(agg.permute(0, 2, 1, 3))))
        
        q_lh = self.to_lorentz_heads(q_heads_t.transpose(1, 2).reshape(B, T, -1), B, T)

        # --- 2. Key/Value: 跨模态局部特征 ---
        norm_cond = self.layer_norm_t(condition_tensor)
        k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
        v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
        v_local_eh = self.manifold.logmap0(v_local_lh)

        # --- 3. 基于最优传输的局部对齐 ---
        dist_matrix = self.get_lorentz_dist(q_lh, k_local_lh)
        # 使用 Sinkhorn 算子生成对齐权重
        ot_eps = F.softplus(self.ot_eps) + 1e-5
        ot_plan = self._sinkhorn_alignment(dist_matrix, eps=ot_eps)
        
        # 聚合 (注意 OT 权重是分布式的，通常需乘上序列长度 T 以匹配能量级)
        agg_local_eh = torch.matmul(self.dropout(ot_plan) * T, v_local_eh)

        # --- 4. 全局锚点注入 (可选) ---
        agg_global_eh = torch.zeros_like(agg_local_eh)
        if text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1)
            
            dist_global = self.get_lorentz_dist(q_lh, k_global_lh)
            attn_global = F.softmax(-dist_global / (self.tau * (self.head_dim**0.5)), dim=-2)
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh

        # --- 5. 混合输出 ---
        m = torch.sigmoid(self.alpha)
        combined_eh = agg_local_eh + agg_global_eh
        
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.out_projection(self.tangent_norm(out_e))
        
        return out_e


class PoincareCMHOTAttentionV20(nn.Module):
    """
    V20 Hybrid HGCN-OT with selectable alignment geometry:
    1. 11节点物理骨架切空间 GCN
    2. Lorentz 流形投影或等参的欧式 identity 投影
    3. 基于 Sinkhorn 迭代的最优传输跨模态对齐

    ``geometry='hyperbolic'`` reproduces the original HBSA-H path.
    ``geometry='euclidean'`` is the controlled HBSA-E ablation: topology,
    Q/K/V projections, Sinkhorn, local/global branches and gated fusion stay
    unchanged; only exp/log maps and the Lorentz distance are replaced by
    identity maps and the Euclidean distance.
    """
    def __init__(
        self,
        latent_dim=384,
        text_latent_dim=256,
        num_heads=11,
        dropout=0.1,
        c=1.0,
        geometry="hyperbolic",
    ):
        super().__init__()
        if geometry not in {"hyperbolic", "euclidean"}:
            raise ValueError(
                "geometry must be 'hyperbolic' or 'euclidean', "
                f"got: {geometry}"
            )
        self.geometry = geometry
        self.num_heads = num_heads=11
        self.latent_dim = latent_dim
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7

        # 1. 几何参数
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        # 2. 投影层 (Query/Key/Value)
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 3. 部位节点图卷积 (切空间拓扑通信)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # 4. 最优传输 (OT) 参数
        self.ot_eps = nn.Parameter(torch.tensor([0.05])) # 熵正则化系数
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.1)) # 混合门控
        self.tau = nn.Parameter(torch.tensor([1.0]))

        # 5. 归一化与输出
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_body_topology(self):
        """构建 11 节点的部位连接邻接矩阵 (人体物理骨架简图)"""
        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms: upper -> lower
            (3, 4), (5, 6)             # legs: upper -> lower
        ]
        for i, j in edges:
            adj[i, j] = 1.0; adj[j, i] = 1.0
        
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def to_lorentz_heads(self, x, B, L):
        """Map features to the selected geometry's multi-head structure."""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        if self.geometry == "euclidean":
            return x

        # 范数裁剪
        max_v = 1.0 / torch.sqrt(self.curr_c.clamp_min(1e-5))
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        return self.manifold.expmap0(x)

    def get_lorentz_dist(self, x, y):
        """Compute the pairwise cost in the selected geometry."""
        # x: [B, H, Tq, D], y: [B, H, Tk, D]
        if self.geometry == "euclidean":
            # Use ||x-y||^2 = ||x||^2 + ||y||^2 - 2<x,y> instead of
            # materializing [B, H, Tq, Tk, D].  At the controlled training
            # setting (B=64, H=11, Tq=196, Tk=77, D=32), that broadcasted
            # tensor alone occupies about 1.27 GiB in fp32 and must also be
            # retained by autograd.  The Gram form is mathematically
            # equivalent and only creates [B, H, Tq, Tk] pairwise tensors.
            x_sq = x.square().sum(dim=-1, keepdim=True)
            y_sq = y.square().sum(dim=-1).unsqueeze(-2)
            cross = torch.matmul(x, y.transpose(-1, -2))
            dist_sq = (x_sq + y_sq - 2.0 * cross).clamp_min(0.0)
            return torch.sqrt(dist_sq + self.eps)

        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def geometry_to_tangent(self, x):
        """Return values in the common Euclidean aggregation space."""
        if self.geometry == "euclidean":
            return x
        return self.manifold.logmap0(x)

    def _sinkhorn_alignment(self, C, eps, max_iter=15):
        """双曲 Sinkhorn 迭代生成传输矩阵 P"""
        # C: 距离矩阵 [B, H, Tq, Tk]
        K = torch.exp(-C / eps)
        B, H, N, M = K.shape
        u = K.new_ones((B, H, N)) / N
        v = K.new_ones((B, H, M)) / M
        
        for _ in range(max_iter):
            u = 1.0 / (torch.matmul(K, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
            v = 1.0 / (torch.matmul(K.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)
        
        return u.unsqueeze(-1) * K * v.unsqueeze(-2)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, _ = input_tensor.shape
        # self.manifold.c = self.curr_c # 更新流形曲率

        # --- 1. Query: 切空间 GCN + Lorentz 映射 ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_heads_t = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 部位节点通信 (欧式切空间)
        agg = torch.einsum('ij,btjd->btid', self.head_graph_adj, q_heads_t.permute(0, 2, 1, 3))
        q_heads_t = self.head_graph_norm(q_heads_t + F.gelu(self.head_graph_linear(agg.permute(0, 2, 1, 3))))
        
        q_lh = self.to_lorentz_heads(q_heads_t.transpose(1, 2).reshape(B, T, -1), B, T)

        # --- 2. Key/Value: 跨模态局部特征 ---
        norm_cond = self.layer_norm_t(condition_tensor)
        k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
        v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
        v_local_eh = self.geometry_to_tangent(v_local_lh)

        # --- 3. 基于最优传输的局部对齐 ---
        dist_matrix = self.get_lorentz_dist(q_lh, k_local_lh)
        # 使用 Sinkhorn 算子生成对齐权重
        ot_eps = F.softplus(self.ot_eps) + 1e-5
        ot_plan = self._sinkhorn_alignment(dist_matrix, eps=ot_eps)
        
        # 聚合 (注意 OT 权重是分布式的，通常需乘上序列长度 T 以匹配能量级)
        agg_local_eh = torch.matmul(self.dropout(ot_plan) * T, v_local_eh)

        # --- 4. 全局锚点注入 (可选) ---
        agg_global_eh = torch.zeros_like(agg_local_eh)
        if text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1)
            
            dist_global = self.get_lorentz_dist(q_lh, k_global_lh)
            attn_global = F.softmax(-dist_global / (self.tau * (self.head_dim**0.5)), dim=-2)
            v_global_eh = self.geometry_to_tangent(k_global_lh)
            agg_global_eh = attn_global * v_global_eh

        # --- 5. 混合输出 ---
        m = torch.sigmoid(self.alpha)
        combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh
        
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.out_projection(self.tangent_norm(out_e))
        
        return out_e

class PoincareCMHOTAttentionV20_Local(nn.Module):
    """
    V20 Hybrid HGCN-OT: 
    1. 11节点物理骨架切空间 GCN
    2. Lorentz 流形投影与范数裁剪
    3. 基于 Sinkhorn 迭代的双曲最优传输跨模态对齐
    """
    def __init__(self, latent_dim=384, text_latent_dim=256, num_heads=11, dropout=0.1, c=1.0):
        super().__init__()
        self.num_heads = num_heads=11
        self.latent_dim = latent_dim
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7

        # 1. 几何参数
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        # 2. 投影层 (Query/Key/Value)
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 3. 部位节点图卷积 (切空间拓扑通信)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # 4. 最优传输 (OT) 参数
        self.ot_eps = nn.Parameter(torch.tensor([0.05])) # 熵正则化系数
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.1)) # 混合门控
        self.tau = nn.Parameter(torch.tensor([1.0]))

        # 5. 归一化与输出
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_body_topology(self):
        """构建 11 节点的部位连接邻接矩阵 (人体物理骨架简图)"""
        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms: upper -> lower
            (3, 4), (5, 6)             # legs: upper -> lower
        ]
        for i, j in edges:
            adj[i, j] = 1.0; adj[j, i] = 1.0
        
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def to_lorentz_heads(self, x, B, L):
        """将切空间特征映射到 Lorentz 多头结构"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # 范数裁剪
        max_v = 1.0 / torch.sqrt(self.curr_c.clamp_min(1e-5))
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        return self.manifold.expmap0(x)

    def get_lorentz_dist(self, x, y):
        """计算数值安全的洛伦兹距离矩阵"""
        # x: [B, H, Tq, D], y: [B, H, Tk, D]
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def _sinkhorn_alignment(self, C, eps, max_iter=15):
        """双曲 Sinkhorn 迭代生成传输矩阵 P"""
        # C: 距离矩阵 [B, H, Tq, Tk]
        K = torch.exp(-C / eps)
        B, H, N, M = K.shape
        u = K.new_ones((B, H, N)) / N
        v = K.new_ones((B, H, M)) / M
        
        for _ in range(max_iter):
            u = 1.0 / (torch.matmul(K, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
            v = 1.0 / (torch.matmul(K.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)
        
        return u.unsqueeze(-1) * K * v.unsqueeze(-2)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, _ = input_tensor.shape
        # self.manifold.c = self.curr_c # 更新流形曲率

        # --- 1. Query: 切空间 GCN + Lorentz 映射 ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_heads_t = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 部位节点通信 (欧式切空间)
        agg = torch.einsum('ij,btjd->btid', self.head_graph_adj, q_heads_t.permute(0, 2, 1, 3))
        q_heads_t = self.head_graph_norm(q_heads_t + F.gelu(self.head_graph_linear(agg.permute(0, 2, 1, 3))))
        
        q_lh = self.to_lorentz_heads(q_heads_t.transpose(1, 2).reshape(B, T, -1), B, T)

        # --- 2. Key/Value: 跨模态局部特征 ---
        norm_cond = self.layer_norm_t(condition_tensor)
        k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
        v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
        v_local_eh = self.manifold.logmap0(v_local_lh)

        # --- 3. 基于最优传输的局部对齐 ---
        dist_matrix = self.get_lorentz_dist(q_lh, k_local_lh)
        # 使用 Sinkhorn 算子生成对齐权重
        ot_eps = F.softplus(self.ot_eps) + 1e-5
        ot_plan = self._sinkhorn_alignment(dist_matrix, eps=ot_eps)
        
        # 聚合 (注意 OT 权重是分布式的，通常需乘上序列长度 T 以匹配能量级)
        agg_local_eh = torch.matmul(self.dropout(ot_plan) * T, v_local_eh)

        # --- 4. 全局锚点注入 (可选) ---
        agg_global_eh = torch.zeros_like(agg_local_eh)
        if text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1)
            
            dist_global = self.get_lorentz_dist(q_lh, k_global_lh)
            attn_global = F.softmax(-dist_global / (self.tau * (self.head_dim**0.5)), dim=-2)
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh

        # --- 5. 混合输出 ---
        m = torch.sigmoid(self.alpha)
        combined_eh = agg_local_eh 
        
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.out_projection(self.tangent_norm(out_e))
        
        return out_e

class PoincareCMHOTAttentionV20_Global(nn.Module):
    """
    V20 Hybrid HGCN-OT: 
    1. 11节点物理骨架切空间 GCN
    2. Lorentz 流形投影与范数裁剪
    3. 基于 Sinkhorn 迭代的双曲最优传输跨模态对齐
    """
    def __init__(self, latent_dim=384, text_latent_dim=256, num_heads=11, dropout=0.1, c=1.0):
        super().__init__()
        self.num_heads = num_heads=11
        self.latent_dim = latent_dim
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7

        # 1. 几何参数
        self.raw_c = nn.Parameter(torch.tensor([float(c)]))
        self.manifold = Lorentz(c=self.curr_c)

        # 2. 投影层 (Query/Key/Value)
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # 3. 部位节点图卷积 (切空间拓扑通信)
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # 4. 最优传输 (OT) 参数
        self.ot_eps = nn.Parameter(torch.tensor([0.05])) # 熵正则化系数
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.1)) # 混合门控
        self.tau = nn.Parameter(torch.tensor([1.0]))

        # 5. 归一化与输出
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_t = nn.LayerNorm(text_latent_dim)

    @property
    def curr_c(self):
        return F.softplus(self.raw_c) + self.eps

    def _build_body_topology(self):
        """构建 11 节点的部位连接邻接矩阵 (人体物理骨架简图)"""
        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms: upper -> lower
            (3, 4), (5, 6)             # legs: upper -> lower
        ]
        for i, j in edges:
            adj[i, j] = 1.0; adj[j, i] = 1.0
        
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def to_lorentz_heads(self, x, B, L):
        """将切空间特征映射到 Lorentz 多头结构"""
        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # 范数裁剪
        max_v = 1.0 / torch.sqrt(self.curr_c.clamp_min(1e-5))
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        x = x * (torch.clamp(max_v / x_norm, max=1.0))
        return self.manifold.expmap0(x)

    def get_lorentz_dist(self, x, y):
        """计算数值安全的洛伦兹距离矩阵"""
        # x: [B, H, Tq, D], y: [B, H, Tk, D]
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        dist_sq = F.relu(2 * self.curr_c + 2 * inner) + self.eps
        return torch.sqrt(dist_sq)

    def _sinkhorn_alignment(self, C, eps, max_iter=15):
        """双曲 Sinkhorn 迭代生成传输矩阵 P"""
        # C: 距离矩阵 [B, H, Tq, Tk]
        K = torch.exp(-C / eps)
        B, H, N, M = K.shape
        u = K.new_ones((B, H, N)) / N
        v = K.new_ones((B, H, M)) / M
        
        for _ in range(max_iter):
            u = 1.0 / (torch.matmul(K, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
            v = 1.0 / (torch.matmul(K.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)
        
        return u.unsqueeze(-1) * K * v.unsqueeze(-2)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        B, T, _ = input_tensor.shape
        # self.manifold.c = self.curr_c # 更新流形曲率

        # --- 1. Query: 切空间 GCN + Lorentz 映射 ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))
        q_heads_t = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 部位节点通信 (欧式切空间)
        agg = torch.einsum('ij,btjd->btid', self.head_graph_adj, q_heads_t.permute(0, 2, 1, 3))
        q_heads_t = self.head_graph_norm(q_heads_t + F.gelu(self.head_graph_linear(agg.permute(0, 2, 1, 3))))
        
        q_lh = self.to_lorentz_heads(q_heads_t.transpose(1, 2).reshape(B, T, -1), B, T)

        # --- 2. Key/Value: 跨模态局部特征 ---
        norm_cond = self.layer_norm_t(condition_tensor)
        k_local_lh = self.to_lorentz_heads(self.k_linear(norm_cond), B, norm_cond.size(1))
        v_local_lh = self.to_lorentz_heads(self.v_linear(norm_cond), B, norm_cond.size(1))
        v_local_eh = self.manifold.logmap0(v_local_lh)

        # --- 3. 基于最优传输的局部对齐 ---
        dist_matrix = self.get_lorentz_dist(q_lh, k_local_lh)
        # 使用 Sinkhorn 算子生成对齐权重
        ot_eps = F.softplus(self.ot_eps) + 1e-5
        ot_plan = self._sinkhorn_alignment(dist_matrix, eps=ot_eps)
        
        # 聚合 (注意 OT 权重是分布式的，通常需乘上序列长度 T 以匹配能量级)
        agg_local_eh = torch.matmul(self.dropout(ot_plan) * T, v_local_eh)

        # --- 4. 全局锚点注入 (可选) ---
        agg_global_eh = torch.zeros_like(agg_local_eh)
        if text_condition_tensor is not None:
            g_e = self.global_anchor_map(self.layer_norm_t(text_condition_tensor)).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(g_e, B, 1)
            
            dist_global = self.get_lorentz_dist(q_lh, k_global_lh)
            attn_global = F.softmax(-dist_global / (self.tau * (self.head_dim**0.5)), dim=-2)
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh

        # --- 5. 混合输出 ---
        m = torch.sigmoid(self.alpha)
        combined_eh = agg_global_eh
        
        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.out_projection(self.tangent_norm(out_e))
        
        return out_e


class PoincareCMHOTAttentionV21(nn.Module):
    """
    V20 Hybrid HGCN-OT (stable minimal revised version)

    保留设计：
    1. 11节点物理骨架切空间 GCN
    2. Lorentz 流形投影与范数裁剪
    3. 基于 Sinkhorn 迭代的双曲最优传输跨模态对齐
    4. 全局锚点注入

    关键修复：
    - 不再写死 num_heads
    - 增加 latent_dim % num_heads 校验
    - 固定曲率 c，避免 manifold.c 参数赋值报错
    - tau / ot_eps 使用正值约束
    - 全局注意力改为对 key 维 softmax
    - Sinkhorn 改成更标准的边缘约束版本
    - 增加输入 shape 检查
    """

    def __init__(
        self,
        latent_dim=384,
        text_latent_dim=256,
        num_heads=11,
        dropout=0.1,
        c=1.0,
        sinkhorn_iter=20,
    ):
        super().__init__()

        assert latent_dim % num_heads == 0, (
            f"latent_dim ({latent_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.num_heads = num_heads
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-7
        self.sinkhorn_iter = sinkhorn_iter
        self.c = float(c)

        # 几何流形：固定曲率，避免给 manifold.c 重新赋普通 Tensor 导致报错
        self.manifold = Lorentz(c=self.c)

        # Query / Key / Value 投影
        self.q_linear = nn.Linear(latent_dim, latent_dim)
        self.k_linear = nn.Linear(text_latent_dim, latent_dim)
        self.v_linear = nn.Linear(text_latent_dim, latent_dim)
        self.global_anchor_map = nn.Linear(text_latent_dim, latent_dim)

        # Head-level 图卷积
        self.head_graph_linear = nn.Linear(self.head_dim, self.head_dim)
        self.head_graph_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # OT / gate 参数
        self.raw_ot_eps = nn.Parameter(torch.tensor(0.05).view(1))
        self.alpha = nn.Parameter(torch.full((1, self.num_heads, 1, 1), 0.1))
        self.raw_tau = nn.Parameter(torch.tensor(1.0).view(1))

        # 输出层
        self.out_projection = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.tangent_norm = nn.LayerNorm(latent_dim)
        self.layer_norm_q = nn.LayerNorm(latent_dim)
        self.layer_norm_cond = nn.LayerNorm(text_latent_dim)
        self.layer_norm_text = nn.LayerNorm(text_latent_dim)

    @property
    def ot_eps(self):
        return F.softplus(self.raw_ot_eps) + 1e-5

    @property
    def tau(self):
        return F.softplus(self.raw_tau) + 1e-5

    def _build_body_topology(self):
        """
        构建 11 节点人体骨架连接图。
        若 num_heads != 11，则退化为单位阵。
        """
        if self.num_heads != 11:
            return torch.eye(self.num_heads)

        adj = torch.eye(self.num_heads)
        edges = [
            (0, 1), (0, 3), (0, 5),    # root -> backbone, r_lu, l_lu
            (1, 2), (1, 7), (1, 9),    # backbone -> head, r_au, l_au
            (7, 8), (9, 10),           # arms
            (3, 4), (5, 6),            # legs
        ]
        for i, j in edges:
            adj[i, j] = 1.0
            adj[j, i] = 1.0

        # 对称归一化
        deg = adj.sum(dim=-1)
        deg_inv_sqrt = deg.clamp_min(1.0).pow(-0.5)
        adj = deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]
        return adj

    def _check_inputs(self, input_tensor, condition_tensor, text_condition_tensor):
        if input_tensor.dim() != 3:
            raise ValueError(
                f"input_tensor must be [B, T, {self.latent_dim}], got {tuple(input_tensor.shape)}"
            )
        if condition_tensor.dim() != 3:
            raise ValueError(
                f"condition_tensor must be [B, Tk, {self.text_latent_dim}], got {tuple(condition_tensor.shape)}"
            )

        if input_tensor.size(-1) != self.latent_dim:
            raise ValueError(
                f"input_tensor last dim must be {self.latent_dim}, got {input_tensor.size(-1)}"
            )
        if condition_tensor.size(-1) != self.text_latent_dim:
            raise ValueError(
                f"condition_tensor last dim must be {self.text_latent_dim}, got {condition_tensor.size(-1)}"
            )

        if text_condition_tensor is not None:
            if text_condition_tensor.dim() not in (2, 3):
                raise ValueError(
                    "text_condition_tensor must be [B, text_latent_dim] or [B, 1, text_latent_dim], "
                    f"got {tuple(text_condition_tensor.shape)}"
                )
            if text_condition_tensor.size(-1) != self.text_latent_dim:
                raise ValueError(
                    f"text_condition_tensor last dim must be {self.text_latent_dim}, "
                    f"got {text_condition_tensor.size(-1)}"
                )
            if text_condition_tensor.dim() == 3 and text_condition_tensor.size(1) != 1:
                raise ValueError(
                    "text_condition_tensor with 3 dims must be [B, 1, text_latent_dim]"
                )

    def to_lorentz_heads(self, x):
        """
        输入:
            x: [B, L, latent_dim]
        输出:
            [B, H, L, ...]  # 具体最后一维由 Lorentz 实现决定
        """
        B, L, D = x.shape
        if D != self.latent_dim:
            raise ValueError(f"Expected last dim = {self.latent_dim}, got {D}")

        x = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,L,Dh]

        # 范数裁剪，控制 expmap0 输入尺度
        c_val = torch.as_tensor(self.c, device=x.device, dtype=x.dtype)
        max_v = 1.0 / torch.sqrt(c_val.clamp_min(1e-5))
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        scale = torch.clamp(max_v / x_norm, max=1.0)
        x = x * scale

        return self.manifold.expmap0(x)

    def get_lorentz_dist(self, x, y):
        """
        x: [B, H, Tq, Dm]
        y: [B, H, Tk, Dm]
        return: [B, H, Tq, Tk]
        """
        inner = self.manifold.l_inner(x.unsqueeze(3), y.unsqueeze(2))
        c_val = torch.as_tensor(self.c, device=inner.device, dtype=inner.dtype)

        # 保守延续你原始写法
        dist_sq = F.relu(2.0 * c_val + 2.0 * inner) + self.eps
        dist = torch.sqrt(dist_sq)
        dist = torch.nan_to_num(dist, nan=1e4, posinf=1e4, neginf=1e4)
        return dist

    def _sinkhorn_alignment(self, C, eps, max_iter=20):
        """
        更标准的 Sinkhorn:
        C: [B, H, N, M]
        return: P [B, H, N, M]
        """
        B, H, N, M = C.shape

        K = torch.exp(-C / eps).clamp_min(1e-12)

        a = torch.full((B, H, N), 1.0 / N, device=C.device, dtype=C.dtype)
        b = torch.full((B, H, M), 1.0 / M, device=C.device, dtype=C.dtype)

        u = torch.ones_like(a)
        v = torch.ones_like(b)

        for _ in range(max_iter):
            Kv = torch.matmul(K, v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
            u = a / Kv

            KTu = torch.matmul(K.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
            v = b / KTu

        P = u.unsqueeze(-1) * K * v.unsqueeze(-2)
        P = P.clamp_min(1e-12)

        # 行归一化，减少数值漂移
        P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return P

    def _graph_message_passing(self, q_heads_t):
        """
        q_heads_t: [B, H, T, Dh]
        """
        q_bthd = q_heads_t.permute(0, 2, 1, 3)  # [B,T,H,Dh]
        agg = torch.einsum("ij,btjd->btid", self.head_graph_adj, q_bthd)  # [B,T,H,Dh]

        update = self.head_graph_linear(agg)
        update = F.gelu(update)

        out = q_bthd + update
        out = self.head_graph_norm(out)

        return out.permute(0, 2, 1, 3).contiguous()  # [B,H,T,Dh]

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        """
        input_tensor: [B, T, latent_dim]
        condition_tensor: [B, Tk, text_latent_dim]
        text_condition_tensor: [B, text_latent_dim] or [B, 1, text_latent_dim]
        """
        self._check_inputs(input_tensor, condition_tensor, text_condition_tensor)

        B, T, _ = input_tensor.shape
        Tk = condition_tensor.size(1)

        # --- 1. Query branch ---
        q_e = self.q_linear(self.layer_norm_q(input_tensor))  # [B,T,D]
        q_heads_t = q_e.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,T,Dh]
        q_heads_t = self._graph_message_passing(q_heads_t)  # [B,H,T,Dh]

        q_e_after_gcn = q_heads_t.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        q_lh = self.to_lorentz_heads(q_e_after_gcn)  # [B,H,T,Dm]

        # --- 2. Local condition branch ---
        norm_cond = self.layer_norm_cond(condition_tensor)

        k_local_e = self.k_linear(norm_cond)   # [B,Tk,D]
        v_local_e = self.v_linear(norm_cond)   # [B,Tk,D]

        k_local_lh = self.to_lorentz_heads(k_local_e)  # [B,H,Tk,Dm]
        v_local_eh = v_local_e.view(B, Tk, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,Tk,Dh]

        # --- 3. OT alignment ---
        dist_matrix = self.get_lorentz_dist(q_lh, k_local_lh)  # [B,H,T,Tk]
        ot_plan = self._sinkhorn_alignment(
            dist_matrix,
            eps=self.ot_eps,
            max_iter=self.sinkhorn_iter,
        )  # [B,H,T,Tk]

        agg_local_eh = torch.matmul(self.dropout(ot_plan), v_local_eh)  # [B,H,T,Dh]

        # --- 4. Global anchor branch ---
        agg_global_eh = torch.zeros_like(agg_local_eh)

        if text_condition_tensor is not None:
            if text_condition_tensor.dim() == 2:
                text_condition_tensor = text_condition_tensor.unsqueeze(1)  # [B,1,C]

            text_global = self.layer_norm_text(text_condition_tensor)  # [B,1,C]
            g_e = self.global_anchor_map(text_global)  # [B,1,D]

            k_global_lh = self.to_lorentz_heads(g_e)  # [B,H,1,Dm]
            dist_global = self.get_lorentz_dist(q_lh, k_global_lh)  # [B,H,T,1]

            global_logits = -dist_global / (self.tau * (self.head_dim ** 0.5))
            attn_global = F.softmax(global_logits, dim=-1)  # [B,H,T,1]

            v_global_eh = g_e.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,1,Dh]
            agg_global_eh = attn_global * v_global_eh  # [B,H,T,Dh]

        # --- 5. Fuse ---
        m = torch.sigmoid(self.alpha)  # [1,H,1,1]
        combined_eh = (1.0 - m) * agg_local_eh + m * agg_global_eh

        out_e = combined_eh.transpose(1, 2).contiguous().view(B, T, self.latent_dim)
        out_e = self.out_projection(self.tangent_norm(out_e))

        return out_e

class PoincareCMHOTAttentionV22(nn.Module):
    """
    More reasonable and trainable revision of PoincareCMHOTAttentionV20

    Core ideas kept:
    1. Head-level body-topology message passing
    2. Hyperbolic query/key alignment in Lorentz manifold
    3. Sinkhorn OT for local cross-modal transport
    4. Global text anchor injection

    Main changes:
    - Hyperbolic geometry only used for q/k cost computation
    - Value aggregation remains Euclidean
    - More stable Sinkhorn
    - Clearer global-anchor fusion
    - Residual output path
    """

    def __init__(
        self,
        latent_dim=384,
        text_latent_dim=256,
        num_heads=11,
        dropout=0.1,
        c=1.0,
        sinkhorn_iter=10,
        use_body_topology=True,
        use_global_anchor=True,
    ):
        super().__init__()

        if latent_dim % num_heads != 0:
            raise ValueError(
                f"latent_dim ({latent_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.eps = 1e-6
        self.sinkhorn_iter = sinkhorn_iter
        self.use_body_topology = use_body_topology
        self.use_global_anchor = use_global_anchor
        self.c = float(c)

        # Lorentz manifold
        self.manifold = Lorentz(c=self.c)

        # Input projections
        self.q_proj = nn.Linear(latent_dim, latent_dim)
        self.k_proj = nn.Linear(text_latent_dim, latent_dim)
        self.v_proj = nn.Linear(text_latent_dim, latent_dim)
        self.global_proj = nn.Linear(text_latent_dim, latent_dim)

        # Norms
        self.q_norm = nn.LayerNorm(latent_dim)
        self.cond_norm = nn.LayerNorm(text_latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

        # Head graph message passing
        self.head_msg = nn.Linear(self.head_dim, self.head_dim)
        self.head_out_norm = nn.LayerNorm(self.head_dim)
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # OT params
        self.raw_ot_eps = nn.Parameter(torch.tensor(0.10))
        self.raw_cost_scale = nn.Parameter(torch.tensor(1.0))

        # Fusion params
        self.local_global_gate = nn.Parameter(torch.zeros(1, self.num_heads, 1, 1))
        self.global_query_gate = nn.Linear(self.head_dim, 1)

        # Output
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        self.out_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

    @property
    def ot_eps(self):
        return F.softplus(self.raw_ot_eps) + 1e-4

    @property
    def cost_scale(self):
        return F.softplus(self.raw_cost_scale) + 1e-4

    def _build_body_topology(self):
        """
        If num_heads == 11, use body skeleton topology.
        Otherwise fallback to identity adjacency.
        """
        adj = torch.eye(self.num_heads)

        if self.num_heads != 11:
            return adj

        edges = [
            (0, 1), (0, 3), (0, 5),
            (1, 2), (1, 7), (1, 9),
            (7, 8), (9, 10),
            (3, 4), (5, 6),
        ]
        for i, j in edges:
            adj[i, j] = 1.0
            adj[j, i] = 1.0

        deg = adj.sum(dim=-1)
        deg_inv_sqrt = deg.clamp_min(1.0).pow(-0.5)
        adj = deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]
        return adj

    def _check_inputs(self, x, cond, text_global):
        if x.dim() != 3:
            raise ValueError(f"x must be [B,T,{self.latent_dim}], got {tuple(x.shape)}")
        if cond.dim() != 3:
            raise ValueError(
                f"cond must be [B,Tk,{self.text_latent_dim}], got {tuple(cond.shape)}"
            )
        if x.size(-1) != self.latent_dim:
            raise ValueError(f"x last dim must be {self.latent_dim}, got {x.size(-1)}")
        if cond.size(-1) != self.text_latent_dim:
            raise ValueError(
                f"cond last dim must be {self.text_latent_dim}, got {cond.size(-1)}"
            )

        if text_global is not None:
            if text_global.dim() not in (2, 3):
                raise ValueError(
                    f"text_global must be [B,C] or [B,1,C], got {tuple(text_global.shape)}"
                )
            if text_global.size(-1) != self.text_latent_dim:
                raise ValueError(
                    f"text_global last dim must be {self.text_latent_dim}, got {text_global.size(-1)}"
                )
            if text_global.dim() == 3 and text_global.size(1) != 1:
                raise ValueError("text_global with 3 dims must have shape [B,1,C]")

    def _split_heads(self, x):
        # x: [B, L, D] -> [B, H, L, Dh]
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _merge_heads(self, x):
        # x: [B, H, L, Dh] -> [B, L, D]
        B, H, L, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * Dh)

    def _head_graph_message_passing(self, q_heads):
        """
        q_heads: [B, H, T, Dh]
        message passing along head/body graph
        """
        if not self.use_body_topology:
            return q_heads

        q_bthd = q_heads.permute(0, 2, 1, 3)              # [B,T,H,Dh]
        agg = torch.einsum("ij,btjd->btid", self.head_graph_adj, q_bthd)
        update = F.gelu(self.head_msg(agg))
        out = self.head_out_norm(q_bthd + self.dropout(update))
        return out.permute(0, 2, 1, 3).contiguous()

    def _to_lorentz(self, x):
        """
        x: [B,H,L,Dh] in tangent/euclidean head space
        """
        c_val = torch.as_tensor(self.c, device=x.device, dtype=x.dtype)
        max_v = 1.0 / torch.sqrt(c_val.clamp_min(1e-5))
        norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        scale = torch.clamp(max_v / norm, max=1.0)
        x = x * scale
        return self.manifold.expmap0(x)

    def _lorentz_cost(self, q_lorentz, k_lorentz):
        """
        q_lorentz: [B,H,T,Dm]
        k_lorentz: [B,H,Tk,Dm]
        return cost: [B,H,T,Tk]
        """
        inner = self.manifold.l_inner(q_lorentz.unsqueeze(3), k_lorentz.unsqueeze(2))
        c_val = torch.as_tensor(self.c, device=inner.device, dtype=inner.dtype)

        # Conservative surrogate distance compatible with existing implementation style
        dist_sq = F.relu(2.0 * c_val + 2.0 * inner) + self.eps
        dist = torch.sqrt(dist_sq)
        dist = torch.nan_to_num(dist, nan=1e4, posinf=1e4, neginf=1e4)

        # Learnable rescaling for better Sinkhorn conditioning
        return dist / self.cost_scale

    def _sinkhorn_transport(self, cost, max_iter=None):
        """
        cost: [B,H,N,M]
        return transport plan: [B,H,N,M]
        """
        if max_iter is None:
            max_iter = self.sinkhorn_iter

        B, H, N, M = cost.shape
        eps = self.ot_eps

        # Gibbs kernel
        K = torch.exp(-cost / eps).clamp_min(1e-12)

        # uniform marginals
        a = torch.full((B, H, N), 1.0 / N, device=cost.device, dtype=cost.dtype)
        b = torch.full((B, H, M), 1.0 / M, device=cost.device, dtype=cost.dtype)

        u = torch.ones_like(a)
        v = torch.ones_like(b)

        for _ in range(max_iter):
            Kv = torch.matmul(K, v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
            u = a / Kv

            KTu = torch.matmul(K.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
            v = b / KTu

        P = u.unsqueeze(-1) * K * v.unsqueeze(-2)
        P = P.clamp_min(1e-12)

        # light doubly normalization
        P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        P = P / P.sum(dim=-2, keepdim=True).clamp_min(1e-12)
        return P

    def _global_anchor_fusion(self, q_heads, text_global):
        """
        q_heads: [B,H,T,Dh]
        text_global: [B,C] or [B,1,C]
        return: [B,H,T,Dh]
        """
        if (text_global is None) or (not self.use_global_anchor):
            return torch.zeros_like(q_heads)

        if text_global.dim() == 2:
            text_global = text_global.unsqueeze(1)  # [B,1,C]

        g = self.global_proj(self.text_norm(text_global))       # [B,1,D]
        g_heads = self._split_heads(g)                          # [B,H,1,Dh]

        # query-conditioned gate instead of meaningless 1-key softmax
        q_for_gate = q_heads                                    # [B,H,T,Dh]
        gate = torch.sigmoid(self.global_query_gate(q_for_gate))  # [B,H,T,1]

        return gate * g_heads

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        """
        input_tensor:      [B, T, latent_dim]
        condition_tensor:  [B, Tk, text_latent_dim]
        text_condition_tensor: [B, text_latent_dim] or [B,1,text_latent_dim]
        """
        self._check_inputs(input_tensor, condition_tensor, text_condition_tensor)

        residual = input_tensor

        # 1) Query branch
        q = self.q_proj(self.q_norm(input_tensor))              # [B,T,D]
        q_heads = self._split_heads(q)                          # [B,H,T,Dh]
        q_heads = self._head_graph_message_passing(q_heads)     # [B,H,T,Dh]

        # 2) Local condition branch
        cond = self.cond_norm(condition_tensor)                 # [B,Tk,C]
        k = self.k_proj(cond)                                   # [B,Tk,D]
        v = self.v_proj(cond)                                   # [B,Tk,D]

        k_heads = self._split_heads(k)                          # [B,H,Tk,Dh]
        v_heads = self._split_heads(v)                          # [B,H,Tk,Dh]

        # 3) Hyperbolic alignment cost
        q_lorentz = self._to_lorentz(q_heads)
        k_lorentz = self._to_lorentz(k_heads)
        cost = self._lorentz_cost(q_lorentz, k_lorentz)         # [B,H,T,Tk]

        # 4) OT transport
        plan = self._sinkhorn_transport(cost)                   # [B,H,T,Tk]
        plan = self.dropout(plan)

        local_out = torch.matmul(plan, v_heads)                 # [B,H,T,Dh]

        # 5) Global anchor
        global_out = self._global_anchor_fusion(q_heads, text_condition_tensor)

        # 6) Fuse local/global
        mix = torch.sigmoid(self.local_global_gate)             # [1,H,1,1]
        out_heads = (1.0 - mix) * local_out + mix * global_out  # [B,H,T,Dh]

        # 7) Merge + output residual
        out = self._merge_heads(out_heads)                      # [B,T,D]
        out = self.out_proj(self.out_norm(out))
        # out = residual + self.dropout(out)
        out=self.dropout(out)
        return out


class PoincareCMHOTAttentionV23(PoincareCMHOTAttentionV22):
    """
    V23: FID/R-precision oriented revision of V20.

    Compared with V20/V22:
    - keeps body-topology message passing and Lorentz OT cost;
    - makes the OT plan row-stochastic before value aggregation to stabilize scale;
    - mixes OT alignment with standard Euclidean semantic attention for stronger R@1;
    - uses a smaller global-anchor ratio and a learnable residual delta gate to avoid
      over-injecting text features, which usually hurts FID.
    """

    def __init__(
        self,
        latent_dim=384,
        text_latent_dim=256,
        num_heads=11,
        dropout=0.1,
        c=1.0,
        sinkhorn_iter=12,
        use_body_topology=True,
        use_global_anchor=True,
    ):
        super().__init__(
            latent_dim=latent_dim,
            text_latent_dim=text_latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            c=c,
            sinkhorn_iter=sinkhorn_iter,
            use_body_topology=use_body_topology,
            use_global_anchor=use_global_anchor,
        )

        self.semantic_q = nn.Linear(latent_dim, latent_dim)
        self.semantic_k = nn.Linear(text_latent_dim, latent_dim)
        self.semantic_v = nn.Linear(text_latent_dim, latent_dim)
        self.semantic_q_norm = nn.LayerNorm(latent_dim)
        self.semantic_t_norm = nn.LayerNorm(text_latent_dim)

        init_semantic_mix = float(torch.logit(torch.tensor(0.35)))
        init_delta_gate = float(torch.logit(torch.tensor(0.35)))
        init_global_mix = float(torch.logit(torch.tensor(0.20)))

        self.semantic_mix = nn.Parameter(
            torch.full((1, self.num_heads, 1, 1), init_semantic_mix)
        )
        self.delta_gate = nn.Parameter(torch.tensor(init_delta_gate))

        # V20/V22 global anchor can dominate early training. Start local-heavy.
        with torch.no_grad():
            self.local_global_gate.fill_(init_global_mix)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        """
        input_tensor: [B, T, latent_dim]
        condition_tensor: [B, Tk, text_latent_dim]
        text_condition_tensor: [B, text_latent_dim] or [B, 1, text_latent_dim]
        """
        self._check_inputs(input_tensor, condition_tensor, text_condition_tensor)

        # 1) Shared query branch with body topology.
        q = self.q_proj(self.q_norm(input_tensor))
        q_heads = self._split_heads(q)
        q_heads = self._head_graph_message_passing(q_heads)

        # 2) Hyperbolic OT branch.
        cond = self.cond_norm(condition_tensor)
        k = self.k_proj(cond)
        v = self.v_proj(cond)
        k_heads = self._split_heads(k)
        v_heads = self._split_heads(v)

        q_lorentz = self._to_lorentz(q_heads)
        k_lorentz = self._to_lorentz(k_heads)
        cost = self._lorentz_cost(q_lorentz, k_lorentz)

        plan = self._sinkhorn_transport(cost)
        # Keep each motion token's text mixture on a stable probability scale.
        plan = plan / plan.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        local_ot = torch.matmul(self.dropout(plan), v_heads)

        # 3) Euclidean semantic attention branch for retrieval/R@1.
        q_sem = self.semantic_q(self.semantic_q_norm(input_tensor))
        k_sem = self.semantic_k(self.semantic_t_norm(condition_tensor))
        v_sem = self.semantic_v(self.semantic_t_norm(condition_tensor))
        q_sem_h = self._split_heads(q_sem)
        k_sem_h = self._split_heads(k_sem)
        v_sem_h = self._split_heads(v_sem)

        sem_logits = torch.matmul(q_sem_h, k_sem_h.transpose(-1, -2))
        sem_logits = sem_logits / math.sqrt(self.head_dim)
        sem_attn = F.softmax(sem_logits, dim=-1)
        local_sem = torch.matmul(self.dropout(sem_attn), v_sem_h)

        sem_mix = torch.sigmoid(self.semantic_mix)
        local_out = (1.0 - sem_mix) * local_ot + sem_mix * local_sem

        # 4) Conservative global sentence anchor.
        global_out = self._global_anchor_fusion(q_heads, text_condition_tensor)
        global_mix = torch.sigmoid(self.local_global_gate)
        out_heads = (1.0 - global_mix) * local_out + global_mix * global_out

        # 5) Return a gated delta. The surrounding UNet layer adds the residual.
        out = self._merge_heads(out_heads)
        out = self.out_proj(self.out_norm(out))
        out = torch.sigmoid(self.delta_gate) * self.dropout(out)
        return out
