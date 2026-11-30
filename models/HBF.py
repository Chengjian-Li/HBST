import torch
import torch.nn as nn
import torch.nn.functional as F

class HyperbolicOperations:
    """基于庞加莱球的模型算子 (Curvature c=1)"""
    @staticmethod
    def expmap(u, c=1.0):
        # 欧氏空间 -> 双曲空间
        norm_u = torch.clamp(u.norm(dim=-1, keepdim=True), min=1e-5)
        return torch.tanh(torch.sqrt(torch.tensor(c)) * norm_u) * u / (torch.sqrt(torch.tensor(c)) * norm_u)

    @staticmethod
    def logmap(y, c=1.0):
        # 双曲空间 -> 欧氏空间
        norm_y = torch.clamp(y.norm(dim=-1, keepdim=True), min=1e-5, max=1-1e-5)
        return torch.atanh(torch.sqrt(torch.tensor(c)) * norm_y) * y / (torch.sqrt(torch.tensor(c)) * norm_y)

    @staticmethod
    def mobius_matvec(M, x, c=1.0):
        # 庞加莱球上的矩阵乘法 (Linear layer)
        x_norm = torch.clamp(x.norm(dim=-1, keepdim=True), min=1e-5, max=1-1e-5)
        Mx = x @ M.T
        Mx_norm = torch.clamp(Mx.norm(dim=-1, keepdim=True), min=1e-5)
        res = torch.tanh(Mx_norm / x_norm * torch.atanh(x_norm)) * Mx / Mx_norm
        return res

    @staticmethod
    def hyper_distance(x, y, c=1.0):
        # 计算双曲距离用于计算注意力权重
        sqnorm_x = torch.clamp(torch.sum(x**2, dim=-1, keepdim=True), max=1-1e-5)
        sqnorm_y = torch.clamp(torch.sum(y**2, dim=-1, keepdim=True), max=1-1e-5)
        sqdist = torch.sum((x - y)**2, dim=-1, keepdim=True)
        dot_xy = torch.sum(x * y, dim=-1, keepdim=True)
        denom = (1 - sqnorm_x) * (1 - sqnorm_y)
        return torch.acosh(1 + 2 * sqdist / denom)

class HyperbolicBilingualFusion(nn.Module):
    def __init__(self, dim, c=1.0):
        super().__init__()
        self.c = c
        self.dim = dim
        # 双曲权重矩阵
        self.Wq = nn.Parameter(torch.Tensor(dim, dim))
        self.Wk = nn.Parameter(torch.Tensor(dim, dim))
        self.Wv = nn.Parameter(torch.Tensor(dim, dim))
        nn.init.xavier_uniform_(self.Wq); nn.init.xavier_uniform_(self.Wk); nn.init.xavier_uniform_(self.Wv)
        
        self.hyp_ops = HyperbolicOperations()

    def forward(self, feat_en, feat_zh):
        """
        feat_en: 英文 CLIP 特征 [B, L, D]
        feat_zh: 中文 CLIP 特征 [B, L, D]
        """
        # 1. 映射到双曲空间
        q_hyp = self.hyp_ops.expmap(feat_en, self.c)
        k_hyp = self.hyp_ops.expmap(feat_zh, self.c)
        v_hyp = self.hyp_ops.expmap(feat_zh, self.c)

        # 2. 双曲矩阵变换 (Möbius Linear)
        Q = self.hyp_ops.mobius_matvec(self.Wq, q_hyp, self.c)
        K = self.hyp_ops.mobius_matvec(self.Wk, k_hyp, self.c)
        V = self.hyp_ops.mobius_matvec(self.Wv, v_hyp, self.c)

        # 3. 计算双曲注意力权重 (基于双曲距离)
        # 这里的距离越大，相关性越低，采用负距离的 softmax
        # Q: [B, Len_en, D], K: [B, Len_zh, D]
        # 注意：此处为简化逻辑，实际大规模计算需优化广播机制
        dist = self.hyp_ops.hyper_distance(Q.unsqueeze(2), K.unsqueeze(1), self.c) # [B, Len_en, Len_zh, 1]
        attn_weights = F.softmax(-dist.squeeze(-1), dim=-1)

        # 4. 聚合双曲特征 (在切空间进行加权平均后映射回球体，或使用 Einstein 中点)
        # 这里采用简化的切空间聚合策略
        V_log = self.hyp_ops.logmap(V, self.c)
        out_log = torch.matmul(attn_weights, V_log)
        out_hyp = self.hyp_ops.expmap(out_log, self.c)

        # 5. 回到欧氏空间供后续 MoFTSS 使用
        return self.hyp_ops.logmap(out_hyp, self.c)
class LorentzOperations:
    @staticmethod
    def minkowski_dot(x, y):
        # -x0*y0 + x1*y1 + ...
        return -x[..., :1] * y[..., :1] + torch.sum(x[..., 1:] * y[..., 1:], dim=-1, keepdim=True)

    @staticmethod
    def expmap0(u, c=1.0):
        # 欧氏 -> 洛伦茨 (从原点映射)
        K = 1.0 / (c**0.5)
        norm_u = torch.clamp(u.norm(dim=-1, keepdim=True), min=1e-5)
        return torch.cat([K * torch.cosh(norm_u / K), torch.sinh(norm_u / K) * (u / norm_u)], dim=-1)

    @staticmethod
    def logmap0(x, c=1.0):
        # 洛伦茨 -> 欧氏 (映射回原点切空间)
        K = 1.0 / (c**0.5)
        dist = K * torch.acosh(torch.clamp(x[..., :1] / K, min=1.0 + 1e-7))
        return dist * x[..., 1:] / torch.clamp(x[..., 1:].norm(dim=-1, keepdim=True), min=1e-5)

    @staticmethod
    def lorentz_dist(x, y, c=1.0):
        K = 1.0 / (c**0.5)
        inner = -LorentzOperations.minkowski_dot(x, y) / (K**2)
        return K * torch.acosh(torch.clamp(inner, min=1.0 + 1e-7))

class LorentzBilingualFusion(nn.Module):
    def __init__(self, dim, c=1.0):
        super().__init__()
        self.c = c
        # 洛伦茨变换通常直接在 D+1 维进行
        self.linear_q = nn.Linear(dim + 1, dim + 1)
        self.linear_k = nn.Linear(dim + 1, dim + 1)
        self.linear_v = nn.Linear(dim + 1, dim + 1)
        self.ops = LorentzOperations()

    def forward(self, feat_en, feat_zh):
        # 1. 映射到双曲面 [B, L, D+1]
        q_hyp = self.ops.expmap0(feat_en, self.c)
        k_hyp = self.ops.expmap0(feat_zh, self.c)
        v_hyp = self.ops.expmap0(feat_zh, self.c)

        # 2. 洛伦茨线性变换 (需投影回双曲面)
        # 洛伦茨模型中通常使用矩阵乘法后校准 x0
        Q = self.linear_q(q_hyp); K = self.linear_k(k_hyp); V = self.linear_v(v_hyp)

        # 3. 注意力权重
        dist = self.ops.lorentz_dist(Q.unsqueeze(2), K.unsqueeze(1), self.c)
        attn = F.softmax(-dist.squeeze(-1), dim=-1)

        # 4. 聚合与映射回欧氏空间
        V_log = self.ops.logmap0(V, self.c)
        out = self.ops.expmap0(torch.matmul(attn, V_log), self.c)
        return self.ops.logmap0(out, self.c)

import torch

def test_hyperbolic_fusion():
    # 1. 模拟参数设置
    batch_size = 1
    seq_len = 77
    clip_dim = 512  # CLIP-ViT-B/32 的标准维度
    c = 1.0         # 曲率
    
    # 实例化模型
    fusion_layer = LorentzBilingualFusion(dim=clip_dim, c=c)
    
    # 2. 构造模拟 CLIP 特征 (通常是单位范数附近的向量)
    # Case 1: 强语义相关（如：Walking vs 步行）
    feat_en_consistent = torch.randn(1, seq_len, clip_dim)
    feat_zh_consistent = feat_en_consistent + 0.1 * torch.randn(1, seq_len, clip_dim) # 加入轻微扰动
    
    # Case 2: 语义互补/差异（如：Move vs 螺旋状绕行）
    feat_en_vague = torch.randn(1, seq_len, clip_dim)
    feat_zh_detailed = torch.randn(1, seq_len, clip_dim) # 完全不同的随机分布
    
    # 拼接成 Batch
    feat_en = torch.cat([feat_en_consistent, feat_en_vague], dim=0)
    feat_zh = torch.cat([feat_zh_consistent, feat_zh_detailed], dim=0)
    
    # 标准化（模拟 CLIP 的归一化输出）
    feat_en = torch.nn.functional.normalize(feat_en, p=2, dim=-1)
    feat_zh = torch.nn.functional.normalize(feat_zh, p=2, dim=-1)

    # 3. 前向传播
    try:
        output = fusion_layer(feat_en, feat_zh)
        
        print("-" * 30)
        print("测试结果摘要：")
        print(f"输入尺寸: {feat_en.shape}")
        print(f"输出尺寸: {output.shape}")
        
        # 4. 验证数值特性
        # 检查是否存在 NaN (双曲运算中常见的风险点)
        if torch.isnan(output).any():
            print("警告: 输出中存在 NaN！请检查 ExpMap 或 LogMap 的数值稳定性。")
        else:
            print("数值稳定性检查: 通过 (No NaN)")

        # 5. 语义互补性分析 (简单验证)
        # 比较输出与原始英文特征的欧氏距离
        dist_case1 = torch.norm(output[0] - feat_en[0], p=2).item()
        dist_case2 = torch.norm(output[1] - feat_en[1], p=2).item()
        
        print(f"Case 1 (一致) 的特征偏移量: {dist_case1:.4f}")
        print(f"Case 2 (互补) 的特征偏移量: {dist_case2:.4f}")
        print("-" * 30)
        
    except Exception as e:
        print(f"运行出错: {e}")

# test_hyperbolic_fusion()