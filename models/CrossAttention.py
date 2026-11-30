"""
Dual Cross Attention with Momentum Fusion
使用动量公式融合局部词级注意力和全局句级注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class DualCrossAttentionWithMomentum(nn.Module):
    """
    双重交叉注意力模块（带动量融合）
    
    特点:
    1. Word-level Attention: 细粒度的词级注意力
    2. Global Attention: 句子级的全局注意力
    3. Momentum Fusion: 使用动量公式融合两种注意力
    
    融合公式:
    output = α * word_output + (1-α) * global_output
    或使用可学习的动量系数
    """
    
    def __init__(
        self, 
        latent_dim: int, 
        text_latent_dim: int, 
        num_heads: int = 8, 
        dropout: float = 0.0,
        fusion_type: str = 'learnable',  # 'fixed', 'learnable', 'adaptive'
        momentum: float = 0.5,  # 初始动量值
        use_ema: bool = False,  # 是否使用EMA更新动量
        ema_decay: float = 0.99
    ):
        super().__init__()
        
        self.num_head = num_heads
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.fusion_type = fusion_type
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        
        # Normalization layers
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        
        # Attention projection layers
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # ============ 动量融合机制 ============
        if fusion_type == 'fixed':
            # 固定动量系数
            self.register_buffer('momentum', torch.tensor(momentum))
            
        elif fusion_type == 'learnable':
            # 可学习的动量系数
            self.momentum = nn.Parameter(torch.tensor(momentum))
            
        elif fusion_type == 'adaptive':
            # 自适应动量网络
            self.momentum_net = nn.Sequential(
                nn.Linear(latent_dim * 2, latent_dim),
                nn.ReLU(),
                nn.Linear(latent_dim, 1),
                nn.Sigmoid()  # 输出 [0, 1] 范围的权重
            )
        
        # 如果使用EMA，保存历史动量值
        if use_ema:
            self.register_buffer('momentum_ema', torch.tensor(momentum))
        
        # 融合后的输出投影（可选）
        self.output_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Dropout(dropout)
        )
        
    def forward(
        self, 
        input_tensor: torch.Tensor,      # [B, T, D]
        condition_tensor: torch.Tensor,  # [B, N, text_D]
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Args:
            input_tensor: [B, T, D] 输入特征（如运动特征）
            condition_tensor: [B, N, text_D] 条件特征（如文本特征）
            return_attention: 是否返回注意力权重
            
        Returns:
            output: [B, T, D] 融合后的输出
            attention_weights: (可选) 注意力权重字典
        """
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        
        # ============ 1. Word-level Cross Attention ============
        query = self.query(self.norm(input_tensor))  # [B, T, D]
        key = self.key(self.text_norm(condition_tensor))  # [B, N, D]
        value = self.value(self.text_norm(condition_tensor))  # [B, N, D]
        query=query.view(B, T, H, -1)
        key=key.view(B, N, H, -1)
        # Reshape for multi-head attention
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)  # [B, T, H, D//H]
        # key = F.softmax(key.view(B, N, H, -1), dim=1)  # [B, N, H, D//H]
        value = value.view(B, N, H, -1)  # [B, N, H, D//H]
        
        # Compute word-level attention
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))  # [B, H, D//H, D//H]
        attention=F.softmax(attention, dim=-1)
        word_output = torch.einsum('bthd,bhdl->bthl', query, attention).reshape(B, T, D)  # [B, T, D]
        
        # ============ 2. Global Cross Attention ============
        # 计算全局文本表示
        global_info = condition_tensor.mean(dim=1)  # [B, text_D]
        
        # Project to key/value
        global_key = self.key(self.text_norm(global_info)).view(B, H, -1)  # [B, H, D//H]
        global_value = self.value(self.text_norm(global_info)).view(B, H, -1)  # [B, H, D//H]
        
        global_key = global_key.unsqueeze(1)  # [B, 1, H, D//H]
        global_value = global_value.unsqueeze(1)  # [B, 1, H, D//H]
        
        # Query from word_output (使用word-level的输出作为query)
        global_query = self.query(self.norm(word_output)).view(B, T, H, -1)  # [B, T, H, D//H]
        
        # Compute attention weights
        attn_weights = torch.einsum('bthd,bshd->bths', global_query, global_key) / (D // H) ** 0.5  # [B, T, H, 1]
        attn_weights = F.softmax(attn_weights, dim=3)
        
        # Weighted sum
        global_output = torch.einsum('bths,bshd->bthd', attn_weights, global_value)  # [B, T, H, D//H]
        global_output = global_output.reshape(B, T, D)  # [B, T, D]
        
        # ============ 3. Momentum Fusion ============
        fused_output = self._momentum_fusion(word_output, global_output, input_tensor)
        
        # 输出投影
        output = self.output_proj(fused_output)
        
        if return_attention:
            attention_dict = {
                'word_output': word_output,
                'global_output': global_output,
                'global_attention_weights': attn_weights,
                'fusion_weight': self._get_current_momentum()
            }
            return output, attention_dict
        
        return output
    
    def _momentum_fusion(
        self, 
        word_output: torch.Tensor,
        global_output: torch.Tensor,
        input_tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        使用动量公式融合word-level和global-level的输出
        
        Args:
            word_output: [B, T, D] 词级注意力输出
            global_output: [B, T, D] 全局注意力输出
            input_tensor: [B, T, D] 原始输入（用于自适应融合）
            
        Returns:
            fused: [B, T, D] 融合后的输出
        """
        if self.fusion_type == 'fixed':
            # 固定动量融合: output = α * word + (1-α) * global
            alpha = self.momentum
            fused = alpha * word_output + (1 - alpha) * global_output
            
        elif self.fusion_type == 'learnable':
            # 可学习动量融合
            alpha = torch.sigmoid(self.momentum)  # 确保在 [0, 1] 范围
            fused = alpha * word_output + (1 - alpha) * global_output
            
            # 如果使用EMA，更新动量
            if self.use_ema and self.training:
                with torch.no_grad():
                    self.momentum_ema = self.ema_decay * self.momentum_ema + \
                                       (1 - self.ema_decay) * alpha.item()
            
        elif self.fusion_type == 'adaptive':
            # 自适应动量融合：根据输入动态计算权重
            # 将word和global输出拼接，通过网络预测融合权重
            concat_features = torch.cat([word_output, global_output], dim=-1)  # [B, T, 2D]
            
            # 计算每个时间步的融合权重
            alpha = self.momentum_net(concat_features)  # [B, T, 1]
            
            # 逐元素融合
            fused = alpha * word_output + (1 - alpha) * global_output
            
        else:
            raise ValueError(f"Unknown fusion_type: {self.fusion_type}")
        
        return fused
    
    def _get_current_momentum(self) -> float:
        """获取当前的动量值（用于监控）"""
        if self.fusion_type == 'fixed':
            return self.momentum.item()
        elif self.fusion_type == 'learnable':
            if self.use_ema:
                return self.momentum_ema.item()
            else:
                return torch.sigmoid(self.momentum).item()
        elif self.fusion_type == 'adaptive':
            return 0.5  # 自适应模式没有固定值
        
    def get_fusion_statistics(
        self,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor
    ) -> dict:
        """
        获取融合统计信息（用于分析和可视化）
        """
        with torch.no_grad():
            output, attention_dict = self.forward(
                input_tensor, condition_tensor, return_attention=True
            )
            
            stats = {
                'word_norm': attention_dict['word_output'].norm(dim=-1).mean().item(),
                'global_norm': attention_dict['global_output'].norm(dim=-1).mean().item(),
                'output_norm': output.norm(dim=-1).mean().item(),
                'fusion_weight': attention_dict['fusion_weight']
            }
            
            if self.fusion_type == 'adaptive':
                # 计算自适应权重的统计信息
                alpha = self.momentum_net(
                    torch.cat([attention_dict['word_output'], 
                              attention_dict['global_output']], dim=-1)
                )
                stats['adaptive_alpha_mean'] = alpha.mean().item()
                stats['adaptive_alpha_std'] = alpha.std().item()
            
            return stats


# ==================== 改进版本：带残差和门控机制 ====================

class DualCrossAttentionWithGatedMomentum(nn.Module):
    """
    带门控机制的双重交叉注意力
    
    改进:
    1. 添加残差连接
    2. 使用门控单元控制融合
    3. 支持多种融合策略
    """
    
    def __init__(
        self,
        latent_dim: int,
        text_latent_dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        use_residual: bool = True,
        use_gating: bool = True,
        fusion_strategy: str = 'learnable'  # 'learnable', 'weighted_sum', 'gated'
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.use_residual = use_residual
        self.use_gating = use_gating
        self.fusion_strategy = fusion_strategy
        
        # 基础的双重注意力
        self.dual_attention = DualCrossAttentionWithMomentum(
            latent_dim=latent_dim,
            text_latent_dim=text_latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            fusion_type='adaptive'  # 使用自适应融合
        )
        
        # 门控机制
        if use_gating:
            self.gate = nn.Sequential(
                nn.Linear(latent_dim * 2, latent_dim),
                nn.Sigmoid()
            )
        
        # 额外的融合层
        if fusion_strategy == 'weighted_sum':
            self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
            
        elif fusion_strategy == 'gated':
            self.fusion_gate = nn.Sequential(
                nn.Linear(latent_dim * 3, latent_dim),
                nn.ReLU(),
                nn.Linear(latent_dim, 2),
                nn.Softmax(dim=-1)
            )
        
        # 输出层
        self.output_norm = nn.LayerNorm(latent_dim)
        self.output_ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 4, latent_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            input_tensor: [B, T, D]
            condition_tensor: [B, N, text_D]
            
        Returns:
            output: [B, T, D]
        """
        residual = input_tensor
        
        # 1. 双重注意力
        attn_output, attn_dict = self.dual_attention(
            input_tensor, condition_tensor, return_attention=True
        )
        
        # 2. 门控机制（可选）
        if self.use_gating:
            gate_input = torch.cat([residual, attn_output], dim=-1)
            gate = self.gate(gate_input)
            attn_output = gate * attn_output
        
        # 3. 残差连接（可选）
        if self.use_residual:
            output = residual + attn_output
        else:
            output = attn_output
        
        # 4. FFN + LayerNorm
        output = self.output_norm(output)
        output = output + self.output_ffn(output)
        
        return output


# # ==================== 使用示例 ====================

# def example_usage():
#     """示例：如何使用动量融合的双重交叉注意力"""
    
#     batch_size = 4
#     seq_len = 64
#     num_words = 20
#     latent_dim = 512
#     text_latent_dim = 512
    
#     # 创建模拟数据
#     input_tensor = torch.randn(batch_size, seq_len, latent_dim)
#     condition_tensor = torch.randn(batch_size, num_words, text_latent_dim)
    
#     print("="*60)
#     print("双重交叉注意力（动量融合）测试")
#     print("="*60)
    
#     # 1. 固定动量
#     print("\n1. 固定动量融合 (momentum=0.7)")
#     model_fixed = DualCrossAttentionWithMomentum(
#         latent_dim=latent_dim,
#         text_latent_dim=text_latent_dim,
#         num_heads=8,
#         fusion_type='fixed',
#         momentum=0.7
#     )
#     output_fixed = model_fixed(input_tensor, condition_tensor)
#     print(f"   输入形状: {input_tensor.shape}")
#     print(f"   输出形状: {output_fixed.shape}")
#     print(f"   当前动量: {model_fixed._get_current_momentum():.4f}")
    
#     # 2. 可学习动量
#     print("\n2. 可学习动量融合")
#     model_learnable = DualCrossAttentionWithMomentum(
#         latent_dim=latent_dim,
#         text_latent_dim=text_latent_dim,
#         num_heads=8,
#         fusion_type='learnable',
#         momentum=0.5,
#         use_ema=True
#     )
    
#     # 模拟训练
#     optimizer = torch.optim.Adam(model_learnable.parameters(), lr=1e-3)
    
#     print("   训练前动量: {:.4f}".format(model_learnable._get_current_momentum()))
    
#     for epoch in range(5):
#         output_learnable = model_learnable(input_tensor, condition_tensor)
#         loss = output_learnable.mean()  # 模拟损失
        
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
        
#         if epoch % 2 == 0:
#             print(f"   Epoch {epoch}: 动量={model_learnable._get_current_momentum():.4f}, Loss={loss.item():.4f}")
    
#     # 3. 自适应动量
#     print("\n3. 自适应动量融合")
#     model_adaptive = DualCrossAttentionWithMomentum(
#         latent_dim=latent_dim,
#         text_latent_dim=text_latent_dim,
#         num_heads=8,
#         fusion_type='adaptive'
#     )
    
#     output_adaptive, attn_dict = model_adaptive(
#         input_tensor, condition_tensor, return_attention=True
#     )
    
#     stats = model_adaptive.get_fusion_statistics(input_tensor, condition_tensor)
#     print(f"   Word输出范数: {stats['word_norm']:.4f}")
#     print(f"   Global输出范数: {stats['global_norm']:.4f}")
#     print(f"   最终输出范数: {stats['output_norm']:.4f}")
#     print(f"   自适应权重均值: {stats['adaptive_alpha_mean']:.4f}")
#     print(f"   自适应权重标准差: {stats['adaptive_alpha_std']:.4f}")
    
#     # 4. 门控版本
#     print("\n4. 门控动量融合")
#     model_gated = DualCrossAttentionWithGatedMomentum(
#         latent_dim=latent_dim,
#         text_latent_dim=text_latent_dim,
#         num_heads=8,
#         use_residual=True,
#         use_gating=True
#     )
    
#     output_gated = model_gated(input_tensor, condition_tensor)
#     print(f"   输入形状: {input_tensor.shape}")
#     print(f"   输出形状: {output_gated.shape}")
    
#     print("\n" + "="*60)
#     print("总结：")
#     print("="*60)
#     print("1. 固定动量: 简单直接，适合快速实验")
#     print("2. 可学习动量: 端到端学习，自动调整权重")
#     print("3. 自适应动量: 每个位置不同权重，最灵活")
#     print("4. 门控融合: 结合残差和门控，最稳定")


# if __name__ == "__main__":
#     example_usage()