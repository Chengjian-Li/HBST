import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math
# import models.hypercore.nn as hnn
from models.hypercore.nn.attention.lorentz_former_conv import LorentzCrossModalMultiheadAttention,LorentzCrossModalMultiheadAttentionNewNew

from models.hypercore.manifolds import Lorentz
from models.hypercore.manifolds import PoincareBall
from models.hypercore.nn import PoincareLinear


class LorentzCTFCrossAttentionNew(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        manifold = Lorentz(c=1.0)
        # 初始化模型
        num_heads=1
        cross_config = {
            "manifold": manifold,
            "q_in_channels": latent_dim//num_heads,
            "kv_in_channels": text_latent_dim//num_heads,
            "out_channels": latent_dim,
            "num_heads": num_heads,
            "use_weight": False,
            "attention_type": "linear_focused",
            "trans_heads_concat": False,
            "normalize": True,
            "cross_modal_proj": False,
            "euclidean_out_dim":latent_dim
            
        }

        self.cross_model = LorentzCrossModalMultiheadAttentionNewNew(**cross_config)
        # self.word_cross_model = LorentzCrossModalMultiheadAttention(**cross_config)
        self.alpha=nn.Parameter(torch.ones(1))

    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        # B, T, D = input_tensor.shape
        # N = condition_tensor.shape[1]
        # H = self.num_head
        # head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        # y1=  self.cross_model(input_tensor,text_condition_tensor)
        y= self.cross_model(input_tensor,condition_tensor)
        # q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        # k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        # v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        # attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        # attn1 = F.softmax(attn1, dim=-1)
        # y1 = torch.matmul(attn1, v1).view(B, T, D)


        # query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        # key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # # key = F.softmax(key.view(B, N, H, -1), dim=1)
        # value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        # y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)

        # out=self.alpha*y1+(1-self.alpha)*y
        out=y
        return out

class LorentzCTFCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        manifold = Lorentz(c=1.0)
        # 初始化模型
        num_heads=1
        cross_config = {
            "manifold": manifold,
            "q_in_channels": latent_dim//num_heads,
            "kv_in_channels": text_latent_dim//num_heads,
            "out_channels": latent_dim,
            "num_heads": num_heads,
            "use_weight": False,
            "attention_type": "linear_focused",
            "trans_heads_concat": False,
            "normalize": True,
            "cross_modal_proj": False
        }
        self.cross_model = LorentzCrossModalMultiheadAttention(**cross_config)
        # self.word_cross_model = LorentzCrossModalMultiheadAttention(**cross_config)
        self.alpha=nn.Parameter(torch.ones(1))

    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        # B, T, D = input_tensor.shape
        # N = condition_tensor.shape[1]
        # H = self.num_head
        # head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        y1=  self.cross_model(input_tensor,text_condition_tensor)
        # y= self.cross_model(input_tensor,condition_tensor)
        # q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        # k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        # v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        # attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        # attn1 = F.softmax(attn1, dim=-1)
        # y1 = torch.matmul(attn1, v1).view(B, T, D)


        # query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        # key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # # key = F.softmax(key.view(B, N, H, -1), dim=1)
        # value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        # y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)

        # out=self.alpha*y1+(1-self.alpha)*y
        out=y1
        return out
class EnhancedResSoftCTFCrossAttention(nn.Module):
    def __init__(self, 
                 latent_dim, 
                 text_latent_dim, 
                 num_heads=8, 
                 dropout=0.0,
                 attention_type="parallel",  # "serial" or "parallel"
                 fusion_method="gated"):     # "alpha", "gated", "concat"
        super().__init__()
        self.num_heads = num_heads
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.attention_type = attention_type
        self.fusion_method = fusion_method
        
        # 规范化层
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        
        # 投影层 - 优化为一次性计算多头
        self.qkv_proj = nn.Linear(latent_dim, latent_dim * 3)
        self.text_kv_proj = nn.Linear(text_latent_dim, latent_dim * 2)
        
        # 
        # 动态缩放因子
        self.scale = nn.Parameter(torch.tensor(latent_dim ** -0.5))
        
        #  dropout层
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
        # 融合机制
        if self.fusion_method  == "alpha":
            self.alpha = nn.Parameter(torch.tensor(0.5))
        elif self.fusion_method  == "gated":
            self.gate = nn.Sequential(
                nn.Linear(latent_dim * 2, latent_dim),
                nn.Sigmoid()
            )
        elif fusion_method == "concat":
            self.concat_proj = nn.Linear(latent_dim * 2, latent_dim)
        
        # 输出投影
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        
        # 残差连接后的归一化
        self.final_norm = nn.LayerNorm(latent_dim)
        
        # 初始化参数
        self._reset_parameters()
        
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        nn.init.xavier_uniform_(self.text_kv_proj.weight)
        nn.init.zeros_(self.qkv_proj.bias)
        nn.init.zeros_(self.text_kv_proj.bias)
    
    def _multi_head_attention(self, query, key, value, mask=None):
        B, T, D = query.shape
        H = self.num_heads
        head_dim = D // H
        
        # 重塑为多头
        query = query.view(B, T, H, head_dim).transpose(1, 2)  # (B, H, T, head_dim)
        key = key.view(B, -1, H, head_dim).transpose(1, 2)      # (B, H, N, head_dim)
        value = value.view(B, -1, H, head_dim).transpose(1, 2)  # (B, H, N, head_dim)
        
        # 注意力计算
        attn = (query @ key.transpose(-2, -1)) * self.scale  # (B, H, T, N)
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
            
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # 加权求和
        out = attn @ value  # (B, H, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, D)  # (B, T, D)
        
        return out, attn
    
    def forward(self, input_tensor, condition_tensor, text_condition_tensor, mask: Optional[torch.Tensor] = None):
        B, T, D = input_tensor.shape
        
        # 规范化输入
        x = self.norm(input_tensor)
        text_cond = self.text_norm(text_condition_tensor)
        cond = self.text_norm(condition_tensor)
        
        # 投影到查询、键、值
        q, k_input, v_input = self.qkv_proj(x).chunk(3, dim=-1)
        text_k, text_v = self.text_kv_proj(text_cond).chunk(2, dim=-1)
        cond_k, cond_v = self.text_kv_proj(cond).chunk(2, dim=-1)
        
        # 计算两种注意力
        if self.attention_type == "parallel":
            # 并行计算注意力，提高效率
            y1, attn1 = self._multi_head_attention(q, text_k, text_v, mask)
            y2, attn2 = self._multi_head_attention(q, cond_k, cond_v, mask)
        else:  # serial
            # 串行计算，先句子级再条件级
            y1, attn1 = self._multi_head_attention(q, text_k, text_v, mask)
            # 使用第一次的输出作为第二次的查询
            y2, attn2 = self._multi_head_attention(y1, cond_k, cond_v, mask)
        
        # 融合两种注意力结果
        if self.fusion_method == "alpha":
            out = self.alpha * y1 + (1 - self.alpha) * y2
        elif self.fusion_method == "gated":
            gate = self.gate(torch.cat([y1, y2], dim=-1))
            out = gate * y1 + (1 - gate) * y2
        elif self.fusion_method == "concat":
            out = self.concat_proj(torch.cat([y1, y2], dim=-1))
        
        # 输出投影和残差连接
        out = self.out_proj(out)
        out = self.proj_dropout(out)
        out = input_tensor + out  # 残差连接
        out = self.final_norm(out)
        
        return out


class ResSoftCTFCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.alpha_pos=["before","after"][0]
        self.after_linear=True
        self.concat_result=False
        if self.concat_result:
            self.gating_linear = nn.Linear(latent_dim * 2, latent_dim)
        if self.after_linear:
            self.gating_linear = nn.Linear(latent_dim, latent_dim)


    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = F.softmax(torch.einsum('bnhd,bnhl->bhdl', key, value)* self.scale)
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        if self.concat_result:
            out = self.gating_linear(torch.cat([y1,y],dim=-1))
        else:
            if self.alpha_pos=="before":
                out=self.alpha*y1+(1-self.alpha)*y
            else:
                out=(1-self.alpha)*y1+self.alpha*y
            if self.after_linear:
                out=self.gating_linear(out)+out
        return out



class CrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, xf):
        B, T, D = x.shape
        N = xf.shape[1]
        H = self.num_head
        query = self.query(self.norm(x)).unsqueeze(2)
        key = self.key(self.text_norm(xf)).unsqueeze(1)
        query = query.view(B, T, H, -1)
        key = key.view(B, N, H, -1)
        attention = torch.einsum('bnhd,bmhd->bnmh', query, key) / math.sqrt(D // H)
        weight = self.dropout(F.softmax(attention, dim=2))
        value = self.value(self.text_norm(xf)).view(B, N, H, -1)
        y = torch.einsum('bnmh,bmhd->bnhd', weight, value).reshape(B, T, D)
        return y

class LinearCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor, condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        query = self.query(self.norm(input_tensor))
        key = self.key(self.text_norm(condition_tensor))
        query = F.softmax(query.view(B, T, H, -1), dim=-1)
        key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        return y



import torch
import torch.nn as nn
import torch.nn.functional as F

class ExpertsCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0, choose=2):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim **-0.5  # 添加缩放因子
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 使alpha可学习
        
        # 专家名称列表
        self.expert_names = ["wordattention", "Textattention", "JointWordTextattebntion", "CTFattention"]
        self.way = self.expert_names[choose]

    def wordattention(self, input_tensor, condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        query = self.query(self.norm(input_tensor))
        key = self.key(self.text_norm(condition_tensor))
        query = F.softmax(query.view(B, T, H, -1), dim=-1)
        key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        return y
    
    def Textattention(self, input_tensor, condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        query = self.query(self.norm(input_tensor))
        key = self.key(self.text_norm(condition_tensor))
        query = F.softmax(query.view(B, T, H, -1), dim=-1)
        key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        return y
    
    def JointWordTextattebntion(self, input_tensor, condition_tensor, text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        M = text_condition_tensor.shape[1]
        H = self.num_head
        query = self.query(self.norm(input_tensor))
        key1 = self.key(self.text_norm(condition_tensor))
        key2 = self.key(self.text_norm(text_condition_tensor))
        key = torch.cat([key1, key2], dim=1)
        query = F.softmax(query.view(B, T, H, -1), dim=-1)
        key = F.softmax(key.view(B, N+M, H, -1), dim=1)
        value1 = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        value2 = self.value(self.text_norm(text_condition_tensor)).view(B, M, H, -1)
        value = torch.cat([value1, value2], dim=1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        return y
    
    def CTFattention(self, input_tensor, condition_tensor, text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)

        # === Stage 2: word-level interaction ===
        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        
        # 组合两个阶段的结果
        out = self.alpha * y1 + (1 - self.alpha) * y
        return out

    def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
        if self.way == "wordattention":
            return self.wordattention(input_tensor, condition_tensor)
        elif self.way == "Textattention":
            return self.Textattention(input_tensor, condition_tensor)
        elif self.way == "JointWordTextattebntion":
            return self.JointWordTextattebntion(input_tensor, condition_tensor, text_condition_tensor)
        elif self.way == "CTFattention":
            return self.CTFattention(input_tensor, condition_tensor, text_condition_tensor)


# class MoEAttention(nn.Module):
#     """混合专家(Mixture of Experts)注意力模型"""
#     def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0, num_experts=4):
#         super().__init__()
#         self.num_experts = num_experts
#         self.latent_dim = latent_dim
        
#         # 创建4个专家模型，每个专家使用不同的注意力机制
#         self.experts = nn.ModuleList([
#             ExpertsCrossAttention(latent_dim, text_latent_dim, num_heads, dropout, choose=i)
#             for i in range(num_experts)
#         ])
        
#         # 门控网络 - 决定每个专家的权重
#         self.gate = nn.Sequential(
#             nn.Linear(latent_dim + text_latent_dim, latent_dim // 2),
#             nn.ReLU(),
#             nn.Dropout(dropout),
#             nn.Linear(latent_dim // 2, num_experts),
#             nn.Softmax(dim=-1)  # 确保权重之和为1
#         )
        
#         # 可选：最终投影层，整合专家输出
#         self.final_proj = nn.Linear(latent_dim, latent_dim)
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, input_tensor, condition_tensor, text_condition_tensor=None):
#         # 准备门控网络的输入：将输入特征和条件特征拼接
#         # 取condition_tensor的第一个时间步作为全局特征
#         # global_condition = condition_tensor[:, 0, :]  # (B, text_latent_dim)
#         # 取input_tensor的平均作为全局输入特征
#         global_input = torch.mean(input_tensor, dim=1).unsqueeze(1)  # (B, latent_dim)
#         # ``
#         # 门控网络输入：拼接全局特征
#         gate_input = torch.cat([global_input, text_condition_tensor], dim=-1)  # (B, latent_dim + text_latent_dim)
#         # 计算每个专家的权重 (B, num_experts)
#         expert_weights = self.gate(gate_input)
        
#         # 收集所有专家的输出
#         expert_outputs = []
#         for i, expert in enumerate(self.experts):
#             if i < 2:  # wordattention和Textattention不需要text_condition_tensor
#                 out = expert(input_tensor, condition_tensor)
#             else:  # JointWordTextattebntion和CTFattention需要text_condition_tensor
#                 out = expert(input_tensor, condition_tensor, text_condition_tensor)
#             expert_outputs.append(out.unsqueeze(-1))  # 增加一个维度用于后续拼接
        
#         # 将所有专家输出拼接 (B, T, latent_dim, num_experts)
#         expert_outputs = torch.cat(expert_outputs, dim=-1)
        
#         # 应用专家权重，加权求和 (B, T, latent_dim)
#         # 调整权重形状以便广播: (B, 1, 1, num_experts)
#         expert_weights = expert_weights.view(-1, 1, 1, self.num_experts)
#         moe_output = torch.sum(expert_outputs * expert_weights, dim=-1)
        
#         # 最终投影和残差连接
#         moe_output = self.dropout(self.final_proj(moe_output))
#         return input_tensor + moe_output  # 残差连接


# ---------------------- 2. Gumbel-Softmax Top-k 稀疏路由函数（修复数值稳定性） ----------------------
def gumbel_topk_softmax(logits, tau=1.0, top_k=2, hard=False):
    """
    稀疏可微路由：Gumbel-Softmax + Top-k选择
    Args:
        logits: 门控网络输出的对数概率，shape [B, num_experts]
        tau: 温度参数（越小越接近硬选择）
        top_k: 每个样本激活的专家数量
        hard: 是否返回硬选择结果（one-hot）
    Returns:
        expert_weights: 稀疏专家权重（未激活专家权重为0），shape [B, num_experts]
    """
    B, E = logits.size()
    device = logits.device

    # 生成Gumbel噪声（添加数值稳定性保护，避免log(0)）
    uniform_noise = torch.rand(B, E, device=device)
    gumbel_noise = -torch.log(-torch.log(uniform_noise + 1e-10) + 1e-10)  # [B, E]

    # 加入Gumbel噪声后的logits
    noisy_logits = logits + gumbel_noise  # [B, E]

    # 1. 选择Top-k专家（获取索引和掩码）
    _, topk_idx = torch.topk(noisy_logits, k=top_k, dim=1)  # [B, top_k]
    topk_mask = torch.zeros_like(logits, device=device)
    topk_mask = topk_mask.scatter_(dim=1, index=topk_idx, value=1.0)  # [B, E]：激活专家为1

    # 2. 对Top-k专家的logits做Softmax（归一化到激活子集）
    # 仅保留激活专家的logits，其他设为-∞（Softmax后为0）
    masked_logits = logits.masked_fill(topk_mask == 0, -1e9)
    expert_weights = F.softmax(masked_logits / tau, dim=1)  # [B, E]

    # 3. 硬选择模式（保留梯度，类似Straight-Through Estimator）
    if hard:
        # 硬权重：激活专家均分权重（或设为1，此处均分更稳定）
        hard_weights = torch.zeros_like(expert_weights, device=device)
        hard_weights = hard_weights.scatter_(dim=1, index=topk_idx, value=1.0 / top_k)  # [B, E]
        # 梯度传播：硬权重 - 软权重（detach） + 软权重（保留梯度）
        expert_weights = (hard_weights - expert_weights).detach() + expert_weights

    return expert_weights


# ---------------------- 3. 稀疏MoE注意力模块（修复维度匹配和特征适配） ----------------------
class MoEAttention(nn.Module):
    """带Gumbel-Softmax Top-k稀疏选择的MoE注意力"""
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0,
                 num_experts=4, tau=1.0, top_k=2, hard=True):
        super().__init__()
        self.num_experts = num_experts
        self.latent_dim = latent_dim
        self.text_latent_dim = text_latent_dim
        self.tau = tau  # Gumbel-Softmax温度
        self.top_k = top_k  # 稀疏激活专家数
        self.hard = hard  # 是否硬选择
        # self.down=nn.linear(text_latent_dim,latent_dim)
        # 1. 初始化4个专家（对应4种注意力机制）
        self.experts = nn.ModuleList([
            ExpertsCrossAttention(self.latent_dim, text_latent_dim, num_heads, dropout, choose=i)
            for i in range(2)
        ])

        # 2. 门控网络（输出logits，不提前做Softmax）
        self.gate = nn.Sequential(
            nn.Linear(self.latent_dim + text_latent_dim, self.latent_dim // 2),  # 输入：主模态全局+文本全局
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.latent_dim // 2, num_experts)  # 输出：每个专家的logits
        )

        # 3. 最终特征整合
        self.final_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        """
        Args:
            input_tensor: 主模态特征（如图像区域特征），shape [B, T, latent_dim]
            condition_tensor: 单词级文本特征，shape [B, W, text_latent_dim]（W=单词数）
            text_condition_tensor: 文本级特征（如句子级），shape [B, 1, text_latent_dim]
        Returns:
            final_output: 稀疏MoE输出（含残差连接），shape [B, T, latent_dim]
            expert_weights: 专家权重（稀疏），shape [B, num_experts]（用于分析激活情况）
        """
        B, T, D = input_tensor.shape
        device = input_tensor.device

        # ---------------------- 步骤1：计算门控权重（稀疏） ----------------------
        # 主模态全局特征：对序列维度求平均（[B, T, D] → [B, D]）
        global_input = torch.mean(input_tensor, dim=1)  # 修复：移除多余的unsqueeze，避免维度膨胀
        # 文本级全局特征：移除序列维度（[B, 1, text_dim] → [B, text_dim]）
        global_text = text_condition_tensor.squeeze(1)  # 确保与主模态全局特征维度匹配

        # 门控输入：拼接主模态全局+文本全局特征（[B, D + text_dim]）
        gate_input = torch.cat([global_input, global_text], dim=-1)
        # 门控输出logits → 稀疏权重（Gumbel-Softmax Top-k）
        logits = self.gate(gate_input)  # [B, num_experts]
        expert_weights = gumbel_topk_softmax(
            logits, tau=self.tau, top_k=self.top_k, hard=self.hard
        )  # [B, num_experts]

        # ---------------------- 步骤2：稀疏激活专家并计算输出 ----------------------
        moe_output = torch.zeros(B, T, D, device=device)  # 初始化输出

        for expert_idx, expert in enumerate(self.experts):
            # 专家激活掩码：当前专家被激活的样本标记为1（[B, 1, 1]，便于广播）
            active_mask = (expert_weights[:, expert_idx] > 1e-8).float().view(B, 1, 1)
            if active_mask.sum() == 0:  # 无样本激活当前专家，跳过计算（减少冗余）
                continue

            # 根据专家类型调用对应方法
            if expert_idx < 2:  # 专家0（word）、1（Text）：无需text_condition_tensor
                expert_out = expert(input_tensor, condition_tensor)  # [B, T, D]
            else:  # 专家2（Joint）、3（CTF）：需传入text_condition_tensor
                expert_out = expert(input_tensor, condition_tensor, text_condition_tensor)  # [B, T, D]

            # 仅累加激活样本的专家输出（掩码过滤）
            moe_output += expert_out * active_mask

        # ---------------------- 步骤3：最终整合与残差连接 ----------------------
        moe_output = self.dropout(self.final_proj(moe_output))  # 投影+ dropout
        final_output = input_tensor + moe_output  # 残差连接（保留主模态原始信息）

        return final_output

        



class GlobalCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5

    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        out = torch.matmul(attn1, v1).view(B, T, D)


       
        return out
class LocalCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5

    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        
        out=self.alpha*y1+(1-self.alpha)*y
        return out
class CTFCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=6, dropout=0.0):
        super().__init__()
        num_heads=6
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        # self.alpha = 1
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5

    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        
        out=self.alpha*y1+(1-self.alpha)*y
        # out=y
        return out


class CMHAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=6, dropout=0.0):
        super().__init__()
        num_heads=6
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        # self.alpha = 1
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5

    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        
        out=self.alpha*y1+(1-self.alpha)*y
        # out=y
        return out


class ADDCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        # self.alpha = 1
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5

    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        
        out=y1+y
        return out
class ConcatCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)

        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.alpha = nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # ★ 新增：融合 y1 与 y 的线性层
        self.fuse_linear = nn.Linear(latent_dim * 2, latent_dim)

    def forward(self, input_tensor, condition_tensor, text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H

        # === Stage 1: sentence-level attention ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)

        # === Stage 2: token-level attention ===
        query = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, head_dim)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, head_dim)

        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)

        # === ★ 融合：拼接后过线性层 ===
        out = torch.cat([y1, y], dim=-1)      # (B, T, 2D)
        out = self.fuse_linear(out)           # (B, T, D)

        return out



class ShareCTFCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.alpha_pos=["before","after"][0]
        self.after_linear=True
        self.concat_result=False
        if self.concat_result:
            self.gating_linear = nn.Linear(latent_dim * 2, latent_dim)
        if self.after_linear:
            self.gating_linear = nn.Linear(latent_dim, latent_dim)


    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        # query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value)* self.scale )
        y = torch.einsum('bnhd,bhdl->bnhl', q1, attention).reshape(B, T, D)
        if self.concat_result:
            out = self.gating_linear(torch.cat([y1,y],dim=-1))
        else:
            if self.alpha_pos=="before":
                out=self.alpha*y1+(1-self.alpha)*y
            else:
                out=(1-self.alpha)*y1+self.alpha*y
            if self.after_linear:
                out+=input_tensor
                out=self.gating_linear(out)
        return out

class ShareGateCTFCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.alpha_pos=["before","after"][0]
        self.after_linear=True
        self.concat_result=False
        if self.concat_result:
            self.gating_linear = nn.Linear(latent_dim * 2, latent_dim)
        if self.after_linear:
            self.gating_linear = nn.Linear(latent_dim, latent_dim)


    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        # query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value)* self.scale )
        y = torch.einsum('bnhd,bhdl->bnhl', q1, attention).reshape(B, T, D)
        if self.concat_result:
            out = self.gating_linear(torch.cat([y1,y],dim=-1))
        else:
            if self.alpha_pos=="before":
                out=self.alpha*y1+(1-self.alpha)*y
            else:
                out=(1-self.alpha)*y1+self.alpha*y
            if self.after_linear:
                out+=input_tensor
                out=self.gating_linear(out)*torch.sigmoid(out)
        return out 

class ResCTFCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.alpha_pos=["before","after"][0]
        self.after_linear=True
        self.concat_result=False
        if self.concat_result:
            self.gating_linear = nn.Linear(latent_dim * 2, latent_dim)
        if self.after_linear:
            self.gating_linear = nn.Linear(latent_dim, latent_dim)


    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        if self.concat_result:
            out = self.gating_linear(torch.cat([y1,y],dim=-1))
        else:
            if self.alpha_pos=="before":
                out=self.alpha*y1+(1-self.alpha)*y
            else:
                out=(1-self.alpha)*y1+self.alpha*y
            if self.after_linear:
                out=self.gating_linear(out)+out
        return out



class GateCTFCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha=nn.Parameter(torch.ones(1))
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.alpha_pos=["before","after"][0]
        self.after_linear=True
        self.concat_result=False
        if self.concat_result:
            self.gating_linear = nn.Linear(latent_dim * 2, latent_dim)
        if self.after_linear:
            self.gating_linear = nn.Linear(latent_dim, latent_dim)


    def forward(self, input_tensor, condition_tensor,text_condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head
        head_dim = D // H
        # === Stage 1: sentence-level interaction ===
        q1 = self.query(self.norm(input_tensor)).view(B, T, H, head_dim)
        k1 = self.key(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)
        v1 = self.value(self.text_norm(text_condition_tensor)).view(B, 1, H, head_dim)

        attn1 = torch.matmul(q1, k1.transpose(-2, -1)) * self.scale  # (B, T, H, 1)
        attn1 = F.softmax(attn1, dim=-1)
        y1 = torch.matmul(attn1, v1).view(B, T, D)


        query = self.query(self.norm(input_tensor)).view(B, T, H, -1)
        key = self.key(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # query = F.softmax(query.view(B, T, H, -1), dim=-1)
        # key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value)* self.scale )
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        if self.concat_result:
            out = self.gating_linear(torch.cat([y1,y],dim=-1))
        else:
            if self.alpha_pos=="before":
                out=self.alpha*y1+(1-self.alpha)*y
            else:
                out=(1-self.alpha)*y1+self.alpha*y
            if self.after_linear:
                out+=input_tensor
                out=self.gating_linear(out)*torch.sigmoid(out)
        return out 

class DualCrossAttention(nn.Module):
    def __init__(self, latent_dim, text_latent_dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor, condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]
        H = self.num_head

        # 1. Word-level Cross Attention
        query = self.query(self.norm(input_tensor))
        key = self.key(self.text_norm(condition_tensor))
        query = F.softmax(query.view(B, T, H, -1), dim=-1)
        key = F.softmax(key.view(B, N, H, -1), dim=1)
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        word_y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)

        # 2. Global Cross Attention (NO repeat, just one global token per batch)
        global_info = condition_tensor.mean(dim=1)  # (B, text_latent_dim)
        # Project to key/value
        global_key = self.key(self.text_norm(global_info)).view(B, H, -1)  # (B, H, D//H)
        global_value = self.value(self.text_norm(global_info)).view(B, H, -1)  # (B, H, D//H)
        global_key = global_key.unsqueeze(1)  # (B, 1, H, D//H)
        global_value = global_value.unsqueeze(1)  # (B, 1, H, D//H)

        # Query from word_y
        global_query = self.query(self.norm(word_y)).view(B, T, H, -1)  # (B, T, H, D//H)
        # Attention: (B, T, H, D//H) x (B, 1, H, D//H) -> (B, T, H)
        attn_weights = torch.einsum('bthd,bshd->bths', global_query, global_key) / (D // H) ** 0.5
        attn_weights = F.softmax(attn_weights, dim=3)
        # Weighted sum: (B, T, H, 1, D//H) * (B, 1, H, D//H) -> (B, T, H, D//H)
        cross_attention_output = torch.einsum('bths,bshd->bthd', attn_weights, global_value)
        cross_attention_output = cross_attention_output.reshape(B, T, D)

        return cross_attention_output