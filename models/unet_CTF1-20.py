import clip
import math
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import geoopt
from einops.layers.torch import Rearrange
from einops import rearrange
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from .HGCN import HyperGCNTraining
from .CrossAttention import *
from .hypercore.manifolds import PoincareBall,Lorentz
import models.hypercore.nn as hnn
from .GAT import SequentialTextProcessor
from .ALL_Attention import *
from .PoincareCMHAttention import *
from datasets.bodypart import whole2parts,parts2whole,parts2whole_fine,whole2parts_fine
from .HBF import HyperbolicBilingualFusion,LorentzBilingualFusion
try:
    import cn_clip.clip as cn_clip  # 阿里 CN-CLIP
except ImportError:
    cn_clip = None
# ===================== UNet组件 (保持不变) =====================
class TimestepEmbedder(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(TimestepEmbedder, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[x]

class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)

class Upsample1d(nn.Module):
    def __init__(self, dim_in, dim_out=None):
        super().__init__()
        dim_out = dim_out or dim_in
        self.conv = nn.ConvTranspose1d(dim_in, dim_out, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)

class Conv1dBlock(nn.Module):
    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=4, zero=False):
        super().__init__()
        self.out_channels = out_channels
        self.block = nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm = nn.GroupNorm(n_groups, out_channels)
        self.activation = nn.Mish()
        if zero:
            nn.init.zeros_(self.block.weight)
            nn.init.zeros_(self.block.bias)

    def forward(self, x):
        x = self.block(x)
        batch_size, channels, horizon = x.size()
        x = rearrange(x, 'batch channels horizon -> (batch horizon) channels')
        x = self.norm(x)
        x = rearrange(x.reshape(batch_size, horizon, channels), 'batch horizon channels -> batch channels horizon')
        return self.activation(x)

class Conv1dAdaGNBlock(nn.Module):
    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=4):
        super().__init__()
        self.out_channels = out_channels
        self.block = nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.group_norm = nn.GroupNorm(n_groups, out_channels)
        self.avtication = nn.Mish()

    def forward(self, x, scale, shift):
        x = self.block(x)
        batch_size, channels, horizon = x.size()
        x = rearrange(x, 'batch channels horizon -> (batch horizon) channels')
        x = self.group_norm(x)
        x = rearrange(x.reshape(batch_size, horizon, channels), 'batch horizon channels -> batch channels horizon')
        x = x * (1 + scale) + shift
        return self.avtication(x)

class ResidualTemporalBlock(nn.Module):
    def __init__(self, inp_channels, out_channels, embed_dim, kernel_size=5,
                 zero=True, n_groups=8, dropout=0.1, adagn=True):
        super().__init__()
        self.adagn = adagn
        self.blocks = nn.ModuleList([
            (Conv1dAdaGNBlock(inp_channels, out_channels, kernel_size, n_groups) if adagn
             else Conv1dBlock(inp_channels, out_channels, kernel_size)),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups, zero=zero),
        ])
        self.time_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(embed_dim, out_channels * 2 if adagn else out_channels),
            Rearrange('batch t -> batch t 1'),
        )
        self.dropout = nn.Dropout(dropout)
        if zero:
            nn.init.zeros_(self.time_mlp[1].weight)
            nn.init.zeros_(self.time_mlp[1].bias)
        self.residual_conv = nn.Conv1d(inp_channels, out_channels, 1) \
            if inp_channels != out_channels else nn.Identity()

    def forward(self, x, time_embeds=None):
        if self.adagn:
            scale, shift = self.time_mlp(time_embeds).chunk(2, dim=1)
            out = self.blocks[0](x, scale, shift)
        else:
            out = self.blocks[0](x) + self.time_mlp(time_embeds)
        out = self.blocks[1](out)
        out = self.dropout(out)
        return out + self.residual_conv(x)





class ResidualCrossAttentionLayer(nn.Module):
    def __init__(self, dim1, dim2, num_heads=8, dropout=0.1, no_eff=False):
        super(ResidualCrossAttentionLayer, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.num_heads = num_heads
        self.no_eff=no_eff
        if no_eff=="Cross":
            self.cross_attention = CrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )
        elif no_eff=="linear":
            self.cross_attention = LinearCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )
        elif no_eff=="Dual":
            self.cross_attention = DualCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )      
        elif no_eff=="DSL":
            self.cross_attention = DualCrossAttentionWithMomentum(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                fusion_type='learnable'
                        )   
        elif no_eff=="CTF":
            self.cross_attention = CTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )   
        elif no_eff=="CTFHM":
            self.cross_attention = CMHAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )       
        elif no_eff=="CTFHMV1":
            self.cross_attention = PoincareCMHAttentionV1(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )   
        elif no_eff=="CTFHMV2":
            self.cross_attention = PoincareCMHAttentionV2(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )  
        elif no_eff=="CTFHMV3":
            self.cross_attention = PoincareCMHAttentionV3(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )      
        elif no_eff=="CTFHMV4":
            self.cross_attention = PoincareCMHAttentionV4(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )      
        elif no_eff=="CTFHMV5":
            self.cross_attention = PoincareCMHAttentionV5(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )      
        elif no_eff=="CTFHMV6":
            self.cross_attention = PoincareCMHAttentionV6(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )      
        elif no_eff=="CTFHMV7":
            self.cross_attention = PoincareCMHAttentionV7(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )   
        elif no_eff=="CTFHMV8":
            self.cross_attention = PoincareCMHAttentionV8(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )   
        elif no_eff=="CTFHMV9":
            self.cross_attention = PoincareCMHAttentionV9(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )     
        elif no_eff=="CTFHMV10":
            self.cross_attention = PoincareCMHAttentionV10(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
        elif no_eff=="CTFHMV11":
            self.cross_attention = PoincareCMHAttentionV11(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
        elif no_eff=="CTFHMV11Hybrid":
            self.cross_attention = PoincareCMHAttentionV11Hybrid(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
        elif no_eff=="CTFHMV11HybridGCN":
            self.cross_attention = PoincareCMHAttentionV11HybridGCN(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
        elif no_eff=="CTFHMV12":
            self.cross_attention = PoincareCMHAttentionV12(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )  
        elif no_eff=="CTFHMV13":
            self.cross_attention = PoincareCMHAttentionV13(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )  
        elif no_eff=="CTFHMV19HybridGCN":
            self.cross_attention = PoincareCMHAttentionV19HybridGCN(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )
        elif no_eff=="CTFHMV19HybridHGCN":
            self.cross_attention = PoincareCMHAttentionV19HybridHGCN(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )
            
        elif no_eff=="CTFHMV20HybridHGCNOT":
            self.cross_attention = PoincareCMHOTAttentionV20(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )
            
        elif no_eff=="CTFHMV21":
            self.cross_attention = PoincareCMHOTAttentionV21(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )         
        elif no_eff=="CTFHMV22":
            self.cross_attention = PoincareCMHOTAttentionV22(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )      

               
        elif no_eff=="CTFADD":
            self.cross_attention = ADDCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
        elif no_eff=="CTFConcat":
            self.cross_attention = ConcatCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )   
        elif no_eff=="ShareCTF":
            self.cross_attention = ShareCTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )              
        elif no_eff=="ShareGateCTF":
            self.cross_attention = ShareGateCTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
        elif no_eff=="GateCTF":
            self.cross_attention = GateCTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )   
        elif no_eff=="ResCTF":
            self.cross_attention = ResCTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            ) 
        elif no_eff=="ResSoftCTF":
            self.cross_attention = ResSoftCTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )
        elif no_eff=="EResSoftCTF":
            self.cross_attention = EnhancedResSoftCTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )        
        elif no_eff=="MoECTFAttn":
            self.cross_attention = MoEAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )       
        elif no_eff=="ECTFAttn":
            self.cross_attention = ExpertsCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )     
        elif no_eff=="LCTF":
            self.cross_attention = LorentzCTFCrossAttention(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
        elif no_eff=="LCTFNew":
            self.cross_attention = LorentzCTFCrossAttentionNew(
                latent_dim=dim1,
                text_latent_dim=dim2,
                num_heads=num_heads,
                dropout=dropout
            )    
         
                                              
#python -m scripts.evaluation --opt_path ./checkpoints/kit/kit_condunet1dCLIPDSLLearnable/opt.txt

    def forward(self, input_tensor, condition_tensor, cond_indices):
        
        if cond_indices.numel() == 0:
            return input_tensor
        x = input_tensor
        x = x[cond_indices].permute(0, 2, 1)
        word_out,text_out=condition_tensor
        if not "CTF" in self.no_eff:
            x = self.cross_attention(x, word_out[cond_indices])
        else:
            x = self.cross_attention(x, word_out[cond_indices],text_out[cond_indices])
        x = x.permute(0, 2, 1)
        input_tensor[cond_indices] = input_tensor[cond_indices] + x
        return input_tensor

class CondConv1DBlock(nn.Module):
    def __init__(self, dim_in, dim_out, cond_dim, time_dim, adagn=True,
                 zero=True, no_eff=False, dropout=0.1):
        super().__init__()
        self.conv1d = ResidualTemporalBlock(dim_in, dim_out, embed_dim=time_dim,
                                            adagn=adagn, zero=zero, dropout=dropout)
        self.cross_attn = ResidualCrossAttentionLayer(dim1=dim_out, dim2=cond_dim,
                                                       no_eff=no_eff, dropout=dropout)

    def forward(self, x, t, cond, cond_indices=None):
        x = self.conv1d(x, t)
        x = self.cross_attn(x, cond, cond_indices)
        return x

class CondUnet1D(nn.Module):
    def __init__(self, input_dim, cond_dim, dim=128, dim_mults=(1, 2, 4, 8),
                 dims=None, time_dim=512, adagn=True, zero=True, dropout=0.1, no_eff=False):
        super().__init__()
        if not dims:
            dims = [input_dim, *map(lambda m: int(dim * m), dim_mults)]
        print('dims:', dims, 'mults:', dim_mults)
        in_out = list(zip(dims[:-1], dims[1:]))

        self.time_mlp = nn.Sequential(
            TimestepEmbedder(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.Mish(),
            nn.Linear(time_dim * 4, time_dim),
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])

        for ind, (dim_in, dim_out) in enumerate(in_out):
            self.downs.append(
                nn.ModuleList([
                    CondConv1DBlock(dim_in, dim_out, cond_dim, time_dim, adagn=adagn,
                                    zero=zero, no_eff=no_eff, dropout=dropout),
                    CondConv1DBlock(dim_out, dim_out, cond_dim, time_dim, adagn=adagn,
                                    zero=zero, no_eff=no_eff, dropout=dropout),
                    Downsample1d(dim_out)
                ]))

        mid_dim = dims[-1]
        self.mid_block1 = CondConv1DBlock(dim_in=mid_dim, dim_out=mid_dim, cond_dim=cond_dim,
                                          time_dim=time_dim, adagn=adagn, zero=zero,
                                          no_eff=no_eff, dropout=dropout)
        self.mid_block2 = CondConv1DBlock(dim_in=mid_dim, dim_out=mid_dim, cond_dim=cond_dim,
                                          time_dim=time_dim, adagn=adagn, zero=zero,
                                          no_eff=no_eff, dropout=dropout)

        last_dim = mid_dim
        for ind, dim_out in enumerate(reversed(dims[1:])):
            self.ups.append(
                nn.ModuleList([
                    Upsample1d(last_dim, dim_out),
                    CondConv1DBlock(dim_out * 2, dim_out, cond_dim, time_dim, adagn=adagn,
                                    zero=zero, no_eff=no_eff, dropout=dropout),
                    CondConv1DBlock(dim_out, dim_out, cond_dim, time_dim, adagn=adagn,
                                    zero=zero, no_eff=no_eff, dropout=dropout),
                ]))
            last_dim = dim_out
        self.final_conv = nn.Conv1d(dim_out, input_dim, 1)

        if zero:
            nn.init.zeros_(self.final_conv.weight)
            nn.init.zeros_(self.final_conv.bias)

    def forward(self, x, t, cond, cond_indices):
        temb = self.time_mlp(t)
        h = []
        for block1, block2, downsample in self.downs:
            x = block1(x, temb, cond, cond_indices)
            x = block2(x, temb, cond, cond_indices)
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, temb, cond, cond_indices)
        x = self.mid_block2(x, temb, cond, cond_indices)

        for upsample, block1, block2 in self.ups:
            x = upsample(x)
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, temb, cond, cond_indices)
            x = block2(x, temb, cond, cond_indices)

        x = self.final_conv(x)
        return x

# ===================== 多GPU兼容的HGAT组件 =====================

class DependencyTreeBuilder:
    """延迟加载版本,支持多进程"""
    def __init__(self, dep_types=None):
        self.nlp = None  # 延迟加载
        self.dep_types = dep_types
        self.dep_type2idx = None

    def _ensure_nlp_loaded(self):
        """每个进程独立加载SpaCy模型"""
        if self.nlp is None:
            self.nlp = spacy.load('en_core_web_sm')
            if self.dep_types is None:
                self.dep_types = sorted(list(self.nlp.get_pipe("parser").labels))
            self.dep_type2idx = {t: i for i, t in enumerate(self.dep_types)}

    def parse(self, texts):
        self._ensure_nlp_loaded()
        all_words, all_adj, all_edge_types = [], [], []
        for text in texts:
            doc = self.nlp(text)
            words = [token.text for token in doc]
            N = len(words)
            adj = np.zeros((N, N), dtype=np.float32)
            edge_types = np.zeros((N, N), dtype=np.int64)
            for token in doc:
                if token.i == token.head.i:
                    continue
                adj[token.head.i, token.i] = 1
                edge_types[token.head.i, token.i] = self.dep_type2idx.get(token.dep_, 0)
            all_words.append(words)
            all_adj.append(adj)
            all_edge_types.append(edge_types)
        return all_words, all_adj, all_edge_types

class EdgeEmbedding(nn.Module):
    def __init__(self, rel_num, edge_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(rel_num, edge_dim)

    def forward(self, edge_types):
        return self.embedding(edge_types)

class HyperbolicGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim, c=1.0):
        super().__init__()
        self.manifold = geoopt.manifolds.PoincareBall(c=c)
        self.fc = nn.Linear(in_dim, out_dim)
        self.fc_edge = nn.Linear(edge_dim, out_dim)
        self.attn_fc = nn.Linear(2 * out_dim, 1)
        self.c = c

    def forward(self, node_feats, adj, edge_embeds, node_mask=None):
        is_batch = node_feats.dim() == 3
        
        if not is_batch:
            node_feats = node_feats.unsqueeze(0)
            adj = adj.unsqueeze(0)
            edge_embeds = edge_embeds.unsqueeze(0)
            if node_mask is not None:
                node_mask = node_mask.unsqueeze(0)
        
        B, N, D_in = node_feats.shape
        
        h = self.fc(node_feats)
        edge_h = self.fc_edge(edge_embeds)
        
        h_flat = h.reshape(-1, h.size(-1))
        h_flat = self.manifold.expmap0(h_flat)
        h = h_flat.reshape(B, N, -1)
        
        h_i = h.unsqueeze(2).expand(B, N, N, -1)
        h_j = h.unsqueeze(1).expand(B, N, N, -1)
        
        attn_input = torch.cat([h_i, h_j + edge_h], dim=-1)
        attn_scores = self.attn_fc(attn_input).squeeze(-1)
        
        mask = (adj > 0).float()
        
        if node_mask is not None:
            valid_i = node_mask.unsqueeze(2).float()
            valid_j = node_mask.unsqueeze(1).float()
            mask = mask * valid_i * valid_j
        
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, 0.0)
        
        neighbor_feats = h_j + edge_h
            # 选择聚合方式
        # if self.training and self.manifold.c > 0.1:  # 训练时用精确版
        #     agg = self.mobius_aggregate_batch(h, edge_h, attn_weights, mask)
        # else:  # 推理时用近似版
        #     agg = torch.einsum('bnm,bnmd->bnd', attn_weights, neighbor_feats)
        #     # 投影回Poincaré球
        #     agg_flat = agg.reshape(-1, agg.size(-1))
        #     agg_flat = self.manifold.projx(agg_flat)  # 确保在流形上
        #     agg = agg_flat.reshape(B, N, -1)
        agg = torch.einsum('bnm,bnmd->bnd', attn_weights, neighbor_feats)
        # 投影回Poincaré球
        agg_flat = agg.reshape(-1, agg.size(-1))
        agg_flat = self.manifold.projx(agg_flat)  # 确保在流形上
        agg = agg_flat.reshape(B, N, -1)        
        # 投影回流形
        agg_flat = agg.reshape(-1, agg.size(-1))
        agg_flat = self.manifold.projx(agg_flat)
        agg = agg_flat.reshape(B, N, -1)
        
        if node_mask is not None:
            agg = agg * node_mask.unsqueeze(-1).float()
        
        if not is_batch:
            agg = agg.squeeze(0)
        
        return agg
    def mobius_aggregate_batch(self, h, edge_h, attn_weights, mask):
        """
        精确的批量Möbius加法聚合 (可选,速度较慢)
        h: [B, N, D]
        edge_h: [B, N, N, D]
        attn_weights: [B, N, N]
        mask: [B, N, N]
        """
        B, N, D = h.shape
        h_j = h.unsqueeze(1).expand(B, N, N, D)  # [B, N, N, D]
        neighbor_feats = h_j + edge_h  # [B, N, N, D]
        
        # 对每个节点聚合其邻居
        agg_list = []
        for b in range(B):
            batch_agg = []
            for i in range(N):
                node_agg = torch.zeros(D, device=h.device)
                for j in range(N):
                    if mask[b, i, j] > 0:
                        weighted_feat = attn_weights[b, i, j] * neighbor_feats[b, i, j]
                        node_agg = self.manifold.mobius_add(node_agg, weighted_feat)
                batch_agg.append(node_agg)
            agg_list.append(torch.stack(batch_agg))
        return torch.stack(agg_list)  # [B, N, D]
class HyperbolicTextTreeGAT(nn.Module):
    def __init__(self, word_dim, edge_rel_num, edge_dim=32, hidden_dim=256, num_layers=2, c=1.0):
        super().__init__()
        self.edge_embedding = EdgeEmbedding(edge_rel_num, edge_dim)
        self.gat_layers = nn.ModuleList([
            HyperbolicGATLayer(word_dim if i == 0 else hidden_dim, hidden_dim, edge_dim, c)
            for i in range(num_layers)
        ])

    def forward(self, node_feats, adj, edge_types, node_mask=None):
        edge_embeds = self.edge_embedding(edge_types)
        for gat in self.gat_layers:
            node_feats = gat(node_feats, adj, edge_embeds, node_mask)
        return node_feats
class HyperbolicTextTreeHNNGCN(nn.Module):
    def __init__(self, word_dim, edge_rel_num, edge_dim=32, hidden_dim=256, num_layers=2, c=1.0):
        super().__init__()
        # self.edge_embedding = EdgeEmbedding(edge_rel_num, edge_dim)
        # feat_dim=23
        dim=64
        self.down=nn.Linear(hidden_dim,dim)
        self.manifold_in = PoincareBall(1.0, learnable=True)
        self.manifold_hidden = PoincareBall(1.0, learnable=True)
        self.manifold_out = PoincareBall(1.0, learnable=True)
        self.hgcn_layers1=hnn.HGCNConv(self.manifold_in, self.manifold_hidden, dim, dim, dropout=0.0, act=F.relu, use_bias=1, use_att=False, local_agg=False)
        self.hgcn_layers2=hnn.HGCNConv(self.manifold_in, self.manifold_hidden, dim, dim, dropout=0.0, act=F.relu, use_bias=1, use_att=False, local_agg=False)
        self.up=nn.Linear(dim,hidden_dim)

    def forward(self, node_feats, adj, edge_types, node_mask=None):
        # edge_embeds = self.edge_embedding(edge_types)
        # for gat in self.gat_layers:
        node_feats=self.down(node_feats)
        temp=[]
        for i in range(len(node_feats)):
            x = self.manifold_in.proj(self.manifold_in.expmap0(self.manifold_in.proj_tan0(node_feats[i,...],)))
            x, adj_ = self.hgcn_layers1((x, adj[i,...]))
            y, adj_ = self.hgcn_layers1((x, adj_))
            y=self.manifold_in.logmap0(y)
            temp.append(y)
        node_feats=self.up(torch.stack(temp))
        return node_feats
class HyperbolicTextTreeHNNLGCN(nn.Module):
    def __init__(self, word_dim, edge_rel_num, edge_dim=32, hidden_dim=256, num_layers=2, c=1.0):
        super().__init__()
        # self.edge_embedding = EdgeEmbedding(edge_rel_num, edge_dim)
        # feat_dim=23
        dim=64
        self.down=nn.Linear(hidden_dim,dim)
        self.manifold_in = Lorentz(1.0,learnable=True)
        self.manifold_hidden = Lorentz(1.0,learnable=True)
        self.manifold_out = Lorentz(1.0,learnable=True)
        self.hgcn_layers1=hnn.LGCNConv(self.manifold_in, self.manifold_hidden, dim, dim, dropout=0.0, act=F.relu, use_bias=1, use_att=False)
        self.hgcn_layers2=hnn.LGCNConv(self.manifold_hidden, self.manifold_hidden, dim - 1, dim, dropout=0.0, act=F.relu, use_bias=1, use_att=False)
        self.up=nn.Linear(dim,hidden_dim)

    def forward(self, node_feats, adj, edge_types, node_mask=None):
        # edge_embeds = self.edge_embedding(edge_types)
        # for gat in self.gat_layers:
        node_feats=self.down(node_feats)
        temp=[]
        for i in range(len(node_feats)):
            x=node_feats[i,...]
            o = torch.zeros_like(x)
            x = torch.cat([o[:, 0:1], x], dim=1)
            x = self.manifold_in.proj(self.manifold_in.expmap0(self.manifold_in.proj_tan0(x)))
            x, adj_ = self.hgcn_layers1((x, adj[i,...]))
            y, adj_ = self.hgcn_layers2((x, adj_))
            y=self.manifold_in.logmap0(y)
            temp.append(y)
        node_feats=self.up(torch.stack(temp))
        return node_feats

class HyperbolicTextTreeGCN(nn.Module):
    def __init__(self, word_dim, edge_rel_num, edge_dim=32, hidden_dim=256, num_layers=2, c=1.0):
        super().__init__()
        # self.edge_embedding = EdgeEmbedding(edge_rel_num, edge_dim)
        # feat_dim=23
        dim=16
        self.down=nn.Linear(hidden_dim,dim)
        
        self.hgcn_layers = HyperGCNTraining(dim=dim,feat_dim=dim)
        self.up=nn.Linear(dim,hidden_dim)

    def forward(self, node_feats, adj, edge_types, node_mask=None):
        # edge_embeds = self.edge_embedding(edge_types)
        # for gat in self.gat_layers:
        node_feats=self.down(node_feats)
        temp=[]
        for i in range(len(node_feats)):
            out_feats = self.hgcn_layers(node_feats[i,...], adj[i,...])
            temp.append(out_feats)
        node_feats=self.up(torch.stack(temp))
        return node_feats
# ===================== 主模型 =====================
class BodyPartEmbedding(nn.Module):

    def __init__(self, embed_dim=128):

        super().__init__()

        self.root_proj = nn.Linear(7, embed_dim)
        self.rleg_proj = nn.Linear(50, embed_dim)
        self.lleg_proj = nn.Linear(50, embed_dim)
        self.backbone_proj = nn.Linear(60, embed_dim)
        self.rarm_proj = nn.Linear(60, embed_dim)
        self.larm_proj = nn.Linear(60, embed_dim)

    def forward(self, x,mode='t2m'):

        Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm = whole2parts(x, mode=mode)

        Root = self.root_proj(Root)
        R_Leg = self.rleg_proj(R_Leg)
        L_Leg = self.lleg_proj(L_Leg)
        Backbone = self.backbone_proj(Backbone)
        R_Arm = self.rarm_proj(R_Arm)
        L_Arm = self.larm_proj(L_Arm)

        out = torch.cat(
            [Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm],
            dim=-1
        )

        return out
class Parts2WholeEmbedding(nn.Module):

    def __init__(self, embed_dim=128):

        super().__init__()

        self.root_proj = nn.Linear(embed_dim, 7)
        self.rleg_proj = nn.Linear(embed_dim, 50)
        self.lleg_proj = nn.Linear(embed_dim, 50)
        self.backbone_proj = nn.Linear(embed_dim, 60)
        self.rarm_proj = nn.Linear(embed_dim, 60)
        self.larm_proj = nn.Linear(embed_dim, 60)

    def forward(self, parts_embed):
        parts_embed=parts_embed
        # print(parts_embed.shape)
        # print(self.root_proj)
        Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm = torch.chunk(parts_embed, 6, dim=-1)

        Root = self.root_proj(Root)
        R_Leg = self.rleg_proj(R_Leg)
        L_Leg = self.lleg_proj(L_Leg)
        Backbone = self.backbone_proj(Backbone)
        R_Arm = self.rarm_proj(R_Arm)
        L_Arm = self.larm_proj(L_Arm)
        whole=parts2whole([Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm])
        # whole = torch.cat(
        #     [Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm],
        #     dim=-1
        # )
        whole=whole
        return whole

class BodyPartEmbeddingFine(nn.Module):
    def __init__(self, embed_dim=128):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 定义每个 part 的输入维度 (基于 whole2parts_fine 的切片)
        # Root(7), Backbone(48), Head(24), R_LU(36), R_LL(24+2), L_LU(36), L_LL(24+2), R_AU(48), R_AL(24), L_AU(60), L_AL(24)
        # 注意：L_AU 包含 5 个关节 (9,13,16,18,20)，所以是 5*12=60
        self.projs = nn.ModuleDict({
            'root':     nn.Linear(7,  embed_dim),
            'backbone': nn.Linear(48, embed_dim),
            'head':     nn.Linear(24, embed_dim),
            'r_lu':     nn.Linear(36, embed_dim),
            'r_ll':     nn.Linear(26, embed_dim), # 24 + 2 contact
            'l_lu':     nn.Linear(36, embed_dim),
            'l_ll':     nn.Linear(26, embed_dim), # 24 + 2 contact
            'r_au':     nn.Linear(48, embed_dim),
            'r_al':     nn.Linear(24, embed_dim),
            'l_au':     nn.Linear(60, embed_dim),
            'l_al':     nn.Linear(24, embed_dim)
        })

    def forward(self, x, mode='t2m'):
        # 1. 使用细粒度拆分函数
        parts = whole2parts_fine(x, mode=mode)
        # Root, B, H, R_LU, R_LL, L_LU, L_LL, R_AU, R_AL, L_AU, L_AL = parts
        
        # 2. 依次投影
        keys = ['root', 'backbone', 'head', 'r_lu', 'r_ll', 'l_lu', 'l_ll', 'r_au', 'r_al', 'l_au', 'l_al']
        embedded_parts = []
        for i, key in enumerate(keys):
            embedded_parts.append(self.projs[key](parts[i])) # (bs, nframes, embed_dim)

        # 3. 堆叠为图节点格式
        # 输出形状: (bs, nframes, 11, embed_dim)
        out = torch.stack(embedded_parts, dim=-2)
        return out

class Parts2WholeEmbeddingFine(nn.Module):
    def __init__(self, embed_dim=128):
        super().__init__()
        
        # 逆向投影
        self.projs = nn.ModuleDict({
            'root':     nn.Linear(embed_dim, 7),
            'backbone': nn.Linear(embed_dim, 48),
            'head':     nn.Linear(embed_dim, 24),
            'r_lu':     nn.Linear(embed_dim, 36),
            'r_ll':     nn.Linear(embed_dim, 26),
            'l_lu':     nn.Linear(embed_dim, 36),
            'l_ll':     nn.Linear(embed_dim, 26),
            'r_au':     nn.Linear(embed_dim, 48),
            'r_al':     nn.Linear(embed_dim, 24),
            'l_au':     nn.Linear(embed_dim, 60),
            'l_al':     nn.Linear(embed_dim, 24)
        })

    def forward(self, parts_embed):
        """
        parts_embed: (bs, nframes, 11, embed_dim) 或经过 GCN 后的格式
        """
        # 1. 拆分节点
        # 注意：这里用 unbind 比 chunk 更安全，对应 stack
        embedded_list = torch.unbind(parts_embed, dim=-2)
        
        keys = ['root', 'backbone', 'head', 'r_lu', 'r_ll', 'l_lu', 'l_ll', 'r_au', 'r_al', 'l_au', 'l_al']
        
        # 2. 逆向投影
        decoded_parts = []
        for i, key in enumerate(keys):
            decoded_parts.append(self.projs[key](embedded_list[i]))
            
        # 3. 使用整合函数还原为 263 维
        whole = parts2whole_fine(decoded_parts)
        
        return whole # (bs, nframes, 263)

class T2MUnet(nn.Module):
    def __init__(self, opt=None, input_feats=256, base_dim=128, dim_mults=(1, 2, 2, 2),
                 dims=None, adagn=True, zero=True, dropout=0.1, no_eff=False,
                 time_dim=512, latent_dim=256, cond_mask_prob=0.1, clip_dim=512,
                 clip_version='ViT-B/32', text_latent_dim=256, text_ff_size=2048,
                 text_num_heads=4, activation="gelu", num_text_layers=4):
        super().__init__()
        self.opt=opt
        self.input_feats = input_feats
        self.dim_mults = dim_mults
        self.base_dim = base_dim
        self.latent_dim = latent_dim
        self.cond_mask_prob = cond_mask_prob

        self.bodychoice = getattr(opt, "bodychoice", "FinePart")
        # 动态配置输入输出投影与UNet通道数
        if self.bodychoice == "Whole":
            self.body_encoder = nn.Linear(input_feats, self.base_dim)
            self.body_decoder = nn.Linear(self.base_dim, input_feats)
        elif self.bodychoice == "BodyPart":
            self.body_encoder=BodyPartEmbedding(self.base_dim//6)
            self.body_decoder=Parts2WholeEmbedding(self.base_dim//6)
        elif self.bodychoice == "FinePart":
            self.body_encoder = BodyPartEmbeddingFine(self.base_dim//11)
            self.body_decoder = Parts2WholeEmbeddingFine(self.base_dim//11)
        else:
            raise NotImplementedError(f"bodychoice {self.bodychoice} not implemented")

        print(f'The T2M Unet mask the text prompt by {self.cond_mask_prob} prob. in training')
        self.textschoice=self.opt.textschoice
        self.hyperchoice=self.opt.hyperchoice

        # self.word_embed_text = nn.Linear(clip_dim, text_latent_dim)
        self.clip_version = clip_version
        self.clip_model = self.load_and_freeze_clip(clip_version)
        if self.textschoice=="EN_ZN":
            # 默认使用 ViT-B-16，因为其性能与英文 ViT-B 匹配
            self.zh_clip_model, _ = cn_clip.load_from_name("ViT-B-16", device="cpu",download_root="CN_CLIP")
            for p in self.zh_clip_model.parameters():
                p.requires_grad = False
            self.zh_dim = 768  # CN-CLIP ViT-B-16 的 BERT 隐层维度
        else:
            self.zh_clip_model = None
            self.zh_dim = 512
        # 维度对齐层
        self.en_proj = nn.Linear(clip_dim, text_latent_dim)
        self.embed_text = nn.Linear(clip_dim, text_latent_dim) # 融合后的处理
        if self.textschoice=="EN_ZN":
            self.zh_proj = nn.Linear(self.zh_dim, text_latent_dim)
            if self.hyperchoice=="Ball":
                self.hyp_fusion = HyperbolicBilingualFusion(dim=text_latent_dim, c=1.0)
            elif self.hyperchoice=="Lorentz":
                self.hyp_fusion = LorentzBilingualFusion(dim=text_latent_dim, c=1.0)
        textTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=text_latent_dim,
            nhead=text_num_heads,
            dim_feedforward=text_ff_size,
            dropout=dropout,
            activation=activation)
        self.textTransEncoder = nn.TransformerEncoder(
            textTransEncoderLayer,
            num_layers=num_text_layers)
        self.text_ln = nn.LayerNorm(text_latent_dim)

        self.unet = CondUnet1D(
            input_dim=self.input_feats,
            cond_dim=text_latent_dim,
            dim=self.base_dim,
            dim_mults=self.dim_mults,
            adagn=adagn,
            zero=zero,
            dropout=dropout,
            no_eff=no_eff,
            dims=dims,
            time_dim=time_dim
        )
        # self.beta=nn.Parameter(torch.ones(1))
        self.fusion_way=[None,"Res","Res_Beta_Before","Res_Beta_After","Hyperbolic"][1]
        if opt.TextEncodeWay=="HGAT":
            # 延迟加载的组件
            self._tree = None
            self._bpe_tokenizer = None
            self.tree_dep_types = None
            
            # 文本缓存
            self.text_cache = {}
            
            # HGAT模型初始化(需要知道edge_rel_num)
            temp_tree = DependencyTreeBuilder()
            temp_tree._ensure_nlp_loaded()
            edge_rel_num = len(temp_tree.dep_types)
            self.tree_dep_types = temp_tree.dep_types
            
            self.HGAT_model = HyperbolicTextTreeGAT(
                word_dim=clip_dim,
                edge_rel_num=edge_rel_num,
                edge_dim=clip_dim,
                hidden_dim=clip_dim,
                num_layers=2,
                c=1.0
            )
        elif opt.TextEncodeWay=="HGCN":
            # 延迟加载的组件
            self._tree = None
            self._bpe_tokenizer = None
            self.tree_dep_types = None
            
            # 文本缓存
            self.text_cache = {}
            
            # HGAT模型初始化(需要知道edge_rel_num)
            temp_tree = DependencyTreeBuilder()
            temp_tree._ensure_nlp_loaded()
            edge_rel_num = len(temp_tree.dep_types)
            self.tree_dep_types = temp_tree.dep_types
            
            self.HGAT_model = HyperbolicTextTreeGCN(
                word_dim=clip_dim,
                edge_rel_num=edge_rel_num,
                edge_dim=clip_dim,
                hidden_dim=clip_dim,
                num_layers=2,
                c=1.0
            )
        elif opt.TextEncodeWay=="HNNHGCN":
            # 延迟加载的组件HNNLGCN
            self._tree = None
            self._bpe_tokenizer = None
            self.tree_dep_types = None
            
            # 文本缓存
            self.text_cache = {}
            
            # HGAT模型初始化(需要知道edge_rel_num)
            temp_tree = DependencyTreeBuilder()
            temp_tree._ensure_nlp_loaded()
            edge_rel_num = len(temp_tree.dep_types)
            self.tree_dep_types = temp_tree.dep_types
            
            self.HGAT_model = HyperbolicTextTreeHNNGCN(
                word_dim=clip_dim,
                edge_rel_num=edge_rel_num,
                edge_dim=clip_dim,
                hidden_dim=clip_dim,
                num_layers=2,
                c=1.0
            )
        elif opt.TextEncodeWay=="HNNLGCN":
            # 延迟加载的组件HNNLGCN
            self._tree = None
            self._bpe_tokenizer = None
            self.tree_dep_types = None
            
            # 文本缓存
            self.text_cache = {}
            
            # HGAT模型初始化(需要知道edge_rel_num)
            temp_tree = DependencyTreeBuilder()
            temp_tree._ensure_nlp_loaded()
            edge_rel_num = len(temp_tree.dep_types)
            self.tree_dep_types = temp_tree.dep_types
            
            self.HGAT_model = HyperbolicTextTreeHNNLGCN(
                word_dim=clip_dim,
                edge_rel_num=edge_rel_num,
                edge_dim=clip_dim,
                hidden_dim=clip_dim,
                num_layers=2,
                c=1.0
            )
        elif opt.TextEncodeWay=="GAT":
            self.HGAT_model=SequentialTextProcessor(hidden_dim=clip_dim,output_dim=clip_dim,clip_model=self.clip_model,device=self.opt.device)

    @property
    def tree(self):
        """延迟加载DependencyTreeBuilder"""
        if self._tree is None:
            self._tree = DependencyTreeBuilder(self.tree_dep_types)
        return self._tree

    @property
    def bpe_tokenizer(self):
        """延迟加载tokenizer"""
        if self._bpe_tokenizer is None:
            self._bpe_tokenizer = _Tokenizer()
        return self._bpe_tokenizer

    def parse_and_cache_text(self, texts):
        """解析文本并缓存,避免重复解析"""
        results = []
        uncached_texts = []
        uncached_indices = []
        
        for idx, text in enumerate(texts):
            if text in self.text_cache:
                results.append(self.text_cache[text])
            else:
                results.append(None)
                uncached_texts.append(text)
                uncached_indices.append(idx)
        
        # 批量解析未缓存的文本
        if uncached_texts:
            all_words, all_adj, all_edge_types = self.tree.parse(uncached_texts)
            for i, idx in enumerate(uncached_indices):
                cached_result = {
                    'words': all_words[i],
                    'adj': all_adj[i],
                    'edge_types': all_edge_types[i]
                }
                self.text_cache[uncached_texts[i]] = cached_result
                results[idx] = cached_result
        
        return results

    def clip_encode(self, all_words, text_features):
        """批量编码"""
        features = []
        align_maps = []
        
        for idx, words in enumerate(all_words):
            text_feature = text_features[idx]
            text = ' '.join(words)
            
            clip_tokens = self.bpe_tokenizer.encode(text)
            clip_subwords = [self.bpe_tokenizer.decode([t]) for t in clip_tokens]

            align_map = []
            sub_idx = 0
            for w in words:
                w_norm = w.lower()
                accum = ""
                start = sub_idx
                while sub_idx < len(clip_subwords) and len(accum) < len(w_norm):
                    accum += clip_subwords[sub_idx].replace(" ", "").replace("Ġ", "").lower()
                    sub_idx += 1
                align_map.append((start, sub_idx))
            
            word_feature = []
            for (start, end) in align_map:
                if end > start and 1 + end <= text_feature.shape[0]:
                    avg_feat = text_feature[1 + start:1 + end, :].mean(dim=0)
                elif 1 + start < text_feature.shape[0]:
                    avg_feat = text_feature[1 + start, :]
                else:
                    avg_feat = text_feature[1, :]
                word_feature.append(avg_feat)
            
            word_feature = torch.stack(word_feature)
            features.append(word_feature)
            align_maps.append(align_map)
        
        return features, align_maps

    def HGAT(self, texts, device):
        """优化的批量HGAT处理"""
        # 1. 从缓存获取或解析文本
        cached_results = self.parse_and_cache_text(texts)
        
        all_words = [r['words'] for r in cached_results]
        all_adj = [r['adj'] for r in cached_results]
        all_edge_types = [r['edge_types'] for r in cached_results]
        
        # 2. 批量CLIP embedding
        with torch.no_grad():
            text_tokens = clip.tokenize(texts, truncate=True).to(device)
            text_features = self.clip_model.token_embedding(text_tokens).type(
                self.clip_model.dtype)
        
        # 3. 批量对齐
        all_word_feats, align_maps = self.clip_encode(all_words, text_features)
        
        # 4. Padding
        max_words = max(f.shape[0] for f in all_word_feats)
        max_nodes = max(adj.shape[0] for adj in all_adj)
        B = len(texts)
        D = all_word_feats[0].shape[1]
        
        padded_feats = torch.zeros(B, max_words, D, device=device, dtype=text_features.dtype)
        padded_adj = torch.zeros(B, max_nodes, max_nodes, device=device, dtype=torch.float32)
        padded_edge_types = torch.zeros(B, max_nodes, max_nodes, device=device, dtype=torch.long)
        node_masks = torch.zeros(B, max_words, device=device, dtype=torch.bool)
        
        for i in range(B):
            N_words = all_word_feats[i].shape[0]
            N_nodes = all_adj[i].shape[0]
            padded_feats[i, :N_words] = all_word_feats[i]
            padded_adj[i, :N_nodes, :N_nodes] = torch.from_numpy(all_adj[i])
            padded_edge_types[i, :N_nodes, :N_nodes] = torch.from_numpy(all_edge_types[i])
            node_masks[i, :N_words] = True
        
        # 5. 批量GAT处理
        out_feats = self.HGAT_model(
            padded_feats,
            padded_adj,
            padded_edge_types,
            node_masks
        )
        
        # 6. 映射回CLIP token空间
        new_clip_features = text_features.clone()
        for i in range(B):
            for idx, (start, end) in enumerate(align_maps[i]):
                if idx < out_feats.shape[1]:
                    feat = out_feats[i, idx]
                    for t in range(start, end):
                        if 1 + t < new_clip_features.shape[1]:
                            new_clip_features[i, 1 + t] = feat
        
        return new_clip_features

    def HGCN(self, texts, device):
        """优化的批量HGAT处理"""
        # 1. 从缓存获取或解析文本
        cached_results = self.parse_and_cache_text(texts)
        
        all_words = [r['words'] for r in cached_results]
        all_adj = [r['adj'] for r in cached_results]
        all_edge_types = [r['edge_types'] for r in cached_results]
        
        # 2. 批量CLIP embedding
        with torch.no_grad():
            text_tokens = clip.tokenize(texts, truncate=True).to(device)
            text_features = self.clip_model.token_embedding(text_tokens).type(
                self.clip_model.dtype)
        
        # 3. 批量对齐
        all_word_feats, align_maps = self.clip_encode(all_words, text_features)
        
        # 4. Padding
        max_words = max(f.shape[0] for f in all_word_feats)
        max_nodes = max(adj.shape[0] for adj in all_adj)
        B = len(texts)
        D = all_word_feats[0].shape[1]
        
        padded_feats = torch.zeros(B, max_words, D, device=device, dtype=text_features.dtype)
        padded_adj = torch.zeros(B, max_nodes, max_nodes, device=device, dtype=torch.float32)
        padded_edge_types = torch.zeros(B, max_nodes, max_nodes, device=device, dtype=torch.long)
        node_masks = torch.zeros(B, max_words, device=device, dtype=torch.bool)
        
        for i in range(B):
            N_words = all_word_feats[i].shape[0]
            N_nodes = all_adj[i].shape[0]
            padded_feats[i, :N_words] = all_word_feats[i]
            padded_adj[i, :N_nodes, :N_nodes] = torch.from_numpy(all_adj[i])
            padded_edge_types[i, :N_nodes, :N_nodes] = torch.from_numpy(all_edge_types[i])
            node_masks[i, :N_words] = True
        
        # 5. 批量GAT处理
        out_feats = self.HGAT_model(
            padded_feats,
            padded_adj,
            padded_edge_types,
            node_masks
        )
        
        # 6. 映射回CLIP token空间
        new_clip_features = text_features.clone()
        for i in range(B):
            for idx, (start, end) in enumerate(align_maps[i]):
                if idx < out_feats.shape[1]:
                    feat = out_feats[i, idx]
                    for t in range(start, end):
                        if 1 + t < new_clip_features.shape[1]:
                            new_clip_features[i, 1 + t] = feat
        
        return new_clip_features

    def encode_text(self, raw_text, device):
            text_out=None
            if self.opt.TextEncodeWay=="HGAT":
                x = self.HGAT(raw_text, device)
            elif self.opt.TextEncodeWay=="HGCN" or self.opt.TextEncodeWay=="HNNHGCN" or self.opt.TextEncodeWay=="HNNLGCN":
                x = self.HGCN(raw_text, device)      
            elif self.opt.TextEncodeWay=="GAT":
                # x = self.HGAT_model.process_batch(raw_text).to(device)
                # text_tokens = clip.tokenize(raw_text, truncate=True).to(device)
                # text_out=self.clip_model.encode_text(text_tokens).unsqueeze(1)
                # text_out = self.embed_text(text_out)   
                """
                李成建修改：2025-11-11，新的全局特征
                """
                x,_ = self.HGAT_model.process_batch(raw_text)
                # text_tokens = clip.tokenize(raw_text, truncate=True).to(device)
                # text_out=self.clip_model.encode_text(text_tokens).unsqueeze(1)
                with torch.no_grad():
                    text_tokens = clip.tokenize(raw_text, truncate=True).to(device)
                    clip_x = self.clip_model.token_embedding(text_tokens).type(
                        self.clip_model.dtype)
                    text_out=self.clip_model.encode_text(text_tokens).unsqueeze(1)
                    # text_out = self.embed_text(text_out)
                # print(x.shape,clip_x.shape)
                if self.fusion_way==None:
                    x=x
                elif self.fusion_way=="Res":
                    x+=clip_x
                elif self.fusion_way=="Res_Beta_Before":
                    x=self.beta*x+(1-self.beta)*clip_x# before
                elif self.fusion_way=="Res_Beta_After":
                    x=(1-self.beta)*x+self.beta*clip_x#after
                # self.fusion_way=[None,"Res","Res_Beta_Before","Res_Beta_After"][1]
                text_out = self.embed_text(text_out)   

            else:
                with torch.no_grad():
                    text_tokens = clip.tokenize(raw_text, truncate=True).to(device)
                    x = self.clip_model.token_embedding(text_tokens).type(
                        self.clip_model.dtype)
                    text_out=self.clip_model.encode_text(text_tokens).unsqueeze(1)
                    text_out = self.embed_text(text_out)
            with torch.no_grad():

                x = x + self.clip_model.positional_embedding.type(self.clip_model.dtype)
                x = x.permute(1, 0, 2)  # NLD -> LND
                x = self.clip_model.transformer(x)
                x = self.clip_model.ln_final(x).type(self.clip_model.dtype)

            x = self.embed_text(x)
            x = self.textTransEncoder(x)
            x = self.text_ln(x)
            word_out = x.permute(1, 0, 2)  # T, B, D -> B, T, D

            return word_out,text_out
    def encode_text_en_zn(self, text_en, text_zh, device):
            """
            双语编码与双曲融合的核心实现
            """
            # --- 1. 提取英文特征 (OpenAI CLIP) ---
            en_tokens = clip.tokenize(text_en, truncate=True).to(device)
            with torch.no_grad():
                en_raw = self.clip_model.token_embedding(en_tokens).type(self.clip_model.dtype)
                en_raw = en_raw + self.clip_model.positional_embedding.type(self.clip_model.dtype)
                en_raw = en_raw.permute(1, 0, 2)
                en_raw = self.clip_model.transformer(en_raw)
                en_word_feats = self.clip_model.ln_final(en_raw).permute(1, 0, 2).float()
                # 全局特征用于 text_out
                en_global = self.clip_model.encode_text(en_tokens).unsqueeze(1).float()

            # --- 2. 提取中文特征 (CN-CLIP) ---
            if self.zh_clip_model is not None:
                zh_tokens = cn_clip.tokenize(text_zh).to(device)
                with torch.no_grad():
                    # 访问 CN-CLIP 的 BERT 模块提取词级 Hidden States
                    zh_word_feats = self.zh_clip_model.bert(zh_tokens)[0].float()
                    zh_global = self.zh_clip_model.encode_text(zh_tokens).unsqueeze(1).float()
            else:
                # 回退方案：如果没有安装 cn-clip
                zh_word_feats = en_word_feats
                zh_global = en_global

            # --- 3. 维度投影与双曲融合 (HBF) ---
            en_mapped = self.en_proj(en_word_feats)
            zh_mapped = self.zh_proj(zh_word_feats)
            
            # 利用 HyperbolicBilingualFusion 进行信息互补混合
            word_out = self.hyp_fusion(en_mapped, zh_mapped)

            # --- 4. 后处理 ---
            # 融合后的特征通过 Transformer 进一步提取时序信息
            word_out = word_out.permute(1, 0, 2) # B, L, D -> L, B, D
            word_out = self.textTransEncoder(word_out)
            word_out = self.text_ln(word_out)
            word_out = word_out.permute(1, 0, 2) # L, B, D -> B, L, D

            # 全局特征融合 (简单欧氏融合或拼接)
            text_out = en_global+zh_global
            text_out = self.embed_text(text_out)

            return word_out, text_out

    def load_and_freeze_clip(self, clip_version):
        clip_model, _ = clip.load(clip_version, device='cpu', jit=False)
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        return clip_model

    def mask_cond(self, bs, force_mask=False):
        if force_mask:
            cond_indices = torch.empty(0, dtype=torch.long)
        elif self.training and self.cond_mask_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs) * self.cond_mask_prob)
            mask = (1. - mask)
            cond_indices = torch.nonzero(mask).squeeze(-1)
        else:
            cond_indices = torch.arange(bs)
        return cond_indices

    def forward(self, x, timesteps, text=None, uncond=False, enc_text=None):
        B, T, _ = x.shape

        # x=self.bodypart(x)
        # x = x.transpose(1, 2)
        if self.bodychoice == "Whole":
            x_latent = self.body_encoder(x) # (B, T, base_dim)
            x = x_latent.transpose(1, 2) # (B, base_dim, T)
            
        elif self.bodychoice == "BodyPart":
            # 假设返回 cat 后的结果 (B, T, part_dim * 6)
            x_latent = self.body_encoder(x)
            x = x_latent.transpose(1, 2)
            
        elif self.bodychoice == "FinePart":
            # 返回 stack 结果 (B, T, 11, base_dim)
            x_nodes = self.body_encoder(x)
            # 平摊 Part 维度以进入 1D Conv UNet
            x = rearrange(x_nodes, 'b t p d -> b (p d) t')

        if enc_text is None:
            if self.fusion_way=="Hyperbolic":
                word_out,text_out = self.encode_text_en_zn(text["en"],text["zh"], x.device)
            else:
                word_out,text_out = self.encode_text(text, x.device)

        cond_indices = self.mask_cond(x.shape[0], force_mask=uncond)

        PADDING_NEEEDED = (16 - (T % 16)) % 16
        padding = (0, PADDING_NEEEDED)
        x = F.pad(x, padding, value=0)

        x = self.unet(x, t=timesteps, cond=(word_out,text_out), cond_indices=cond_indices)
        sample=x
        # x=self.partbody(x)
        # x = x[:, :, :T].transpose(1, 2)
        #--- D. 解码阶段 (Latent -> Motion) ---
        if self.bodychoice == "Whole":
            sample = sample[:, :, :T].transpose(1, 2) # (B, T, base_dim)
            out = self.body_decoder(sample)
            
        elif self.bodychoice == "BodyPart":
            sample = sample[:, :, :T].transpose(1, 2)
            # print(sample.shape)
            # 内部执行 chunk 和 parts2whole
            out = self.body_decoder(sample)
            
        elif self.bodychoice == "FinePart":
            # 还原为 stack 格式进入 fine-grained decoder
            sample_nodes = rearrange(sample[:, :, :T], 'b (p d) t -> b t p d', p=11)
            out = self.body_decoder(sample_nodes)
        return out

    def forward_with_cfg(self, x, timesteps, text=None, enc_text=None, cfg_scale=2.5):
        B, T, _ = x.shape
        if self.bodychoice == "Whole":
            x_latent = self.body_encoder(x) # (B, T, base_dim)
            x = x_latent.transpose(1, 2) # (B, base_dim, T)
            
        elif self.bodychoice == "BodyPart":
            # 假设返回 cat 后的结果 (B, T, part_dim * 6)
            x_latent = self.body_encoder(x)
            x = x_latent.transpose(1, 2)
            
        elif self.bodychoice == "FinePart":
            # 返回 stack 结果 (B, T, 11, base_dim)
            x_nodes = self.body_encoder(x)
            # 平摊 Part 维度以进入 1D Conv UNet
            x = rearrange(x_nodes, 'b t p d -> b (p d) t')
        if enc_text is None:
            if self.fusion_way=="Hyperbolic":
                word_out,text_out = self.encode_text_en_zn(text["en"],text["zh"], x.device)
            else:
                word_out,text_out = self.encode_text(text, x.device)

        cond_indices = self.mask_cond(B)

        PADDING_NEEEDED = (16 - (T % 16)) % 16
        padding = (0, PADDING_NEEEDED)
        x = F.pad(x, padding, value=0)

        combined_x = torch.cat([x, x], dim=0)
        combined_t = torch.cat([timesteps, timesteps], dim=0)
        out = self.unet(x=combined_x, t=combined_t, cond=enc_text, cond_indices=cond_indices)
        sample=out
        # x=self.partbody(x)
        # x = x[:, :, :T].transpose(1, 2)
        #--- D. 解码阶段 (Latent -> Motion) ---
        if self.bodychoice == "Whole":
            sample = sample[:, :, :T].transpose(1, 2) # (B, T, base_dim)
            out = self.body_decoder(sample)
            
        elif self.bodychoice == "BodyPart":
            sample = sample[:, :, :T].transpose(1, 2)
            # 内部执行 chunk 和 parts2whole
            out = self.body_decoder(sample)
            
        elif self.bodychoice == "FinePart":
            # 还原为 stack 格式进入 fine-grained decoder
            sample_nodes = rearrange(sample[:, :, :T], 'b (p d) t -> b t p d', p=11)
            out = self.body_decoder(sample_nodes)


        # out=self.partbody(out)
        # out = out[:, :, :T].transpose(1, 2)

        out_cond, out_uncond = torch.split(out, len(out) // 2, dim=0)
        return out_uncond + (cfg_scale * (out_cond - out_uncond))


# ===================== 训练脚本示例 =====================

if __name__ == "__main__":
    # 单GPU测试
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    n_feats = 256
    text_latent_dim = 256
    dim_mults = [2, 2, 2, 2]
    base_dim = 256
    
    model = T2MUnet(
        input_feats=n_feats,
        text_latent_dim=text_latent_dim,
        base_dim=base_dim,
        dim_mults=dim_mults,
        adagn=True,
        zero=True,
        dropout=0.1,
        no_eff=False,
        cond_mask_prob=0.1
    )

    model = model.to(device)
    dtype = torch.float32
    bs = 2
    x = torch.rand((bs, 196, 263), dtype=dtype).to(device)
    timesteps = torch.randint(low=0, high=1000, size=(bs,)).to(device)
    y = ['A man jumps to his left.', 'A woman walks forward.']

    print("Testing forward pass...")
    out = model(x, timesteps, text=y)
    print(f"Output shape: {out.shape}")
    
    model.eval()
    print("Testing forward with CFG...")
    # out = model.forward_with_cfg(x, timesteps, text=y)
    # print(f"CFG output shape: {out.shape}")
    
    # print("\nModel successfully initialized and tested!")