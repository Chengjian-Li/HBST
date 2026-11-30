import spacy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv,GCNConv
from torch_geometric.utils import dense_to_sparse
from torch_geometric.utils import to_dense_adj
import clip
from typing import List, Dict, Any
import os
import models.hypercore as hp

# 环境配置
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"

# 导入HyperCore相关模块（根据实际路径调整）
import models.hypercore.nn as hnn
from models.hypercore.manifolds import Lorentz
from models.hypercore.manifolds import PoincareBall
# from models.hypercore.nn.attention.lorentz_former_conv import LorentzMultiheadAttention,LorentzCrossModalMultiheadAttention

class CLIPFeatureRestorer(nn.Module):
    def __init__(self, clip_model, graph_output_dim=64, clip_feature_dim=512, clip_max_len=77, device=None):
        super().__init__()
        self.clip_max_len = clip_max_len
        self.clip_feature_dim = clip_feature_dim
        self.clip_model = clip_model.to(device)
        self.device = device if device is not None else torch.device("cpu")
        
        self.start_token_feat, self.end_token_feat, self.pad_token_feat = self._get_special_token_features()
        self._validate_special_tokens()
        
        self.dim_proj = nn.Linear(graph_output_dim, clip_feature_dim).to(self.device)

    def _get_special_token_features(self):
        special_ids = torch.tensor([[49406], [49407], [0]], device=self.device, dtype=torch.long)
        with torch.no_grad():
            token_emb = self.clip_model.token_embedding(special_ids)
        return token_emb[0].squeeze(), token_emb[1].squeeze(), token_emb[2].squeeze()

    def _validate_special_tokens(self):
        assert self.start_token_feat.shape == (self.clip_feature_dim,), f"start_token维度错误！预期({self.clip_feature_dim},)，实际{self.start_token_feat.shape}"
        assert self.end_token_feat.shape == (self.clip_feature_dim,), f"end_token维度错误！预期({self.clip_feature_dim},)，实际{self.end_token_feat.shape}"
        assert self.pad_token_feat.shape == (self.clip_feature_dim,), f"pad_token维度错误！预期({self.clip_feature_dim},)，实际{self.pad_token_feat.shape}"

    def forward(self, final_features: List[torch.Tensor], token_counts: List[int]) -> torch.Tensor:
        batch_size = len(final_features)
        result = torch.zeros(batch_size, self.clip_max_len, self.clip_feature_dim, device=self.device)
        """
        李成建修改：2025-11-11，添加全局结果
        """
        global_result = torch.zeros(batch_size, 1, self.clip_feature_dim, device=self.device)
        result[:, 0] = self.start_token_feat
        
        for i in range(batch_size):
            feat = final_features[i].to(self.device)
            """
            李成建修改：2025-11-11，
            """
            global_feat=final_features[i].mean(dim=0).unsqueeze(0).to(self.device)
            global_result[i,...]=global_feat
            
            token_count = token_counts[i]
            
            if token_count == 0:
                result[i, -1] = self.end_token_feat
                result[i, 1:-1] = self.pad_token_feat
                continue
            
            feat_512 = self.dim_proj(feat)
            assert feat_512.shape[1] == self.clip_feature_dim, f"投影后特征维度错误！预期{self.clip_feature_dim}，实际{feat_512.shape[1]}"
            
            effective_len = min(token_count, self.clip_max_len - 2)
            result[i, 1:1+effective_len] = feat_512[:effective_len]
            end_pos = 1 + effective_len
            result[i, end_pos] = self.end_token_feat
            if end_pos + 1 < self.clip_max_len:
                result[i, end_pos+1:] = self.pad_token_feat
        """
        李成建修改：2025-11-11，修改全局输出
        """
        return result,global_result


class SequentialDependencyParser:
    def __init__(self):
        self.nlp = spacy.load(
            "en_core_web_sm",
            disable=["ner", "textcat", "lemmatizer", "attribute_ruler"]
        )
        self.nlp.max_length = 1000000
        self.batch_size = 64
        
        self.dep_types = list(self.nlp.get_pipe("parser").labels)
        self.dep_to_idx = {dep: i for i, dep in enumerate(self.dep_types)}
        self.num_dep_types = len(self.dep_types)

    def preprocess_text(self, text: str) -> str:
        text = " ".join(text.strip().split())
        max_words = 100  # 限制最大词数，避免图过大
        words = text.split()
        if len(words) > max_words:
            text = " ".join(words[:max_words])
        if not text.strip() or all(char in [".", ",", "!", "?", ";", ":"] for char in text.strip()):
            return ""
        return text

    def parse_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        processed_texts = [self.preprocess_text(text) for text in texts]
        
        docs = self.nlp.pipe(
            processed_texts,
            batch_size=self.batch_size,
            n_process=4
        )
        
        results = []
        for doc in docs:
            tokens = [token.text for token in doc]
            num_nodes = len(tokens)
            
            if num_nodes == 0:
                results.append({
                    "tokens": [],
                    "adj_matrix": np.array([[]]),
                    "edge_relations": [],
                    "num_nodes": 0
                })
                continue
            
            edge_relations = []
            for i, token in enumerate(doc):
                head_idx = token.head.i
                if i != head_idx:  # 排除自环边
                    edge_relations.append((i, head_idx, token.dep_))
                    edge_relations.append((head_idx, i, token.dep_))  # 无向图，添加反向边
            
            results.append({
                "tokens": tokens,
                "adj_matrix": np.array([[]]),
                "edge_relations": edge_relations,
                "num_nodes": num_nodes
            })
        
        return results


class OptimizedFeatureExtractor:
    def __init__(self, clip_model, device):
        self.clip_model = clip_model.to(device)
        self.device = device if device is not None else torch.device("cpu")
        self.clip_model.eval()  # 特征提取时固定CLIP模型

    def extract_node_features(self, batch_tokens: List[List[str]]) -> List[torch.Tensor]:
        node_features = []
        for tokens in batch_tokens:
            if not tokens:
                node_features.append(torch.empty((0, 512), device=self.device))
                continue
            
            text_str = " ".join(tokens)
            text_tokens = clip.tokenize(text_str, truncate=True).to(self.device)
            
            with torch.no_grad():
                token_emb = self.clip_model.token_embedding(text_tokens)
            
            # 过滤CLIP特殊token（<start>、<end>、<pad>）
            valid_mask = (text_tokens != 0) & (text_tokens != 49406) & (text_tokens != 49407)
            valid_feat = token_emb[valid_mask].reshape(-1, 512)

            # valid_feat = F.normalize(valid_feat, dim=1)  # L2归一化

            # 确保特征维度与节点数匹配（截断或补零）
            if valid_feat.shape[0] > len(tokens):
                valid_feat = valid_feat[:len(tokens)]
            elif valid_feat.shape[0] < len(tokens):
                pad_feat = torch.zeros(len(tokens) - valid_feat.shape[0], 512, device=self.device)
                valid_feat = torch.cat([valid_feat, pad_feat], dim=0)
            
            assert valid_feat.shape == (len(tokens), 512), f"节点特征维度错误！预期({len(tokens)},512)，实际{valid_feat.shape}"
            node_features.append(valid_feat)
        
        return node_features

    def extract_edge_features(self, batch_edges: List[List[tuple]], dep_to_idx: Dict[str, int],
                             edge_embedding: nn.Embedding, adaptive_weights: torch.Tensor) -> List[torch.Tensor]:
        edge_features = []
        edge_embedding = edge_embedding.to(self.device)
        adaptive_weights = adaptive_weights.to(self.device)
        edge_dim = edge_embedding.embedding_dim
        
        for edges in batch_edges:
            if not edges:
                edge_features.append(torch.empty((0, edge_dim), device=self.device))
                continue
            
            # 映射依存关系到索引，未知关系用0填充
            dep_indices = [dep_to_idx.get(dep, 0) for _, _, dep in edges]
            dep_indices = torch.tensor(dep_indices, dtype=torch.long, device=self.device)
            
            # 计算加权边嵌入
            dep_embs = edge_embedding(dep_indices)
            weights = adaptive_weights[dep_indices].unsqueeze(1)
            weighted_embs = weights * dep_embs
            
            assert weighted_embs.shape == (len(edges), edge_dim), f"边特征维度错误！预期({len(edges)},{edge_dim})，实际{weighted_embs.shape}"
            edge_features.append(weighted_embs)
        
        return edge_features


class FastGAT(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, edge_dim: int,
                 num_layers: int = 3, device=None):
        super().__init__()
        self.num_layers = num_layers
        self.device = device if device is not None else torch.device("cpu")
        self.in_channels = in_channels
        self.edge_dim = edge_dim
        
        self.convs = nn.ModuleList()
        self.convs.append(
            GATConv(in_channels, hidden_channels, edge_dim=edge_dim,
                   heads=4, concat=True).to(self.device)
        )
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_channels * 4, hidden_channels, edge_dim=edge_dim,
                       heads=4, concat=True).to(self.device)
            )
        self.convs.append(
            GATConv(hidden_channels * 4, out_channels, edge_dim=edge_dim,
                   heads=1, concat=False).to(self.device)
        )
        
        self.activation = nn.LeakyReLU().to(self.device)

    def forward(self, batch: Batch) -> List[torch.Tensor]:
        x = batch.x.to(self.device)
        edge_index = batch.edge_index.to(self.device)
        edge_attr = batch.edge_attr.to(self.device) if batch.edge_attr is not None else None
        
        assert x.shape[1] == self.in_channels, f"GAT输入维度错误！预期{self.in_channels}，实际{x.shape[1]}"
        if edge_attr is not None:
            assert edge_attr.shape[1] == self.edge_dim, f"GAT边特征维度错误！预期{self.edge_dim}，实际{edge_attr.shape[1]}"
        
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index, edge_attr)
            if i < self.num_layers - 1:
                x = self.activation(x)
        
        # 按批次分割特征
        batch_features = []
        ptr = batch.ptr
        for i in range(len(ptr) - 1):
            start, end = ptr[i], ptr[i+1]
            batch_features.append(x[start:end])
        
        return batch_features

class FastGCN(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, edge_dim: int,
                 num_layers: int = 3, device=None):
        super().__init__()
        self.num_layers = num_layers
        self.device = device if device is not None else torch.device("cpu")
        self.in_channels = in_channels
        # 注意：GCNConv 原生不支持多维 edge_dim，这里虽然接收了参数但无法直接在 GCNConv 中使用多维特征
        self.edge_dim = edge_dim 
        
        self.convs = nn.ModuleList()
        
        # 第一层
        self.convs.append(
            GCNConv(in_channels, hidden_channels).to(self.device)
        )
        
        # 中间层
        for _ in range(num_layers - 2):
            # 修正点 1: 去掉 * 4。GCN 输出维度不随头数增加
            self.convs.append(
                GCNConv(hidden_channels, hidden_channels).to(self.device)
            )
            
        # 最后一层
        # 修正点 2: 去掉 * 4。输入维度应与上一层输出一致
        self.convs.append(
            GCNConv(hidden_channels, out_channels).to(self.device)
        )
        
        self.activation = nn.LeakyReLU().to(self.device)

    def forward(self, batch: Batch) -> List[torch.Tensor]:
        x = batch.x.to(self.device)
        edge_index = batch.edge_index.to(self.device)
        # GCNConv 通常只接受 1D 的 edge_weight。如果 edge_attr 是多维特征，不能直接传给 GCNConv
        # 这里将其设为 None，或者如果你确定它是 1D 权重，可以保留
        edge_attr = None 
        
        assert x.shape[1] == self.in_channels, f"输入维度错误！预期{self.in_channels}，实际{x.shape[1]}"
        
        for i in range(self.num_layers):
            # 修正点 3: GCNConv 的 forward 参数通常是 (x, edge_index, edge_weight=None)
            # 如果传入多维 edge_attr 会报错，所以这里只传 x 和 edge_index
            x = self.convs[i](x, edge_index)
            
            if i < self.num_layers - 1:
                x = self.activation(x)
        
        # 按批次分割特征
        batch_features = []
        if hasattr(batch, 'ptr'):
            ptr = batch.ptr
            for i in range(len(ptr) - 1):
                start, end = ptr[i], ptr[i+1]
                batch_features.append(x[start:end])
        else:
            # 如果没有 ptr (旧版 PyG)，使用 batch 索引拆分
            for i in range(batch.num_graphs):
                batch_features.append(x[batch.batch == i])
        
        return batch_features

class FastLGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, device=None):
        super().__init__()
        self.device = device or torch.device("cpu")

        # 定义流形
        self.manifold_in = Lorentz(1.0, learnable=False).to(self.device)
        self.manifold_hidden = Lorentz(1.0, learnable=False).to(self.device)
        self.manifold_out = Lorentz(1.0, learnable=True).to(self.device)

        # 定义两层LGCN
        self.conv1 = hnn.LGCNConv(
            self.manifold_in, self.manifold_hidden,
            in_feature=in_channels, out_features=hidden_channels,
            dropout=0.0, act=F.relu, use_bias=True, use_att=False
        ).to(self.device)

        self.conv2 = hnn.LGCNConv(
            self.manifold_hidden, self.manifold_out,
            in_feature=hidden_channels - 1, out_features=out_channels,
            dropout=0.0, act=F.relu, use_bias=True, use_att=False
        ).to(self.device)

    def forward(self, batch: Batch):
        x = batch.x.to(self.device)
        edge_index = batch.edge_index.to(self.device)
        adj = to_dense_adj(edge_index)[0].to_sparse()

        # === Euclidean → Lorentz ===
        time_dim = torch.zeros(x.shape[0], 1, device=self.device)
        x = torch.cat([time_dim, x], dim=1)
        x = self.manifold_in.proj_tan0(x)
        x = self.manifold_in.expmap0(x)
        x = self.manifold_in.proj(x)

        # === LGCN layers ===
        x, _ = self.conv1((x, adj))
        x, _ = self.conv2((x, adj))

        # === Lorentz → Euclidean ===
        x = self.manifold_out.logmap0(x)

        # === 按批次分割 ===
        batch_features = []
        ptr = batch.ptr
        for i in range(len(ptr) - 1):
            batch_features.append(x[ptr[i]:ptr[i+1]])

        return batch_features

class FastHGAT(nn.Module):
    """
    快速版 Hyperbolic GAT（修复输出维度和数值稳定性）
    """
    def __init__(self,
                 in_channels: int,
                 hidden_channels: int,
                 out_channels: int,  # 最终输出维度（必须为64）
                 edge_dim: int = None,
                 num_layers: int = 2,  # 总层数：第一层 + 最后一层
                 heads: int = 1,
                 manifold=None,  # 优先使用PoincareBall提升稳定性
                 device=None):
        super().__init__()
        self.num_layers = num_layers
        self.device = device if device is not None else torch.device("cpu")
        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.heads = heads
        c=[0.1,0.5,1.0,2.0,3.0][2]
        # 改用PoincareBall流形（比Lorentz更稳定），固定小曲率
        self.manifold = manifold if manifold is not None else PoincareBall(c=c, learnable=True)
        self.manifold = self.manifold.to(self.device)

        self.convs = nn.ModuleList()

        # 第一层：输入→隐藏层（hidden_channels * heads）
        self.convs.append(
            hnn.HGATConv(
                self.manifold,
                in_channels,
                hidden_channels * heads,
                heads=heads,
                concat=True,
                act=nn.LeakyReLU()
            ).to(self.device)
        )

        # 中间层（如果num_layers > 2才需要）
        for _ in range(num_layers - 2):
            self.convs.append(
                hnn.HGATConv(
                    self.manifold,
                    hidden_channels * heads,
                    hidden_channels * heads,
                    heads=heads,
                    concat=True,
                    act=nn.LeakyReLU()
                ).to(self.device)
            )

        # 关键修复：添加最后一层卷积，映射到out_channels
        self.convs.append(
            hnn.HGATConv(
                self.manifold,
                hidden_channels * heads,  # 输入维度：与上层输出一致
                out_channels,             # 输出维度：64（与CLIPFeatureRestorer匹配）
                heads=1,
                concat=False,
                act=nn.Identity()  # 无激活函数，直接输出
            ).to(self.device)
        )

    def forward(self, batch: Batch):
        x = batch.x.to(self.device)
        edge_index = batch.edge_index.to(self.device)
        edge_attr = batch.edge_attr.to(self.device) if batch.edge_attr is not None else None

        # 欧氏空间→双曲空间映射（对齐官方示例）
        x = self.manifold.proj_tan0(x)  # 投影到切空间原点
        x = self.manifold.expmap0(x)    # 指数映射到双曲空间
        x = self.manifold.proj(x)       # 确保在双曲空间内

        # 检查输入维度
        assert x.shape[1] == self.in_channels, f"HGAT输入维度错误！预期{self.in_channels}，实际{x.shape[1]}"
        if edge_attr is not None and self.edge_dim is not None:
            assert edge_attr.shape[1] == self.edge_dim, f"HGAT边特征维度错误！预期{self.edge_dim}，实际{edge_attr.shape[1]}"

        for i, conv in enumerate(self.convs):
            # 执行卷积
            if edge_attr is not None:
                res = conv((x, edge_index), input_type='edges')
            else:
                res = conv((x, edge_index), input_type='edges')

            # 更新x和edge_index
            if isinstance(res, tuple):
                x, edge_index = res
            else:
                x = res

            # # 强制投影到双曲空间内（防止数值溢出）
            # x = self.manifold.proj(x)

            # 应用激活函数（最后一层无激活）
            if hasattr(conv, 'act') and conv.act is not None:
                x = conv.act(x)

            # 维度适配（确保输出维度正确）
            if x.dim() == 1 or x.shape[1] != conv.out_channels * (conv.heads if conv.concat else 1):
                x = x.view(x.size(0), -1)
        
        # 最终输出：双曲特征映射回欧氏空间（与下游欧氏任务兼容）
        x = self.manifold.logmap0(x)  # 双曲→欧氏切空间

        # 按batch分割输出（此时维度为out_channels=64）
        batch_features = [x[batch.ptr[i]: batch.ptr[i + 1]] for i in range(len(batch.ptr) - 1)]
        return batch_features

    def __repr__(self):
        return f"FastHGAT(in_channels={self.in_channels}, layers={self.num_layers}, heads={self.heads})"

# class FastLGCN(nn.Module):
#     def __init__(self,
#                  in_channels: int,
#                  hidden_channels: int,
#                  out_channels: int,
#                  edge_dim: int,
#                  num_layers: int = 2,
#                  device=None):
#         super().__init__()
#         self.num_layers = num_layers
#         self.device = device if device is not None else torch.device("cpu")
#         self.in_channels = in_channels
#         self.lorentz_in_dim = in_channels
#         self.edge_dim = edge_dim
#
#         # Lorentz manifolds
#         self.manifold_in = Lorentz(1.0, learnable=False).to(self.device)
#         self.manifold_hidden = Lorentz(1.0, learnable=False).to(self.device)
#         self.manifold_out = Lorentz(1.0, learnable=True).to(self.device)
#
#         # === LGCN Layers ===
#         self.convs = nn.ModuleList()
#         self.convs.append(
#             hnn.LGCNConv(
#                 self.manifold_in,
#                 self.manifold_hidden,
#                 in_feature=self.lorentz_in_dim,
#                 out_features=hidden_channels,
#                 dropout=0.0,
#                 act=nn.LeakyReLU(),
#                 use_bias=True,
#                 use_att=False
#             ).to(self.device)
#         )
#         self.convs.append(
#             hnn.LGCNConv(
#                 self.manifold_hidden,
#                 self.manifold_hidden,
#                 in_feature=hidden_channels - 1,  # 减1：输入为空间部分
#                 out_features=out_channels,
#                 dropout=0.0,
#                 act=nn.LeakyReLU(),
#                 use_bias=True,
#                 use_att=False
#             ).to(self.device)
#         )
#
#         self.activation = nn.LeakyReLU().to(self.device)
#         self.c = self.manifold_out.c
#
#     def forward(self, batch: Batch) -> List[torch.Tensor]:
#         x = batch.x.to(self.device)
#         edge_index = batch.edge_index.to(self.device)
#
#         adj = to_dense_adj(edge_index)[0].to_sparse()
#
#         assert x.shape[1] == self.in_channels, \
#             f"LGCN输入维度错误！预期{self.in_channels}，实际{x.shape[1]}"
#
#         # === 欧氏 -> Lorentz ===
#         time_dim = torch.zeros(x.shape[0], 1, device=self.device)
#         x_lorentz = torch.cat([time_dim, x], dim=1)
#         x_lorentz = self.manifold_in.proj_tan0(x_lorentz)
#         x_lorentz = self.manifold_in.expmap0(x_lorentz)
#         x_lorentz = self.manifold_in.proj(x_lorentz)
#
#         # === 双曲卷积 ===
#         for i in range(self.num_layers):
#             x_lorentz, _ = self.convs[i]((x_lorentz, adj))
#             if i < self.num_layers - 1:
#                 x_tangent = self.manifold_hidden.logmap0(x_lorentz)
#                 x_tangent = self.activation(x_tangent)
#                 x_tangent = self.manifold_hidden.proj_tan0(x_tangent)
#                 x_lorentz = self.manifold_hidden.expmap0(x_tangent)
#                 x_lorentz = self.manifold_hidden.proj(x_lorentz)
#
#         # === Lorentz -> 欧氏 ===
#         x_euclidean = self.manifold_out.logmap0(x_lorentz)
#
#         # === 按批次分割 ===
#         batch_features = []
#         ptr = batch.ptr
#         for i in range(len(ptr) - 1):
#             start, end = ptr[i], ptr[i + 1]
#             batch_features.append(x_euclidean[start:end])
#
#         return batch_features


class SequentialTextProcessor:
    def __init__(self, hidden_dim: int = 128, output_dim: int = 64, edge_dim: int = 32,
                 gat_layers: int = 2, clip_model=None, device=None):
        self.device = device if device is not None else (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Processor initialized on device: {self.device}")

        # 选择GNN骨干（当前为FastLGCN）
        self.GNNChoose = ["FastGAT","FastGCN", "FastLGCN","FastHGAT"][-1]
        self.dep_parser = SequentialDependencyParser()
        self.feature_extractor = OptimizedFeatureExtractor(clip_model, self.device)
        
        # 初始化边嵌入和自适应权重
        self.edge_embedding = nn.Embedding(
            self.dep_parser.num_dep_types, edge_dim
        ).to(self.device)
        self.adaptive_weights = nn.Parameter(
            torch.randn(self.dep_parser.num_dep_types, device=self.device)
        )
        
        # 初始化GNN模型
        if self.GNNChoose == "FastLGCN":
            print("Using FastLGCN as GNN backbone.")
            self.gnn = FastLGCN(
                in_channels=512,  # CLIP节点特征维度
                hidden_channels=hidden_dim,
                out_channels=output_dim,
                device=self.device
            )
        elif self.GNNChoose == "FastGAT":
            print("Using FastGAT as GNN backbone.")
            self.gnn = FastGAT(
                in_channels=512,
                hidden_channels=hidden_dim,
                out_channels=output_dim,
                edge_dim=edge_dim,
                num_layers=gat_layers,
                device=self.device
            )
        elif self.GNNChoose == "FastGCN":
            print("Using FastGAT as GNN backbone.")
            self.gnn = FastGCN(
                in_channels=512,
                hidden_channels=hidden_dim,
                out_channels=output_dim,
                edge_dim=edge_dim,
                num_layers=gat_layers,
                device=self.device
            )
        elif self.GNNChoose == "FastHGAT":
            print("Using FastHGAT as GNN backbone.")
            self.gnn = FastHGAT(
                in_channels=512,
                hidden_channels=hidden_dim,
                out_channels=output_dim,
                edge_dim=edge_dim,
                num_layers=gat_layers,
                device=self.device
            )
        
        # 初始化CLIP特征恢复器
        self.clip_restorer = CLIPFeatureRestorer(
            clip_model=clip_model,
            graph_output_dim=output_dim,
            device=self.device
        )

    def create_graph_batch(self, dep_results: List[Dict], node_feats: List[torch.Tensor],
                          edge_feats: List[torch.Tensor]) -> Batch:
        """构建PyG Batch对象，确保边、节点特征维度对齐"""
        data_list = []
        for i in range(len(dep_results)):
            dep = dep_results[i]
            nodes = node_feats[i].to(self.device)  # 当前样本节点特征 [num_nodes, 512]
            edges = edge_feats[i].to(self.device) if edge_feats[i] is not None else None
            num_nodes = nodes.shape[0]
            raw_edges = dep["edge_relations"]
            
            # 1. 处理空图
            if num_nodes == 0:
                data = Data(
                    x=nodes,
                    edge_index=torch.empty((2, 0), dtype=torch.long, device=self.device),
                    edge_attr=None
                )
                data_list.append(data)
                continue
            
            # 2. 过滤无效边（确保边索引在节点范围内）
            valid_edge_pairs = []
            valid_edge_feats = []
            for idx, (u, v, _) in enumerate(raw_edges):
                if 0 <= u < num_nodes and 0 <= v < num_nodes:
                    valid_edge_pairs.append((u, v))
                    if edges is not None:
                        valid_edge_feats.append(edges[idx])
            
            # 3. 构建边索引
            if valid_edge_pairs:
                edge_index = torch.tensor(valid_edge_pairs, dtype=torch.long, device=self.device).t()
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)
            
            # 4. 对齐边特征
            if valid_edge_feats:
                edge_attr = torch.stack(valid_edge_feats, dim=0)
            else:
                edge_attr = None
            
            # 5. 创建单图Data对象
            data = Data(x=nodes, edge_index=edge_index, edge_attr=edge_attr)
            data_list.append(data)
        
        # 6. 拼接为批次
        return Batch.from_data_list(data_list).to(self.device)

    def process_batch(self, texts: List[str]) -> torch.Tensor:
        """完整文本处理流程：依存分析→特征提取→图构建→GNN推理→CLIP特征恢复"""
        # 1. 依存句法分析
        dep_results = self.dep_parser.parse_batch(texts)
        token_counts = [res["num_nodes"] for res in dep_results]  # 每个样本的节点数
        
        # 2. 提取节点/边特征
        batch_tokens = [res["tokens"] for res in dep_results]
        node_features = self.feature_extractor.extract_node_features(batch_tokens)
        
        batch_edges = [res["edge_relations"] for res in dep_results]
        edge_features = self.feature_extractor.extract_edge_features(
            batch_edges,
            self.dep_parser.dep_to_idx,
            self.edge_embedding,
            self.adaptive_weights
        )
        
        # 3. 构建图批次
        graph_batch = self.create_graph_batch(dep_results, node_features, edge_features)
        
        # 4. GNN推理（FastLGCN）
        final_features = self.gnn(graph_batch)
        
        # 5. 恢复为CLIP输入格式,
        """
        李成建修改：2025-11-11，添加全局输出
        """
        clip_format_features,global_format_features = self.clip_restorer(final_features, token_counts)
        
        return clip_format_features,global_format_features


if __name__ == "__main__":
    import time
    # 设备配置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载CLIP模型
    clip_model, _ = clip.load("ViT-B/32", device=device)
    
    # 初始化文本处理器
    processor = SequentialTextProcessor(
        hidden_dim=128,
        output_dim=64,
        edge_dim=32,
        gat_layers=2,  # 固定2层LGCN
        clip_model=clip_model,
        device=device
    )
    
    # 测试数据（重复文本以构建批次）
    base_text = "Children laugh and play with colorful kites under the sun."
    batch_size = 8  # 可根据GPU内存调整批次大小
    test_texts = [base_text for _ in range(batch_size)]
    
    # 运行测试
    start_time = time.time()
    result = processor.process_batch(test_texts)
    end_time = time.time()
    
    # 输出结果
    print(f"\n=== 测试结果 ===")
    print(f"处理 {batch_size} 条文本耗时: {end_time - start_time:.2f} 秒")
    print(f"CLIP格式特征形状: {result.shape}")  # 预期 (batch_size, 77, 512)
    print(f"特征数据类型: {result.dtype}")
    print(f"特征设备: {result.device}")