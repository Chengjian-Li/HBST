import spacy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTokenizer, CLIPModel
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv  # 保留GAT依赖
from torch_geometric.utils import dense_to_sparse
import clip
from typing import List, Dict, Any


class CLIPFeatureRestorer(nn.Module):
    def __init__(self, clip_model, graph_output_dim=64, clip_feature_dim=512, clip_max_len=77, device=None):
        super().__init__()
        self.clip_max_len = clip_max_len
        self.clip_feature_dim = clip_feature_dim
        self.clip_model = clip_model.to(device)  # 绑定设备
        self.device = device if device is not None else torch.device("cpu")
        
        # 预加载CLIP原生特殊符号特征（仅计算一次）
        self.start_token_feat, self.end_token_feat, self.pad_token_feat = self._get_special_token_features()
        
        # 线性层：图特征→CLIP 512维特征（绑定设备）
        self.dim_proj = nn.Linear(graph_output_dim, clip_feature_dim).to(self.device)
    
    def _get_special_token_features(self):
        """用官方CLIP模型提取原生特殊token的特征"""
        special_ids = torch.tensor([[49406], [49407], [0]], device=self.device)  # 确保设备一致
        
        with torch.no_grad():
            token_emb = self.clip_model.token_embedding(special_ids)  # [3,1,512]
        
        return token_emb[0].squeeze(1), token_emb[1].squeeze(1), token_emb[2].squeeze(1)
    
    def forward(self, final_features: List[torch.Tensor], token_counts: List[int]) -> torch.Tensor:
        """批量恢复CLIP格式特征"""
        batch_size = len(final_features)
        result = torch.zeros(batch_size, self.clip_max_len, self.clip_feature_dim, device=self.device)
        
        # 填充start token
        result[:, 0] = self.start_token_feat
        
        for i in range(batch_size):
            # 确保输入特征在正确设备上
            feat = final_features[i].to(self.device)
            token_count = token_counts[i]
            
            if token_count == 0:
                result[i, -1] = self.end_token_feat
                result[i, 1:-1] = self.pad_token_feat
                continue
            
            # 图特征映射到512维
            feat_512 = self.dim_proj(feat)  # (token_count, 512)
            
            # 计算有效长度（预留start和end位置）
            effective_len = min(token_count, self.clip_max_len - 2)
            
            # 填充文本特征
            result[i, 1:1+effective_len] = feat_512[:effective_len]
            
            # 填充end token
            end_pos = 1 + effective_len
            result[i, end_pos] = self.end_token_feat
            
            # 填充pad token（若有剩余位置）
            if end_pos + 1 < self.clip_max_len:
                result[i, end_pos+1:] = self.pad_token_feat
        
        return result


class SequentialDependencyParser:
    def __init__(self):
        # 加载轻量spaCy英文模型，禁用无关组件加速
        self.nlp = spacy.load(
            "en_core_web_sm",
            disable=["ner", "textcat", "lemmatizer", "attribute_ruler"]
        )
        self.nlp.max_length = 1000000  # 支持长文本
        self.batch_size = 64  # 批量解析大小
        
        # 依存关系类型映射（用于边特征编码）
        self.dep_types = list(self.nlp.get_pipe("parser").labels)
        self.dep_to_idx = {dep: i for i, dep in enumerate(self.dep_types)}
        self.num_dep_types = len(self.dep_types)
    
    def preprocess_text(self, text: str) -> str:
        """文本预处理：去重空格、截断长文本、过滤空文本"""
        text = " ".join(text.strip().split())  # 去重连续空格
        max_words = 100  # 截断到100个词（避免图过大）
        words = text.split()
        if len(words) > max_words:
            text = " ".join(words[:max_words])
        # 过滤纯标点文本
        if not text.strip() or text.strip() in [".", ",", "!", "?", ";", ":"]:
            return ""
        return text
    
    def parse_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """批量解析文本的依存句法结构"""
        # 预处理所有文本
        processed_texts = [self.preprocess_text(text) for text in texts]
        
        # 批量解析（多进程加速）
        docs = self.nlp.pipe(
            processed_texts, 
            batch_size=self.batch_size, 
            n_process=4  # 4进程并行（根据CPU核心调整）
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
            
            # 构建邻接矩阵（无向图）
            adj_matrix = np.zeros((num_nodes, num_nodes), dtype=int)
            edge_relations = []  # 存储边的依存关系
            
            for i, token in enumerate(doc):
                head_idx = token.head.i  # 当前token的中心词索引
                if i != head_idx:  # 排除自环边
                    adj_matrix[i, head_idx] = 1
                    adj_matrix[head_idx, i] = 1
                    edge_relations.append((i, head_idx, token.dep_))
                    edge_relations.append((head_idx, i, token.dep_))  # 无向图双向添加
            
            results.append({
                "tokens": tokens,
                "adj_matrix": adj_matrix,
                "edge_relations": edge_relations,
                "num_nodes": num_nodes
            })
        
        return results


class OptimizedFeatureExtractor:
    def __init__(self, clip_model, device):
        """基于CLIP的特征提取器：节点特征（token嵌入）+ 边特征（依存关系嵌入）"""
        self.clip_model = clip_model.to(device)  # 绑定设备
        self.device = device if device is not None else torch.device("cpu")
        self.clip_model.eval()  # 冻结CLIP，仅用于特征提取
    
    def extract_node_features(self, batch_tokens) -> List[torch.Tensor]:
        """提取token级CLIP特征作为图节点特征"""
        node_features = []
        
        for tokens in batch_tokens:
            if not tokens:  # 空token列表返回空特征
                node_features.append(torch.empty((0, 512), device=self.device))
                continue
            
            # CLIP文本预处理：token列表→字符串→CLIP格式token_ids
            text_str = " ".join(tokens)
            text_tokens = clip.tokenize(text_str, truncate=True).to(self.device)
            
            # 提取CLIP的token嵌入（不经过Transformer，保留原始语义）
            with torch.no_grad():
                token_emb = self.clip_model.token_embedding(text_tokens)  # [1,77,512]
            
            # 过滤CLIP特殊token（start=49406, end=49407, pad=0）
            valid_mask = (text_tokens != 0) & (text_tokens != 49406) & (text_tokens != 49407)
            valid_feat = token_emb[valid_mask].reshape(-1, 512)  # [token_count, 512]
            
            node_features.append(valid_feat)
        
        return node_features
    
    def extract_edge_features(self, batch_edges, dep_to_idx, edge_embedding, adaptive_weights) -> List[torch.Tensor]:
        """提取依存关系的边特征（依存类型→加权嵌入向量）"""
        edge_features = []
        # 确保边嵌入层和权重在正确设备上
        edge_embedding = edge_embedding.to(self.device)
        adaptive_weights = adaptive_weights.to(self.device)
        
        for edges in batch_edges:
            if not edges:  # 空边列表返回空特征
                edge_feat = torch.empty((0, edge_embedding.embedding_dim), device=self.device)
                edge_features.append(edge_feat)
                continue
            
            # 依存关系→索引→嵌入→加权
            dep_indices = [dep_to_idx.get(dep, 0) for _, _, dep in edges]  # 未知依存类型映射到0
            dep_indices = torch.tensor(dep_indices, dtype=torch.long, device=self.device)
            
            dep_embs = edge_embedding(dep_indices)  # 依存类型嵌入
            weights = adaptive_weights[dep_indices].unsqueeze(1)  # 自适应权重（扩展维度匹配）
            weighted_embs = weights * dep_embs  # 加权后的边特征
            
            edge_features.append(weighted_embs)
        
        return edge_features


class FastGAT(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, edge_dim: int, num_layers: int = 3, device=None):
        """图注意力网络（GAT）：处理文本依存图，输出token级特征"""
        super().__init__()
        self.num_layers = num_layers
        self.device = device if device is not None else torch.device("cpu")
        
        # 构建GAT卷积层（多头注意力+残差连接）
        self.convs = nn.ModuleList()
        # 输入层：in_channels → hidden_channels（4头注意力，concat后维度×4）
        self.convs.append(
            GATConv(in_channels, hidden_channels, edge_dim=edge_dim, heads=4, concat=True).to(self.device)
        )
        # 中间层：hidden_channels×4 → hidden_channels（4头注意力）
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_channels * 4, hidden_channels, edge_dim=edge_dim, heads=4, concat=True).to(self.device)
            )
        # 输出层：hidden_channels×4 → out_channels（1头注意力，不concat）
        self.convs.append(
            GATConv(hidden_channels * 4, out_channels, edge_dim=edge_dim, heads=1, concat=False).to(self.device)
        )
        
        # 激活函数（绑定设备）
        self.activation = nn.LeakyReLU().to(self.device)
    
    def forward(self, batch: Batch) -> List[torch.Tensor]:
        """前向传播：输入Batch图数据，输出每个文本的token级特征"""
        # 确保输入数据在模型设备上
        x = batch.x.to(self.device)
        edge_index = batch.edge_index.to(self.device)
        edge_attr = batch.edge_attr.to(self.device) if batch.edge_attr is not None else None
        
        # 多层GAT卷积
        for i in range(self.num_layers):
            # GATConv需要传入边特征（edge_attr）
            x = self.convs[i](x, edge_index, edge_attr)
            # 除最后一层外，添加激活函数
            if i < self.num_layers - 1:
                x = self.activation(x)
        
        # 按Batch分割特征（每个元素对应一个文本的token特征）
        batch_features = []
        ptr = batch.ptr  # Batch的索引指针，标记每个样本的起始/结束位置
        for i in range(len(ptr) - 1):
            start, end = ptr[i], ptr[i+1]
            batch_features.append(x[start:end])
        
        return batch_features


class SequentialTextProcessor:
    def __init__(self, hidden_dim: int = 128, output_dim: int = 64, edge_dim: int = 32, 
                 gat_layers: int = 2, clip_model=None, device=None):
        """文本处理管道：依存分析→特征提取→GAT建模→CLIP特征恢复"""
        # 自动适配设备（优先GPU，其次CPU）
        self.device = device if device is not None else (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Processor initialized on device: {self.device}")
        
        # 初始化组件
        self.dep_parser = SequentialDependencyParser()
        self.feature_extractor = OptimizedFeatureExtractor(clip_model, self.device)
        
        # 边特征嵌入层（依存关系→向量）
        self.edge_embedding = nn.Embedding(
            self.dep_parser.num_dep_types, edge_dim
        ).to(self.device)
        # 边特征自适应权重（可学习）
        self.adaptive_weights = nn.Parameter(
            torch.randn(self.dep_parser.num_dep_types, device=self.device)
        )
        
        # 初始化GAT模型（核心修改：用FastGAT替代原GCN）
        self.gnn = FastGAT(
            in_channels=512,  # CLIP节点特征维度
            hidden_channels=hidden_dim,
            out_channels=output_dim,
            edge_dim=edge_dim,  # 边特征维度
            num_layers=gat_layers,
            device=self.device
        )
        
        # 初始化CLIP特征恢复器
        self.clip_restorer = CLIPFeatureRestorer(
            clip_model=clip_model,
            graph_output_dim=output_dim,  # GAT输出维度
            device=self.device
        )
    
    def create_graph_batch(self, dep_results: List[Dict], node_feats: List[torch.Tensor], 
                          edge_feats: List[torch.Tensor]) -> Batch:
        """将依存分析结果转换为PyG的Batch图数据"""
        data_list = []
        for i in range(len(dep_results)):
            dep = dep_results[i]
            nodes = node_feats[i].to(self.device)  # 节点特征（token嵌入）
            edges = edge_feats[i].to(self.device) if edge_feats[i] is not None else None  # 边特征（依存嵌入）
            
            if dep["num_nodes"] == 0:  # 空文本：创建空图
                data = Data(
                    x=nodes,
                    edge_index=torch.empty((2, 0), dtype=torch.long, device=self.device),
                    edge_attr=edges
                )
                data_list.append(data)
                continue
            
            # 邻接矩阵→稀疏边索引
            adj_matrix = torch.tensor(dep["adj_matrix"], dtype=torch.float32, device=self.device)
            edge_index, _ = dense_to_sparse(adj_matrix)
            
            # 创建PyG Data对象
            data = Data(x=nodes, edge_index=edge_index, edge_attr=edges)
            data_list.append(data)
        
        # 合并为Batch（自动处理不同大小的图）
        return Batch.from_data_list(data_list).to(self.device)
    
    def process_batch(self, texts: List[str]) -> Dict[str, Any]:
        """批量处理文本：输出CLIP格式特征"""
        # 步骤1：依存句法分析
        dep_results = self.dep_parser.parse_batch(texts)
        batch_size = len(texts)
        token_counts = [res["num_nodes"] for res in dep_results]  # 每个文本的token数量
        
        # 步骤2：提取节点特征（CLIP token嵌入）
        batch_tokens = [res["tokens"] for res in dep_results]
        node_features = self.feature_extractor.extract_node_features(batch_tokens)
        
        # 步骤3：提取边特征（依存关系加权嵌入）
        batch_edges = [res["edge_relations"] for res in dep_results]
        edge_features = self.feature_extractor.extract_edge_features(
            batch_edges,
            self.dep_parser.dep_to_idx,
            self.edge_embedding,
            self.adaptive_weights
        )
        
        # 步骤4：GAT处理图数据，输出token级特征
        graph_batch = self.create_graph_batch(dep_results, node_features, edge_features)
        final_features = self.gnn(graph_batch)  # List[Tensor]：每个元素为(token_count, output_dim)
        
        # 步骤5：恢复为CLIP格式特征（batch_size, 77, 512）
        clip_format_features = self.clip_restorer(final_features, token_counts)
        
        # 整理输出结果（保留核心特征，精简冗余信息）
        return {
            "clip_format_features": clip_format_features.cpu().detach(),  # 转CPU+ detach（避免梯度累积）
            "token_counts": token_counts  # 辅助信息：每个文本的token数量
        }
