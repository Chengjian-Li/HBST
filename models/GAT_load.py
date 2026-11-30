import spacy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv
from torch_geometric.utils import dense_to_sparse
import clip
from typing import List, Dict, Any
import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"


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
        # 修复：用 squeeze() 彻底移除所有维度为1的轴（原代码 squeeze(1) 仅移除第1维）
        return token_emb[0].squeeze(), token_emb[1].squeeze(), token_emb[2].squeeze()

    def _validate_special_tokens(self):
        assert self.start_token_feat.shape == (self.clip_feature_dim,), f"start_token维度错误！预期({self.clip_feature_dim},)，实际{self.start_token_feat.shape}"
        assert self.end_token_feat.shape == (self.clip_feature_dim,), f"end_token维度错误！预期({self.clip_feature_dim},)，实际{self.end_token_feat.shape}"
        assert self.pad_token_feat.shape == (self.clip_feature_dim,), f"pad_token维度错误！预期({self.clip_feature_dim},)，实际{self.pad_token_feat.shape}"
        # assert self.start_token_feat.device == self.device, f"start_token设备错误！预期{self.device}，实际{self.start_token_feat.device}"

    def forward(self, final_features: List[torch.Tensor], token_counts: List[int]) -> torch.Tensor:
        batch_size = len(final_features)
        result = torch.zeros(batch_size, self.clip_max_len, self.clip_feature_dim, device=self.device)
        
        result[:, 0] = self.start_token_feat
        
        for i in range(batch_size):
            feat = final_features[i].to(self.device)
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
        
        return result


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
        max_words = 100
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
                if i != head_idx:
                    edge_relations.append((i, head_idx, token.dep_))
                    edge_relations.append((head_idx, i, token.dep_))
            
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
        self.clip_model.eval()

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
            
            valid_mask = (text_tokens != 0) & (text_tokens != 49406) & (text_tokens != 49407)
            valid_feat = token_emb[valid_mask].reshape(-1, 512)
            
            assert valid_feat.shape[1] == 512, f"节点特征维度错误！预期512，实际{valid_feat.shape[1]}"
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
            
            dep_indices = [dep_to_idx.get(dep, 0) for _, _, dep in edges]
            dep_indices = torch.tensor(dep_indices, dtype=torch.long, device=self.device)
            
            dep_embs = edge_embedding(dep_indices)
            weights = adaptive_weights[dep_indices].unsqueeze(1)
            weighted_embs = weights * dep_embs
            
            assert weighted_embs.shape[1] == edge_dim, f"边特征维度错误！预期{edge_dim}，实际{weighted_embs.shape[1]}"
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
        
        batch_features = []
        ptr = batch.ptr
        for i in range(len(ptr) - 1):
            start, end = ptr[i], ptr[i+1]
            batch_features.append(x[start:end])
        
        return batch_features


class SequentialTextProcessor:
    def __init__(self, hidden_dim: int = 128, output_dim: int = 64, edge_dim: int = 32,
                 gat_layers: int = 2, clip_model=None, device=None,path="GAT_Humanml3D.npy"):
        self.device = device if device is not None else (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Processor initialized on device: {self.device}")
        self.data=np.load(path,allow_pickle=True).item()
        # self.dep_parser = SequentialDependencyParser()
        # self.feature_extractor = OptimizedFeatureExtractor(clip_model, self.device)
        
        # self.edge_embedding = nn.Embedding(
        #     self.dep_parser.num_dep_types, edge_dim
        # ).to(self.device)
        # self.adaptive_weights = nn.Parameter(
        #     torch.randn(self.dep_parser.num_dep_types, device=self.device)
        # )
        
        self.gnn = FastGAT(
            in_channels=512,
            hidden_channels=hidden_dim,
            out_channels=output_dim,
            edge_dim=edge_dim,
            num_layers=gat_layers,
            device=self.device
        )
        
        self.clip_restorer = CLIPFeatureRestorer(
            clip_model=clip_model,
            graph_output_dim=output_dim,
            device=self.device
        )

    def create_graph_batch(self, dep_results: List[Dict], node_feats: List[torch.Tensor],
                          edge_feats: List[torch.Tensor]) -> Batch:
        data_list = []
        for i in range(len(dep_results)):
            dep = dep_results[i]
            nodes = node_feats[i].to(self.device)
            edges = edge_feats[i].to(self.device) if edge_feats[i] is not None else None
            
            if dep["num_nodes"] == 0:
                data = Data(x=nodes, edge_index=torch.empty((2, 0), dtype=torch.long, device=self.device), edge_attr=None)
                data_list.append(data)
                continue
            
            edge_pairs = [(i, j) for i, j, _ in dep["edge_relations"]]
            if edge_pairs:
                edge_index = torch.tensor(edge_pairs, dtype=torch.long, device=self.device).t()
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)
            
            if edges is not None and edges.shape[0] == 0:
                edges = None
            
            data = Data(x=nodes, edge_index=edge_index, edge_attr=edges)
            data_list.append(data)
        
        return Batch.from_data_list(data_list).to(self.device)

    def process_batch(self, texts: List[str]) -> Dict[str, Any]:
        # dep_results = self.dep_parser.parse_batch(texts)
        # batch_size = len(texts)
        # token_counts = [res["num_nodes"] for res in dep_results]
        
        # batch_tokens = [res["tokens"] for res in dep_results]
        # node_features = self.feature_extractor.extract_node_features(batch_tokens)
        
        # batch_edges = [res["edge_relations"] for res in dep_results]
        # edge_features = self.feature_extractor.extract_edge_features(
        #     batch_edges,
        #     self.dep_parser.dep_to_idx,
        #     self.edge_embedding,
        #     self.adaptive_weights
        # )
        clip_format_features_all=[]
        for text in texts:
            temp_data=self.data[text]
            dep_result=temp_data["dep_results"]
            node_feature=temp_data["node_features"]
            edge_feature=temp_data["edge_features"]
            token_count=temp_data["token_counts"]
            # dep_results, node_features, edge_features=np.load()
            graph_batch = self.create_graph_batch(dep_result, node_feature, edge_feature)
            final_features = self.gnn(graph_batch)
            
            clip_format_features = self.clip_restorer(final_features, token_count)
            clip_format_features_all.extend(clip_format_features)
        
        return torch.stack(clip_format_features_all)


# if __name__ == "__main__":
#     import time
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     clip_model, _ = clip.load("ViT-B/32", device=device)
    
#     processor = SequentialTextProcessor(
#         hidden_dim=128,
#         output_dim=64,
#         edge_dim=32,
#         gat_layers=2,
#         clip_model=clip_model,
#         device=device
#     )
    
#     base_texts = [
#         "a man kicks something or someone with his left leg.",
#         "the standing person kicks with their left foot before going back to their original stance."
#     ]
#     batch_size = 64
#     test_texts = [base_texts[i % len(base_texts)] for i in range(batch_size)]
    
#     start_time = time.time()
#     result = processor.process_batch(test_texts)
#     end_time = time.time()
    
#     print(f"处理 {batch_size} 条文本耗时: {end_time - start_time:.2f} 秒")
#     print(f"CLIP格式特征形状: {result['clip_format_features'].shape}")