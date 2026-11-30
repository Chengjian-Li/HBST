import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import geoopt
from geoopt.manifolds.poincare.math import mobius_add
import clip  # pip install git+https://github.com/openai/CLIP.git

class DependencyTreeBuilder:
    def __init__(self, dep_types=None):
        self.nlp = spacy.load('en_core_web_sm')
        if dep_types is None:
            self.dep_types = sorted(list(self.nlp.get_pipe("parser").labels))
        else:
            self.dep_types = dep_types
        self.dep_type2idx = {t: i for i, t in enumerate(self.dep_types)}

    def parse(self, texts):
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

class CLIPWordEncoder:
    def __init__(self, device='cpu'):
        self.device = device
        self.model, _ = clip.load("ViT-B/32", device=device)
        self.tokenizer = clip.tokenize

    def encode(self, all_words):
        features = []
        all_token_ranges = []
        for words in all_words:
            text = ' '.join(words)
            text_tokens = self.tokenizer([text]).to(self.device)  # [1, seq_len]
            
            with torch.no_grad():
                text_features = self.model.token_embedding(text_tokens)  # [1, seq_len, dim]
            
            # 找到有效token的范围 (跳过[SOS]和[EOS])
            # CLIP token: [SOS(49406)] + actual_tokens + [EOS(49407)] + [PAD]...
            eos_positions = (text_tokens == 49407).nonzero(as_tuple=True)
            if len(eos_positions[1]) > 0:
                end_idx = eos_positions[1][0].item()  # 第一个EOS的位置
            else:
                end_idx = text_tokens.size(1)
            
            start_idx = 1  # 跳过SOS token
            all_token_ranges.append((start_idx, end_idx))
            features.append(text_features.squeeze(0))  # [seq_len, dim]
            
        return features, all_token_ranges

class EdgeEmbedding(nn.Module):
    def __init__(self, rel_num, edge_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(rel_num, edge_dim)

    def forward(self, edge_types):
        return self.embedding(edge_types)

class HyperbolicGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim, c=1.0):
        super().__init__()
        self.manifold = geoopt.manifolds.poincare.PoincareBall(c=c)
        self.fc = nn.Linear(in_dim, out_dim)
        self.fc_edge = nn.Linear(edge_dim, out_dim)
        self.attn_fc = nn.Linear(2 * out_dim, 1)
        self.c = c

    def forward(self, node_feats, adj, edge_embeds, node_mask=None):
        h = self.fc(node_feats)
        N = h.size(0)
        edge_h = self.fc_edge(edge_embeds)
        h = self.manifold.expmap0(h)
        outputs = []
        for i in range(N):
            # 若节点被mask，则直接输出全零
            if node_mask is not None and not node_mask[i]:
                outputs.append(torch.zeros_like(h[i]))
                continue
            attn_scores = []
            for j in range(N):
                if adj[i, j] == 0 or (node_mask is not None and not node_mask[j]):
                    attn_scores.append(torch.tensor(float('-inf'), device=node_feats.device))
                    continue
                hij = torch.cat([h[i], h[j] + edge_h[i, j]], dim=0)
                a_ij = self.attn_fc(hij)
                attn_scores.append(a_ij.squeeze())
            attn_scores = torch.stack(attn_scores)
            attn_weights = F.softmax(attn_scores, dim=0)
            agg = torch.zeros_like(h[i])
            for j in range(N):
                if adj[i, j] == 0 or (node_mask is not None and not node_mask[j]):
                    continue
                agg = mobius_add(agg, attn_weights[j] * (h[j] + edge_h[i, j]))
            outputs.append(agg)
        out = torch.stack(outputs)
        return out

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

def text_to_hyperbolic_features(texts, device='cpu', edge_dim=32, hidden_dim=512, num_layers=2, c=1.0):
    tree = DependencyTreeBuilder()
    all_words, all_adj, all_edge_types = tree.parse(texts)
    clip_enc = CLIPWordEncoder(device)
    all_features, all_token_ranges = clip_enc.encode(all_words)
    edge_rel_num = len(tree.dep_types)
    word_dim = all_features[0].size(1)

    model = HyperbolicTextTreeGAT(
        word_dim=word_dim,
        edge_rel_num=edge_rel_num,
        edge_dim=edge_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        c=c
    ).to(device)

    all_modified_features = []
    for i in range(len(texts)):
        start_idx, end_idx = all_token_ranges[i]
        adj_tensor = torch.from_numpy(all_adj[i]).to(device)
        edge_types_tensor = torch.from_numpy(all_edge_types[i]).to(device)
        
        # 提取有效token对应的特征
        clip_features = all_features[i].clone()  # [seq_len, dim]
        valid_feats = clip_features[start_idx:end_idx, :]  # [N_words, dim]
        
        # 通过GAT处理
        out_feats = model(valid_feats, adj_tensor, edge_types_tensor)
        
        # 将处理后的特征放回原位置
        clip_features[start_idx:end_idx, :] = out_feats
        all_modified_features.append(clip_features)
    
    # 将所有特征堆叠成batch
    all_modified_features = torch.stack(all_modified_features)
    return all_modified_features