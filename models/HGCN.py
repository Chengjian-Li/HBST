import torch
import torch.nn as nn
from models.HyperGCN.models_.encoders import HGCN
class ModelConfig:
    def __init__(self, task='nc', model='GCN', dim=128, manifold='Euclidean', c=1.0, r=2.0, t=1.0,
                    pretrained_embeddings=None, pos_weight=0, num_layers=2, bias=1, act='relu', n_heads=4,
                    alpha=0.2, double_precision='0', use_att=0, local_agg=0, feat_dim=None, cuda_device=0):
        self.task = task  # Task to train on: 'lp' or 'nc'
        self.model = model  # Encoder to use: one of ['Shallow', 'MLP', 'HNN', 'GCN', 'GAT', 'HyperGCN']
        self.dim = dim  # Embedding dimension
        self.feat_dim = feat_dim  # Feature dimension
        self.manifold = manifold  # Manifold to use: one of ['Euclidean', 'Hyperboloid', 'PoincareBall']
        self.c = c  # Hyperbolic radius (None for trainable curvature)
        self.r = r  # Fermi-Dirac decoder parameter for lp
        self.t = t  # Fermi-Dirac decoder parameter for lp
        self.pretrained_embeddings = pretrained_embeddings  # Path to pretrained embeddings (for Shallow node classification)
        self.pos_weight = pos_weight  # Whether to upweight positive class in node classification tasks
        self.num_layers = num_layers  # Number of hidden layers in encoder
        self.bias = bias  # Whether to use bias (1) or not (0)
        self.act = act  # Activation function to use (or None for no activation)
        self.n_heads = n_heads  # Number of attention heads for GAT (must be a divisor of dim)
        self.alpha = alpha  # Alpha for LeakyReLU in GAT
        self.double_precision = double_precision  # Whether to use double precision
        self.use_att = use_att  # Whether to use hyperbolic attention or not
        self.local_agg = local_agg  # Whether to use local tangent space aggregation or not
        self.cuda = cuda_device
        self.device = f"cuda:{self.cuda}"  # Set the CUDA device
        self.dropout = 0.0  # Default dropout value

    def __repr__(self):
        return f"ModelConfig(task={self.task}, model={self.model}, dim={self.dim}, manifold={self.manifold}, " \
                f"c={self.c}, r={self.r}, t={self.t}, pretrained_embeddings={self.pretrained_embeddings}, " \
                f"pos_weight={self.pos_weight}, num_layers={self.num_layers}, bias={self.bias}, act={self.act}, " \
                f"n_heads={self.n_heads}, alpha={self.alpha}, double_precision={self.double_precision}, " \
                f"use_att={self.use_att}, local_agg={self.local_agg})"
class HyperGCNTraining(nn.Module):
    def __init__(self, task='nc', model='HGCN', dim=128, manifold='PoincareBall', c=1.0, r=2.0, t=1.0,
                 pretrained_embeddings=None, pos_weight=0, num_layers=2, bias=1, act='relu', n_heads=4,
                 alpha=0.2, double_precision='0', use_att=0, local_agg=0, feat_dim=None, cuda_device=0):
        super().__init__()
        # Initialize model config
        self.config = ModelConfig(task, model, dim, manifold, c, r, t, pretrained_embeddings, pos_weight,
                                       num_layers, bias, act, n_heads, alpha, double_precision, use_att, local_agg, feat_dim, cuda_device)
        
        # Initialize model
        self.model = self._initialize_model()
        
    def _initialize_model(self):
        """Initialize the model based on the configuration."""
        # Here we pass the model config to the HGCN model
        model = HGCN(self.config.c, self.config)
        return model

    def forward(self,x, y):
        """Train the model with the given data."""
        output = self.model.encode(x, y)
        return output 
        # Add further training logic here...


# class Hyper

