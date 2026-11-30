"""FID-oriented CTFHMV20 Hybrid-HGCN-OT attention variants.

All five variants retain the defining V20 ingredients:

* eleven fine-grained body-part heads when the latent width permits it;
* body-topology message passing in the tangent space;
* Lorentz query/key geometry;
* Sinkhorn optimal transport for word-to-motion alignment; and
* local word features plus a conservative global sentence anchor.

The original V20 implementation used ``sqrt(relu(2*c + 2*<x,y>_L))`` as its
distance.  Since valid Lorentz points satisfy ``<x,y>_L <= -c``, that expression
collapses most costs to zero.  It also multiplied the transport plan by the
motion length, making the residual scale depend on sequence length.  This module
uses the positive Lorentz chordal surrogate ``sqrt(-2*(c + <x,y>_L))`` and a
log-domain, row-stochastic Sinkhorn plan instead.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hypercore.manifolds import Lorentz


def _logit(probability: float) -> float:
    probability = min(max(float(probability), 1e-5), 1.0 - 1e-5)
    return math.log(probability / (1.0 - probability))


class CTFHMV20FIDBase(nn.Module):
    """Numerically stable V20 base used by the five mechanism variants."""

    mechanism_name = "stable_ot"

    def __init__(
        self,
        latent_dim: int = 384,
        text_latent_dim: int = 256,
        num_heads: int = 11,
        dropout: float = 0.1,
        c: float = 1.0,
        sinkhorn_iter: int = 12,
        semantic_mix: Optional[float] = None,
        global_mix: float = 0.12,
        delta_scale: float = 0.20,
    ) -> None:
        super().__init__()

        # ``ResidualCrossAttentionLayer`` historically passes eight heads.
        # FinePart uses 352 channels, so preserve V20's intended 11 body heads.
        resolved_heads = 11 if latent_dim % 11 == 0 else num_heads
        if latent_dim % resolved_heads != 0:
            raise ValueError(
                f"latent_dim ({latent_dim}) must be divisible by num_heads "
                f"({resolved_heads})"
            )

        self.latent_dim = int(latent_dim)
        self.text_latent_dim = int(text_latent_dim)
        self.num_heads = int(resolved_heads)
        self.head_dim = self.latent_dim // self.num_heads
        self.sinkhorn_iter = int(sinkhorn_iter)
        self.c = float(c)
        self.eps = 1e-6
        self.use_semantic_branch = semantic_mix is not None

        self.manifold = Lorentz(c=self.c)

        self.q_norm = nn.LayerNorm(self.latent_dim)
        self.cond_norm = nn.LayerNorm(self.text_latent_dim)
        self.global_norm = nn.LayerNorm(self.text_latent_dim)
        self.out_norm = nn.LayerNorm(self.latent_dim)

        self.q_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.k_proj = nn.Linear(self.text_latent_dim, self.latent_dim)
        self.v_proj = nn.Linear(self.text_latent_dim, self.latent_dim)
        self.global_proj = nn.Linear(self.text_latent_dim, self.latent_dim)

        self.head_message = nn.Linear(self.head_dim, self.head_dim)
        self.head_norm = nn.LayerNorm(self.head_dim)
        self.graph_gate = nn.Parameter(
            torch.full((1, self.num_heads, 1, 1), _logit(0.25))
        )
        self.register_buffer("head_graph_adj", self._build_body_topology())

        # Positive OT temperature and geometry scale.
        self.raw_ot_eps = nn.Parameter(torch.tensor(-2.25))
        self.raw_cost_scale = nn.Parameter(torch.tensor(0.0))

        self.global_query_gate = nn.Linear(self.head_dim, 1)
        self.local_global_logit = nn.Parameter(
            torch.full((1, self.num_heads, 1, 1), _logit(global_mix))
        )

        if self.use_semantic_branch:
            self.semantic_q = nn.Linear(self.latent_dim, self.latent_dim)
            self.semantic_k = nn.Linear(self.text_latent_dim, self.latent_dim)
            self.semantic_v = nn.Linear(self.text_latent_dim, self.latent_dim)
            self.semantic_mix_logit = nn.Parameter(
                torch.full(
                    (1, self.num_heads, 1, 1),
                    _logit(float(semantic_mix)),
                )
            )
            # softplus(-1.5) ~= 0.20
            self.raw_semantic_temperature = nn.Parameter(torch.tensor(-1.5))

        self.out_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.delta_logit = nn.Parameter(torch.tensor(_logit(delta_scale)))
        self.dropout = nn.Dropout(dropout)

        # Start as a no-op adapter.  The surrounding UNet already owns the
        # residual path, and a zero-init delta avoids an early FID regression.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @property
    def ot_eps(self) -> torch.Tensor:
        return F.softplus(self.raw_ot_eps) + 1e-4

    @property
    def cost_scale(self) -> torch.Tensor:
        return F.softplus(self.raw_cost_scale) + 1e-4

    @property
    def semantic_temperature(self) -> torch.Tensor:
        if not self.use_semantic_branch:
            raise RuntimeError("This variant has no Euclidean semantic branch")
        return F.softplus(self.raw_semantic_temperature) + 1e-4

    def _build_body_topology(self) -> torch.Tensor:
        adj = torch.eye(self.num_heads)
        if self.num_heads == 11:
            edges = (
                (0, 1), (0, 3), (0, 5),
                (1, 2), (1, 7), (1, 9),
                (7, 8), (9, 10),
                (3, 4), (5, 6),
            )
            for source, target in edges:
                adj[source, target] = 1.0
                adj[target, source] = 1.0

        degree = adj.sum(dim=-1).clamp_min(1.0)
        inv_sqrt = degree.pow(-0.5)
        return inv_sqrt[:, None] * adj * inv_sqrt[None, :]

    def _check_inputs(
        self,
        motion: torch.Tensor,
        words: torch.Tensor,
        sentence: Optional[torch.Tensor],
    ) -> None:
        if motion.ndim != 3 or motion.size(-1) != self.latent_dim:
            raise ValueError(
                f"motion must be [B,T,{self.latent_dim}], got {tuple(motion.shape)}"
            )
        if words.ndim != 3 or words.size(-1) != self.text_latent_dim:
            raise ValueError(
                f"words must be [B,L,{self.text_latent_dim}], got "
                f"{tuple(words.shape)}"
            )
        if words.size(0) != motion.size(0):
            raise ValueError("motion and words must have the same batch size")
        if sentence is None:
            return
        if sentence.ndim not in (2, 3):
            raise ValueError(
                f"sentence must be [B,C] or [B,1,C], got {tuple(sentence.shape)}"
            )
        if sentence.size(0) != motion.size(0):
            raise ValueError("motion and sentence must have the same batch size")
        if sentence.size(-1) != self.text_latent_dim:
            raise ValueError(
                f"sentence last dim must be {self.text_latent_dim}, got "
                f"{sentence.size(-1)}"
            )
        if sentence.ndim == 3 and sentence.size(1) != 1:
            raise ValueError("3-D sentence input must have shape [B,1,C]")

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tensor.shape
        return (
            tensor.view(batch, length, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, heads, length, width = tensor.shape
        return (
            tensor.transpose(1, 2)
            .contiguous()
            .view(batch, length, heads * width)
        )

    def _graph_message_passing(self, q_heads: torch.Tensor) -> torch.Tensor:
        q_bthd = q_heads.permute(0, 2, 1, 3)
        aggregate = torch.einsum(
            "ij,btjd->btid", self.head_graph_adj, q_bthd
        )
        update = F.gelu(self.head_message(aggregate))
        gate = torch.sigmoid(self.graph_gate).permute(0, 2, 1, 3)
        output = self.head_norm(q_bthd + gate * self.dropout(update))
        return output.permute(0, 2, 1, 3).contiguous()

    def _to_lorentz(self, tangent: torch.Tensor) -> torch.Tensor:
        # Tangent vectors at the Lorentz origin have a zero time component.
        tangent = tangent.clone()
        tangent[..., :1] = 0.0
        max_norm = 1.0 / math.sqrt(max(self.c, 1e-5))
        norm = tangent.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        tangent = tangent * torch.clamp(max_norm / norm, max=1.0)
        return self.manifold.expmap0(tangent)

    def _lorentz_cost(
        self,
        q_lorentz: torch.Tensor,
        k_lorentz: torch.Tensor,
    ) -> torch.Tensor:
        inner = self.manifold.l_inner(
            q_lorentz.unsqueeze(3),
            k_lorentz.unsqueeze(2),
        )
        c_value = torch.as_tensor(
            self.c,
            device=inner.device,
            dtype=inner.dtype,
        )
        # Positive Lorentz chordal-distance surrogate.  The sign is important:
        # on the manifold <x,y>_L <= -c.
        distance_sq = (-2.0 * (c_value + inner)).clamp_min(self.eps)
        distance = torch.sqrt(distance_sq)
        distance = torch.nan_to_num(
            distance,
            nan=1e3,
            posinf=1e3,
            neginf=0.0,
        )
        return distance / self.cost_scale

    def _transport_plan(self, cost: torch.Tensor) -> torch.Tensor:
        """Balanced Sinkhorn in log space followed by row normalization."""
        _, _, motion_length, text_length = cost.shape
        log_kernel = -cost / self.ot_eps
        log_a = cost.new_full(
            (1, 1, motion_length),
            -math.log(motion_length),
        )
        log_b = cost.new_full(
            (1, 1, text_length),
            -math.log(text_length),
        )
        log_u = torch.zeros_like(cost[..., 0])
        log_v = torch.zeros_like(cost[..., 0, :])

        for _ in range(self.sinkhorn_iter):
            log_u = log_a - torch.logsumexp(
                log_kernel + log_v.unsqueeze(-2),
                dim=-1,
            )
            log_v = log_b - torch.logsumexp(
                log_kernel + log_u.unsqueeze(-1),
                dim=-2,
            )

        log_plan = (
            log_kernel
            + log_u.unsqueeze(-1)
            + log_v.unsqueeze(-2)
        )
        # Every motion token receives a convex combination of text values.
        plan = torch.softmax(log_plan, dim=-1)
        return torch.nan_to_num(plan, nan=0.0, posinf=0.0, neginf=0.0)

    def _semantic_attention(
        self,
        motion: torch.Tensor,
        words: torch.Tensor,
    ) -> torch.Tensor:
        q_heads = F.normalize(
            self._split_heads(self.semantic_q(self.q_norm(motion))),
            dim=-1,
        )
        k_heads = F.normalize(
            self._split_heads(self.semantic_k(self.cond_norm(words))),
            dim=-1,
        )
        v_heads = self._split_heads(self.semantic_v(self.cond_norm(words)))
        logits = torch.matmul(q_heads, k_heads.transpose(-1, -2))
        attention = F.softmax(logits / self.semantic_temperature, dim=-1)
        return torch.matmul(self.dropout(attention), v_heads)

    def _combine_local(
        self,
        ot_output: torch.Tensor,
        semantic_output: Optional[torch.Tensor],
        transport_plan: torch.Tensor,
    ) -> torch.Tensor:
        del transport_plan
        if semantic_output is None:
            return ot_output
        mix = torch.sigmoid(self.semantic_mix_logit)
        return (1.0 - mix) * ot_output + mix * semantic_output

    def _global_anchor(
        self,
        q_heads: torch.Tensor,
        sentence: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if sentence is None:
            return torch.zeros_like(q_heads)
        if sentence.ndim == 2:
            sentence = sentence.unsqueeze(1)
        global_heads = self._split_heads(
            self.global_proj(self.global_norm(sentence))
        )
        query_gate = torch.sigmoid(self.global_query_gate(q_heads))
        return query_gate * global_heads

    def _postprocess(
        self,
        fused_heads: torch.Tensor,
        motion: torch.Tensor,
    ) -> torch.Tensor:
        del motion
        delta = self.out_proj(self.out_norm(self._merge_heads(fused_heads)))
        return torch.sigmoid(self.delta_logit) * self.dropout(delta)

    def forward(
        self,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._check_inputs(
            input_tensor,
            condition_tensor,
            text_condition_tensor,
        )

        q_heads = self._split_heads(self.q_proj(self.q_norm(input_tensor)))
        q_heads = self._graph_message_passing(q_heads)

        normalized_words = self.cond_norm(condition_tensor)
        k_heads = self._split_heads(self.k_proj(normalized_words))
        v_heads = self._split_heads(self.v_proj(normalized_words))

        cost = self._lorentz_cost(
            self._to_lorentz(q_heads),
            self._to_lorentz(k_heads),
        )
        transport_plan = self._transport_plan(cost)
        ot_output = torch.matmul(self.dropout(transport_plan), v_heads)

        semantic_output = None
        if self.use_semantic_branch:
            semantic_output = self._semantic_attention(
                input_tensor,
                condition_tensor,
            )
        local_output = self._combine_local(
            ot_output,
            semantic_output,
            transport_plan,
        )

        global_output = self._global_anchor(
            q_heads,
            text_condition_tensor,
        )
        global_mix = torch.sigmoid(self.local_global_logit)
        fused_heads = (
            (1.0 - global_mix) * local_output
            + global_mix * global_output
        )
        return self._postprocess(fused_heads, input_tensor)


class PoincareCMHOTAttentionV20FIDV1(CTFHMV20FIDBase):
    """V1: corrected Lorentz cost + stable row-stochastic OT."""

    mechanism_name = "stable_ot"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            sinkhorn_iter=12,
            semantic_mix=None,
            global_mix=0.10,
            delta_scale=0.18,
            **kwargs,
        )


class PoincareCMHOTAttentionV20FIDV2(CTFHMV20FIDBase):
    """V2: Lorentz OT blended with Euclidean cosine semantic attention."""

    mechanism_name = "dual_geometry"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            sinkhorn_iter=12,
            semantic_mix=0.30,
            global_mix=0.12,
            delta_scale=0.20,
            **kwargs,
        )


class PoincareCMHOTAttentionV20FIDV3(CTFHMV20FIDBase):
    """V3: dual geometry plus learnable 0/1/2-hop body topology."""

    mechanism_name = "multiscale_topology"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            sinkhorn_iter=10,
            semantic_mix=0.25,
            global_mix=0.10,
            delta_scale=0.18,
            **kwargs,
        )
        two_hop = torch.matmul(self.head_graph_adj, self.head_graph_adj)
        two_hop = two_hop / two_hop.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("head_graph_adj_two_hop", two_hop)
        self.topology_logits = nn.Parameter(
            torch.tensor([math.log(0.20), math.log(0.55), math.log(0.25)])
        )

    def _graph_message_passing(self, q_heads: torch.Tensor) -> torch.Tensor:
        q_bthd = q_heads.permute(0, 2, 1, 3)
        one_hop = torch.einsum(
            "ij,btjd->btid", self.head_graph_adj, q_bthd
        )
        two_hop = torch.einsum(
            "ij,btjd->btid", self.head_graph_adj_two_hop, q_bthd
        )
        weights = F.softmax(self.topology_logits, dim=0)
        aggregate = (
            weights[0] * q_bthd
            + weights[1] * one_hop
            + weights[2] * two_hop
        )
        update = F.gelu(self.head_message(aggregate))
        gate = torch.sigmoid(self.graph_gate).permute(0, 2, 1, 3)
        output = self.head_norm(q_bthd + gate * self.dropout(update))
        return output.permute(0, 2, 1, 3).contiguous()


class PoincareCMHOTAttentionV20FIDV4(CTFHMV20FIDBase):
    """V4: sparse OT with entropy-conditioned semantic fallback."""

    mechanism_name = "entropy_sparse_ot"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            sinkhorn_iter=12,
            semantic_mix=0.20,
            global_mix=0.10,
            delta_scale=0.18,
            **kwargs,
        )
    def _transport_plan(self, cost: torch.Tensor) -> torch.Tensor:
        plan = super()._transport_plan(cost)
        keep = min(12, plan.size(-1))
        if keep == plan.size(-1):
            return plan
        indices = plan.topk(keep, dim=-1).indices
        mask = torch.zeros_like(plan, dtype=torch.bool)
        mask.scatter_(-1, indices, True)
        sparse_plan = plan.masked_fill(~mask, 0.0)
        return sparse_plan / sparse_plan.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-12)

    def _combine_local(
        self,
        ot_output: torch.Tensor,
        semantic_output: Optional[torch.Tensor],
        transport_plan: torch.Tensor,
    ) -> torch.Tensor:
        if semantic_output is None:
            return ot_output
        text_length = max(transport_plan.size(-1), 2)
        entropy = -(
            transport_plan.clamp_min(1e-12)
            * transport_plan.clamp_min(1e-12).log()
        ).sum(dim=-1, keepdim=True)
        normalized_entropy = entropy / math.log(text_length)
        floor = torch.sigmoid(self.semantic_mix_logit)
        semantic_mix = floor + (1.0 - floor) * normalized_entropy
        return (
            (1.0 - semantic_mix) * ot_output
            + semantic_mix * semantic_output
        )


class PoincareCMHOTAttentionV20FIDV5(CTFHMV20FIDBase):
    """V5: dual geometry with query gating and temporal motion smoothing."""

    mechanism_name = "motion_prior_gate"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            sinkhorn_iter=10,
            semantic_mix=0.30,
            global_mix=0.08,
            delta_scale=0.20,
            **kwargs,
        )
        self.motion_gate = nn.Linear(self.latent_dim, self.latent_dim)
        nn.init.zeros_(self.motion_gate.weight)
        nn.init.constant_(self.motion_gate.bias, _logit(0.65))

        self.temporal_smoother = nn.Conv1d(
            self.latent_dim,
            self.latent_dim,
            kernel_size=3,
            groups=self.latent_dim,
            bias=False,
        )
        with torch.no_grad():
            self.temporal_smoother.weight.zero_()
            self.temporal_smoother.weight[:, 0, 0] = 0.25
            self.temporal_smoother.weight[:, 0, 1] = 0.50
            self.temporal_smoother.weight[:, 0, 2] = 0.25
        self.smooth_logit = nn.Parameter(torch.tensor(_logit(0.15)))

    def _postprocess(
        self,
        fused_heads: torch.Tensor,
        motion: torch.Tensor,
    ) -> torch.Tensor:
        delta = self.out_proj(self.out_norm(self._merge_heads(fused_heads)))
        delta_channels = delta.transpose(1, 2)
        padded = F.pad(delta_channels, (1, 1), mode="replicate")
        smoothed = self.temporal_smoother(padded).transpose(1, 2)
        smooth_mix = torch.sigmoid(self.smooth_logit)
        delta = (1.0 - smooth_mix) * delta + smooth_mix * smoothed
        motion_gate = torch.sigmoid(self.motion_gate(self.q_norm(motion)))
        return (
            torch.sigmoid(self.delta_logit)
            * motion_gate
            * self.dropout(delta)
        )


__all__ = [
    "PoincareCMHOTAttentionV20FIDV1",
    "PoincareCMHOTAttentionV20FIDV2",
    "PoincareCMHOTAttentionV20FIDV3",
    "PoincareCMHOTAttentionV20FIDV4",
    "PoincareCMHOTAttentionV20FIDV5",
]
