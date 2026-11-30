"""Conservative, train-from-scratch refinements of V20 HGCN--Lorentz--OT.

The successful V20 path is preserved: 11 physical body-part heads, tangent
HGCN, Lorentz projection, local Sinkhorn OT, the global text anchor, and the
original output/gating distribution.  Each variant makes only a small change
inside attention and is intended to be trained independently.

The weak geometry terms are expressed in Sinkhorn-logit units.  For example,
a strength of 0.025 changes a kernel logit by at most 0.025; it does not
replace the original cost or rescale the V20 residual.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .PoincareCMHAttention import PoincareCMHOTAttentionV20


class _RefinedV20Attention(PoincareCMHOTAttentionV20):
    """V20 with bounded refinements inside, rather than after, attention."""

    mechanism_name = "stable_v20_control"
    geometry_strength = 0.0
    plan_softmax_mix = 0.0
    preserve_dropout_mass = False
    symmetric_topology_mix = 0.0
    learn_head_temperature = False
    global_gate_keep = 1.0
    graph_residual_keep = 1.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Alternative normalization of exactly the same physical skeleton.
        # Non-persistent keeps the trainable/checkpoint structure close to V20.
        raw_adj = (self.head_graph_adj > 0).to(self.head_graph_adj.dtype)
        degree = raw_adj.sum(dim=-1).clamp_min(1.0)
        inv_sqrt_degree = degree.rsqrt()
        symmetric_adj = (
            inv_sqrt_degree[:, None] * raw_adj * inv_sqrt_degree[None, :]
        )
        self.register_buffer(
            "head_graph_adj_symmetric", symmetric_adj, persistent=False
        )

        if self.learn_head_temperature:
            # Initialized exactly at 1 and bounded to a +/-5% change per head.
            self.head_temperature_delta = nn.Parameter(
                torch.zeros(1, self.num_heads, 1, 1)
            )

    def _graph_query(self, q_heads_t: torch.Tensor) -> torch.Tensor:
        graph_adj = self.head_graph_adj
        if self.symmetric_topology_mix > 0.0:
            beta = float(self.symmetric_topology_mix)
            graph_adj = (
                (1.0 - beta) * graph_adj
                + beta * self.head_graph_adj_symmetric
            )

        aggregate = torch.einsum(
            "ij,btjd->btid",
            graph_adj,
            q_heads_t.permute(0, 2, 1, 3),
        )
        graph_residual = F.gelu(
            self.head_graph_linear(aggregate.permute(0, 2, 1, 3))
        )
        return self.head_graph_norm(
            q_heads_t + float(self.graph_residual_keep) * graph_residual
        )

    def _prepare_query_input(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Extension point for conservative query-side refinements."""

        return input_tensor

    def _refine_local_values(self, values: torch.Tensor) -> torch.Tensor:
        """Extension point applied to tangent-space text values."""

        return values

    def _refine_local_aggregate(self, aggregate: torch.Tensor) -> torch.Tensor:
        """Extension point applied before V20's local/global fusion."""

        return aggregate

    def _bounded_geometry_signal(
        self,
        q_lh: torch.Tensor,
        k_lh: torch.Tensor,
    ) -> torch.Tensor:
        """Corrected Lorentz ordering normalized to [0, 1] per query row."""

        inner = self.manifold.l_inner(q_lh.unsqueeze(3), k_lh.unsqueeze(2))
        corrected_sq = (-2.0 * (self.curr_c + inner)).clamp_min(0.0)
        corrected = torch.sqrt(corrected_sq + self.eps)
        row_min = corrected.amin(dim=-1, keepdim=True)
        row_range = (
            corrected.amax(dim=-1, keepdim=True) - row_min
        ).clamp_min(1e-6)
        return ((corrected - row_min) / row_range).clamp(0.0, 1.0)

    def _refined_cost(
        self,
        q_lh: torch.Tensor,
        k_lh: torch.Tensor,
        ot_eps: torch.Tensor,
    ) -> torch.Tensor:
        # The original V20 distance remains the main cost.  The corrected
        # geometry is only a weak near-tie ordering signal.
        cost = self.get_lorentz_dist(q_lh, k_lh)
        if self.geometry_strength > 0.0:
            geometry = self._bounded_geometry_signal(q_lh, k_lh)
            cost = cost + (
                float(self.geometry_strength)
                * ot_eps.to(dtype=cost.dtype)
                * geometry.to(dtype=cost.dtype)
            )

        if self.learn_head_temperature:
            temperature = 1.0 + 0.05 * torch.tanh(
                self.head_temperature_delta
            )
            cost = cost / temperature.to(dtype=cost.dtype)
        return cost

    def _sinkhorn_alignment(self, cost, eps, max_iter=15):
        """Log-domain equivalent of V20's reciprocal Sinkhorn updates.

        This deliberately does not add uniform marginals or row-stochastic
        post-normalization: those distribution-changing alterations performed
        poorly in earlier runs.
        """

        original_dtype = cost.dtype
        log_kernel = -cost.float() / eps.float().clamp_min(1e-5)
        batch, heads, queries, keys = log_kernel.shape
        log_u = log_kernel.new_zeros(batch, heads, queries)
        log_v = log_kernel.new_zeros(batch, heads, keys)

        for _ in range(max_iter):
            log_u = -torch.logsumexp(
                log_kernel + log_v.unsqueeze(-2), dim=-1
            )
            log_v = -torch.logsumexp(
                log_kernel.transpose(-1, -2) + log_u.unsqueeze(-2),
                dim=-1,
            )

        log_plan = log_kernel + log_u.unsqueeze(-1) + log_v.unsqueeze(-2)
        plan = torch.exp(log_plan.clamp(min=-30.0, max=20.0))
        plan = torch.nan_to_num(plan, nan=0.0, posinf=0.0, neginf=0.0)
        return plan.to(dtype=original_dtype)

    def _refine_plan(
        self,
        plan: torch.Tensor,
        cost: torch.Tensor,
        ot_eps: torch.Tensor,
    ) -> torch.Tensor:
        if self.plan_softmax_mix <= 0.0:
            return plan

        # Preserve each OT row's mass; only token allocation is adjusted.
        row_mass = plan.sum(dim=-1, keepdim=True)
        soft_plan = F.softmax(
            -cost.float() / ot_eps.float().clamp_min(1e-5), dim=-1
        ).to(dtype=plan.dtype)
        soft_plan = soft_plan * row_mass
        beta = float(self.plan_softmax_mix)
        return (1.0 - beta) * plan + beta * soft_plan

    def _drop_plan(self, plan: torch.Tensor) -> torch.Tensor:
        dropped = self.dropout(plan)
        if not self.preserve_dropout_mass or not self.training:
            return dropped

        original_mass = plan.sum(dim=-1, keepdim=True)
        dropped_mass = dropped.sum(dim=-1, keepdim=True)
        scale = original_mass / dropped_mass.clamp_min(1e-8)
        return torch.where(dropped_mass > 1e-8, dropped * scale, plan)

    def forward(
        self,
        input_tensor,
        condition_tensor,
        text_condition_tensor=None,
    ):
        batch, frames, _ = input_tensor.shape

        # 1. Original 11-part tangent HGCN and Lorentz query projection.
        query_input = self._prepare_query_input(input_tensor)
        q_e = self.q_linear(self.layer_norm_q(query_input))
        q_heads_t = q_e.view(
            batch, frames, self.num_heads, self.head_dim
        ).transpose(1, 2)
        q_heads_t = self._graph_query(q_heads_t)
        q_lh = self.to_lorentz_heads(
            q_heads_t.transpose(1, 2).reshape(batch, frames, -1),
            batch,
            frames,
        )

        # 2. Original local text key/value path.
        norm_cond = self.layer_norm_t(condition_tensor)
        text_tokens = norm_cond.size(1)
        k_local_lh = self.to_lorentz_heads(
            self.k_linear(norm_cond), batch, text_tokens
        )
        v_local_lh = self.to_lorentz_heads(
            self.v_linear(norm_cond), batch, text_tokens
        )
        v_local_eh = self._refine_local_values(
            self.manifold.logmap0(v_local_lh)
        )

        # 3. V20 OT alignment with only the selected bounded refinement.
        ot_eps = F.softplus(self.ot_eps) + 1e-5
        cost = self._refined_cost(q_lh, k_local_lh, ot_eps)
        ot_plan = self._sinkhorn_alignment(cost, eps=ot_eps)
        ot_plan = self._refine_plan(ot_plan, cost, ot_eps)
        agg_local_eh = torch.matmul(
            self._drop_plan(ot_plan) * frames, v_local_eh
        )
        agg_local_eh = self._refine_local_aggregate(agg_local_eh)

        # 4. Original global text anchor path.
        agg_global_eh = torch.zeros_like(agg_local_eh)
        if text_condition_tensor is not None:
            global_e = self.global_anchor_map(
                self.layer_norm_t(text_condition_tensor)
            ).unsqueeze(1)
            k_global_lh = self.to_lorentz_heads(global_e, batch, 1)
            dist_global = self.get_lorentz_dist(q_lh, k_global_lh)
            attn_global = F.softmax(
                -dist_global / (self.tau * (self.head_dim ** 0.5)),
                dim=-2,
            )
            v_global_eh = self.manifold.logmap0(k_global_lh)
            agg_global_eh = attn_global * v_global_eh

        # 5. Original fusion and output distribution.
        gate = torch.sigmoid(self.alpha) * float(self.global_gate_keep)
        combined_eh = (
            (1.0 - gate) * agg_local_eh + gate * agg_global_eh
        )
        output = combined_eh.transpose(1, 2).contiguous().view(
            batch, frames, self.latent_dim
        )
        return self.out_projection(self.tangent_norm(output))


class PoincareCMHOTAttentionV20FIDV21(_RefinedV20Attention):
    """Control: V20 attention with stable log-Sinkhorn only."""

    mechanism_name = "stable_log_sinkhorn"


class PoincareCMHOTAttentionV20FIDV22(_RefinedV20Attention):
    """Add a 1% logit-range Lorentz tie-breaker."""

    mechanism_name = "geometry_bias_001"
    geometry_strength = 0.010


class PoincareCMHOTAttentionV20FIDV23(_RefinedV20Attention):
    """Add a 2.5% logit-range Lorentz tie-breaker."""

    mechanism_name = "geometry_bias_0025"
    geometry_strength = 0.025


class PoincareCMHOTAttentionV20FIDV24(_RefinedV20Attention):
    """Add a 5% logit-range Lorentz tie-breaker."""

    mechanism_name = "geometry_bias_005"
    geometry_strength = 0.050


class PoincareCMHOTAttentionV20FIDV25(_RefinedV20Attention):
    """2.5% geometry plus a 2.5% mass-matched softmax plan."""

    mechanism_name = "geometry_plan_blend_0025"
    geometry_strength = 0.025
    plan_softmax_mix = 0.025


class PoincareCMHOTAttentionV20FIDV26(_RefinedV20Attention):
    """2.5% geometry plus a 5% mass-matched softmax plan."""

    mechanism_name = "geometry_plan_blend_005"
    geometry_strength = 0.025
    plan_softmax_mix = 0.050


class PoincareCMHOTAttentionV20FIDV27(_RefinedV20Attention):
    """2.5% geometry and training-time OT row-mass preservation."""

    mechanism_name = "geometry_mass_preserving_dropout"
    geometry_strength = 0.025
    preserve_dropout_mass = True


class PoincareCMHOTAttentionV20FIDV28(_RefinedV20Attention):
    """2.5% geometry plus 5% degree-symmetric topology propagation."""

    mechanism_name = "geometry_symmetric_topology"
    geometry_strength = 0.025
    symmetric_topology_mix = 0.050


class PoincareCMHOTAttentionV20FIDV29(_RefinedV20Attention):
    """2.5% geometry plus bounded learned per-body-part temperatures."""

    mechanism_name = "geometry_head_temperature"
    geometry_strength = 0.025
    learn_head_temperature = True


class PoincareCMHOTAttentionV20FIDV30(_RefinedV20Attention):
    """Conservative joint candidate composed from the smallest refinements."""

    mechanism_name = "conservative_joint_refinement"
    geometry_strength = 0.025
    plan_softmax_mix = 0.025
    preserve_dropout_mass = True
    symmetric_topology_mix = 0.050
    learn_head_temperature = True
    global_gate_keep = 0.980


__all__ = [
    "PoincareCMHOTAttentionV20FIDV21",
    "PoincareCMHOTAttentionV20FIDV22",
    "PoincareCMHOTAttentionV20FIDV23",
    "PoincareCMHOTAttentionV20FIDV24",
    "PoincareCMHOTAttentionV20FIDV25",
    "PoincareCMHOTAttentionV20FIDV26",
    "PoincareCMHOTAttentionV20FIDV27",
    "PoincareCMHOTAttentionV20FIDV28",
    "PoincareCMHOTAttentionV20FIDV29",
    "PoincareCMHOTAttentionV20FIDV30",
]
