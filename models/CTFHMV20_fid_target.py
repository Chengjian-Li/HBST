"""V31--V40: low-variance V20 attention candidates targeting FID < 0.10.

V21's stable reciprocal Log-Sinkhorn reached an interim 13-rep FID mean of
0.0955.  These candidates keep that solver and preserve V20's 11-part HGCN,
Lorentz projection, OT mass convention, global anchor, and output structure.
They modify training-time attention variance or very weak internal allocation;
none is a post-hoc calibration of an already trained Stage-2 checkpoint.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .CTFHMV20_fid_refined import _RefinedV20Attention


class _FIDTargetV20Attention(_RefinedV20Attention):
    """Stable V20 with bounded low-variance attention extension points."""

    attention_dropout_p = None
    mass_preserving_dropout = False
    value_contrast_keep = 1.0
    plan_uniform_mix = 0.0
    plan_head_consensus_mix = 0.0
    query_temporal_mix = 0.0
    learn_local_head_gain = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.learn_local_head_gain:
            # Initialized at exactly one.  Normalization below keeps the mean
            # local energy unchanged while allowing +/-2.5% body-part balance.
            self.local_head_gain_delta = nn.Parameter(
                torch.zeros(1, self.num_heads, 1, 1)
            )

    def _prepare_query_input(self, input_tensor: torch.Tensor) -> torch.Tensor:
        beta = float(self.query_temporal_mix)
        if beta <= 0.0 or input_tensor.size(1) < 2:
            return input_tensor

        left = torch.cat(
            (input_tensor[:, :1], input_tensor[:, :-1]), dim=1
        )
        right = torch.cat(
            (input_tensor[:, 1:], input_tensor[:, -1:]), dim=1
        )
        neighbor_mean = 0.5 * (left + right)
        return (1.0 - beta) * input_tensor + beta * neighbor_mean

    def _refine_local_values(self, values: torch.Tensor) -> torch.Tensor:
        keep = float(self.value_contrast_keep)
        if keep >= 1.0:
            return values

        token_mean = values.mean(dim=-2, keepdim=True)
        return token_mean + keep * (values - token_mean)

    def _refine_plan(self, plan, cost, ot_eps):
        plan = super()._refine_plan(plan, cost, ot_eps)
        row_mass = plan.sum(dim=-1, keepdim=True)

        uniform_beta = float(self.plan_uniform_mix)
        if uniform_beta > 0.0:
            uniform = row_mass / float(plan.size(-1))
            plan = (1.0 - uniform_beta) * plan + uniform_beta * uniform

        consensus_beta = float(self.plan_head_consensus_mix)
        if consensus_beta > 0.0:
            # Preserve the mass of each head/query row while borrowing only
            # token proportions from the cross-body consensus.
            proportions = plan / row_mass.clamp_min(1e-8)
            consensus = proportions.mean(dim=1, keepdim=True)
            consensus = consensus * row_mass
            plan = (
                (1.0 - consensus_beta) * plan
                + consensus_beta * consensus
            )
        return plan

    def _drop_plan(self, plan: torch.Tensor) -> torch.Tensor:
        dropout_p = self.attention_dropout_p
        if dropout_p is None:
            dropped = self.dropout(plan)
        else:
            dropped = F.dropout(
                plan,
                p=float(dropout_p),
                training=self.training,
            )

        if not self.mass_preserving_dropout or not self.training:
            return dropped

        original_mass = plan.sum(dim=-1, keepdim=True)
        dropped_mass = dropped.sum(dim=-1, keepdim=True)
        scale = original_mass / dropped_mass.clamp_min(1e-8)
        return torch.where(dropped_mass > 1e-8, dropped * scale, plan)

    def _refine_local_aggregate(self, aggregate: torch.Tensor) -> torch.Tensor:
        if not self.learn_local_head_gain:
            return aggregate

        gain = 1.0 + 0.025 * torch.tanh(self.local_head_gain_delta)
        gain = gain / gain.mean(dim=1, keepdim=True).clamp_min(1e-6)
        return aggregate * gain.to(dtype=aggregate.dtype)


class PoincareCMHOTAttentionV20FIDV31(_FIDTargetV20Attention):
    """Keep the original p=0.10 dropout but preserve every OT row's mass."""

    mechanism_name = "stable_mass_preserving_dropout_p010"
    mass_preserving_dropout = True


class PoincareCMHOTAttentionV20FIDV32(_FIDTargetV20Attention):
    """Mass-preserving OT dropout reduced from 0.10 to 0.075."""

    mechanism_name = "stable_mass_preserving_dropout_p0075"
    attention_dropout_p = 0.075
    mass_preserving_dropout = True


class PoincareCMHOTAttentionV20FIDV33(_FIDTargetV20Attention):
    """Mass-preserving OT dropout reduced from 0.10 to 0.05."""

    mechanism_name = "stable_mass_preserving_dropout_p005"
    attention_dropout_p = 0.050
    mass_preserving_dropout = True


class PoincareCMHOTAttentionV20FIDV34(_FIDTargetV20Attention):
    """Shrink token-value deviations by only 0.5% before OT aggregation."""

    mechanism_name = "stable_value_contrast_keep_0995"
    value_contrast_keep = 0.995


class PoincareCMHOTAttentionV20FIDV35(_FIDTargetV20Attention):
    """Shrink token-value deviations by 1% before OT aggregation."""

    mechanism_name = "stable_value_contrast_keep_099"
    value_contrast_keep = 0.990


class PoincareCMHOTAttentionV20FIDV36(_FIDTargetV20Attention):
    """Weak geometry plus 2.5% cross-body agreement of transport plans."""

    mechanism_name = "weak_geometry_head_plan_consensus"
    geometry_strength = 0.005
    plan_head_consensus_mix = 0.025


class PoincareCMHOTAttentionV20FIDV37(_FIDTargetV20Attention):
    """Weak geometry plus a 2.5% temporal-neighbor query prior."""

    mechanism_name = "weak_geometry_temporal_query_prior"
    geometry_strength = 0.005
    query_temporal_mix = 0.025


class PoincareCMHOTAttentionV20FIDV38(_FIDTargetV20Attention):
    """Weak geometry with the tangent HGCN residual damped by 2%."""

    mechanism_name = "weak_geometry_graph_residual_damping"
    geometry_strength = 0.005
    graph_residual_keep = 0.980


class PoincareCMHOTAttentionV20FIDV39(_FIDTargetV20Attention):
    """Learn bounded body-part gains without changing mean local energy."""

    mechanism_name = "stable_bounded_local_head_gain"
    learn_local_head_gain = True


class PoincareCMHOTAttentionV20FIDV40(_FIDTargetV20Attention):
    """Low-variance joint candidate, still close to the measured V21 path."""

    mechanism_name = "stable_low_variance_joint"
    attention_dropout_p = 0.050
    mass_preserving_dropout = True
    value_contrast_keep = 0.995
    global_gate_keep = 0.990


__all__ = [
    "PoincareCMHOTAttentionV20FIDV31",
    "PoincareCMHOTAttentionV20FIDV32",
    "PoincareCMHOTAttentionV20FIDV33",
    "PoincareCMHOTAttentionV20FIDV34",
    "PoincareCMHOTAttentionV20FIDV35",
    "PoincareCMHOTAttentionV20FIDV36",
    "PoincareCMHOTAttentionV20FIDV37",
    "PoincareCMHOTAttentionV20FIDV38",
    "PoincareCMHOTAttentionV20FIDV39",
    "PoincareCMHOTAttentionV20FIDV40",
]
