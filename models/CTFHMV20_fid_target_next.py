"""V41--V50: ultra-conservative V20 attention candidates.

The candidates keep V21's stable log-domain reciprocal Sinkhorn solver and
V20's 11-part HGCN, Lorentz projection, global anchor, and output layout.  Each
single-mechanism candidate changes only a small amount of training variance or
OT token allocation.  Every plan refinement explicitly preserves each
head/query row's original transport mass.
"""

from __future__ import annotations

import torch

from .CTFHMV20_fid_target import _FIDTargetV20Attention


class _FIDTargetNextV20Attention(_FIDTargetV20Attention):
    """V20 target base with a bounded, row-mass-preserving plan power."""

    plan_power = 1.0

    def _refine_plan(self, plan, cost, ot_eps):
        plan = super()._refine_plan(plan, cost, ot_eps)
        power = float(self.plan_power)
        if abs(power - 1.0) < 1e-12:
            return plan

        original_dtype = plan.dtype
        plan_float = plan.float()
        row_mass = plan_float.sum(dim=-1, keepdim=True)
        proportions = plan_float / row_mass.clamp_min(1e-8)
        powered = proportions.clamp_min(1e-12).pow(power)
        powered = powered / powered.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        refined = powered * row_mass
        refined = torch.where(row_mass > 1e-8, refined, plan_float)
        refined = torch.nan_to_num(refined, nan=0.0, posinf=0.0, neginf=0.0)
        return refined.to(dtype=original_dtype)


class PoincareCMHOTAttentionV20FIDV41(_FIDTargetNextV20Attention):
    """Use 2.5% attention dropout and restore each OT row's mass."""

    mechanism_name = "stable_mass_preserving_dropout_p0025"
    attention_dropout_p = 0.025
    mass_preserving_dropout = True


class PoincareCMHOTAttentionV20FIDV42(_FIDTargetNextV20Attention):
    """Remove attention-plan dropout for deterministic local aggregation."""

    mechanism_name = "stable_deterministic_ot_plan"
    attention_dropout_p = 0.0


class PoincareCMHOTAttentionV20FIDV43(_FIDTargetNextV20Attention):
    """Shrink tangent text-value deviations by only 0.25%."""

    mechanism_name = "stable_value_contrast_keep_09975"
    value_contrast_keep = 0.9975


class PoincareCMHOTAttentionV20FIDV44(_FIDTargetNextV20Attention):
    """Flatten within-row OT proportions with a conservative power of 0.985."""

    mechanism_name = "stable_plan_power_0985"
    plan_power = 0.985


class PoincareCMHOTAttentionV20FIDV45(_FIDTargetNextV20Attention):
    """Sharpen within-row OT proportions with a conservative power of 1.015."""

    mechanism_name = "stable_plan_power_1015"
    plan_power = 1.015


class PoincareCMHOTAttentionV20FIDV46(_FIDTargetNextV20Attention):
    """Mix 1.25% uniform token allocation while preserving OT row mass."""

    mechanism_name = "stable_uniform_plan_mix_00125"
    plan_uniform_mix = 0.0125


class PoincareCMHOTAttentionV20FIDV47(_FIDTargetNextV20Attention):
    """Borrow 1.25% token proportions from the cross-body plan consensus."""

    mechanism_name = "stable_head_consensus_mix_00125"
    plan_head_consensus_mix = 0.0125


class PoincareCMHOTAttentionV20FIDV48(_FIDTargetNextV20Attention):
    """Blend 1.25% immediate temporal neighbors into each motion query."""

    mechanism_name = "stable_temporal_query_mix_00125"
    query_temporal_mix = 0.0125


class PoincareCMHOTAttentionV20FIDV49(_FIDTargetNextV20Attention):
    """Blend 2.5% degree-symmetric skeleton propagation into the HGCN."""

    mechanism_name = "stable_symmetric_topology_mix_0025"
    symmetric_topology_mix = 0.025


class PoincareCMHOTAttentionV20FIDV50(_FIDTargetNextV20Attention):
    """Joint candidate composed only from the smallest low-variance changes."""

    mechanism_name = "stable_ultralow_variance_joint"
    attention_dropout_p = 0.025
    mass_preserving_dropout = True
    value_contrast_keep = 0.9975
    plan_power = 0.985
    plan_head_consensus_mix = 0.0125
    query_temporal_mix = 0.0125
    symmetric_topology_mix = 0.025
    global_gate_keep = 0.995


__all__ = [
    "PoincareCMHOTAttentionV20FIDV41",
    "PoincareCMHOTAttentionV20FIDV42",
    "PoincareCMHOTAttentionV20FIDV43",
    "PoincareCMHOTAttentionV20FIDV44",
    "PoincareCMHOTAttentionV20FIDV45",
    "PoincareCMHOTAttentionV20FIDV46",
    "PoincareCMHOTAttentionV20FIDV47",
    "PoincareCMHOTAttentionV20FIDV48",
    "PoincareCMHOTAttentionV20FIDV49",
    "PoincareCMHOTAttentionV20FIDV50",
]
