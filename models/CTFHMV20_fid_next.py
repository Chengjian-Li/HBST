"""Ten conservative V20 attention mechanisms for the next FID sweep.

The first replacement-style FID variants changed the Lorentz cost, Sinkhorn
plan, and residual scale together and caused a large distribution shift.  The
five recovery variants showed that robust residual-energy control was the most
promising direction.  FIDV11--FIDV20 therefore preserve the trained V20
HGCN/Lorentz/OT attention and introduce ten distinct, bounded mechanisms on its
conditional attention residual.

The mechanisms target temporal jitter, frame/head energy outliers, bilateral
imbalance, topology discontinuity, uncertain text attention, and disagreement
with the motion query.  They add no trainable parameters or persistent buffers,
so their state dictionaries remain compatible with the original V20 model.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .CTFHMV20_fid_recovery import _R056CalibrationBase


def _temporal_lowpass(residual: torch.Tensor, mix: float) -> torch.Tensor:
    """Blend a residual with a length-preserving three-frame low-pass view."""
    if residual.size(1) <= 1 or mix <= 0.0:
        return residual
    channels_first = residual.transpose(1, 2)
    padded = F.pad(channels_first, (1, 1), mode="replicate")
    smooth = F.avg_pool1d(padded, kernel_size=3, stride=1).transpose(1, 2)
    return residual + mix * (smooth - residual)


def _query_temporal_keep(
    input_tensor: torch.Tensor,
    minimum_keep: float,
    maximum_keep: float,
) -> torch.Tensor:
    """Use local query variation to retain attention on active frames."""
    smooth_query = _temporal_lowpass(input_tensor, mix=1.0)
    detail_rms = (input_tensor - smooth_query).square().mean(
        dim=-1,
        keepdim=True,
    ).sqrt()
    reference = detail_rms.median(dim=1, keepdim=True).values
    salience = (detail_rms / (2.0 * reference).clamp_min(1e-6)).clamp(0.0, 1.0)
    return minimum_keep + (maximum_keep - minimum_keep) * salience


def _query_normalized_frame_energy(
    residual: torch.Tensor,
    input_tensor: torch.Tensor,
    base_keep: float,
    compression_strength: float,
) -> torch.Tensor:
    """Softly compress residual/query energy-ratio outliers over time."""
    frame_rms = residual.square().mean(dim=-1, keepdim=True).sqrt()
    query_rms = input_tensor.square().mean(dim=-1, keepdim=True).sqrt()
    energy_ratio = frame_rms / query_rms.clamp_min(1e-6)
    reference = energy_ratio.median(dim=1, keepdim=True).values
    excess = (energy_ratio / reference.clamp_min(1e-6)).clamp_min(1.0)
    scale = base_keep * excess.pow(-compression_strength)
    return scale * residual


def _soft_head_energy_compression(
    heads: torch.Tensor,
    cap_ratio: float,
    strength: float,
) -> torch.Tensor:
    """Power-compress head-energy excess instead of applying a hard cutoff."""
    head_rms = heads.square().mean(dim=-1, keepdim=True).sqrt()
    reference = head_rms.median(dim=2, keepdim=True).values
    excess = (head_rms / (cap_ratio * reference).clamp_min(1e-6)).clamp_min(1.0)
    scale = excess.pow(-strength)
    return scale * heads


def _topology_diffusion(
    heads: torch.Tensor,
    adjacency: torch.Tensor,
    mix: float,
) -> torch.Tensor:
    """Apply one bounded diffusion step over the physical body-head graph."""
    adjacency = adjacency.to(device=heads.device, dtype=heads.dtype)
    neighbor_view = torch.einsum("ij,btjd->btid", adjacency, heads)
    return heads + mix * (neighbor_view - heads)


def _token_entropy_keep(
    words: torch.Tensor,
    sentence: torch.Tensor | None,
    minimum_keep: float,
    maximum_keep: float,
    temperature: float,
) -> torch.Tensor:
    """Map normalized word-attention entropy to a conservative residual gate."""
    if sentence is None:
        anchor = words.mean(dim=1)
    else:
        anchor = sentence.reshape(
            sentence.size(0),
            -1,
            sentence.size(-1),
        ).mean(dim=1)

    scores = F.cosine_similarity(
        F.normalize(words, dim=-1),
        F.normalize(anchor, dim=-1).unsqueeze(1),
        dim=-1,
    )
    probabilities = F.softmax(scores / temperature, dim=-1)
    entropy = -(
        probabilities * probabilities.clamp_min(1e-8).log()
    ).sum(dim=-1)
    if words.size(1) > 1:
        entropy = entropy / math.log(words.size(1))
    else:
        entropy = torch.zeros_like(entropy)
    confidence = (1.0 - entropy).clamp(0.0, 1.0)
    return minimum_keep + (maximum_keep - minimum_keep) * confidence


class PoincareCMHOTAttentionV20FIDV11(_R056CalibrationBase):
    """Query-aware temporal attention: smooth residuals and gate inactive frames."""

    mechanism_name = "temporal_lowpass"

    def __init__(
        self,
        *args,
        temporal_mix: float = 0.035,
        minimum_keep: float = 0.970,
        maximum_keep: float = 0.995,
        **kwargs,
    ) -> None:
        if not 0.0 <= temporal_mix <= 1.0:
            raise ValueError("temporal_mix must be in [0, 1]")
        if not 0.0 < minimum_keep <= maximum_keep <= 1.0:
            raise ValueError("keep bounds must satisfy 0 < min <= max <= 1")
        super().__init__(*args, **kwargs)
        self.temporal_mix = float(temporal_mix)
        self.minimum_keep = float(minimum_keep)
        self.maximum_keep = float(maximum_keep)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del condition_tensor, text_condition_tensor
        residual = _temporal_lowpass(residual, self.temporal_mix)
        keep = _query_temporal_keep(
            input_tensor,
            self.minimum_keep,
            self.maximum_keep,
        )
        return keep.to(dtype=residual.dtype) * residual


class PoincareCMHOTAttentionV20FIDV12(_R056CalibrationBase):
    """Frame-energy attention: normalize residual energy by the motion query."""

    mechanism_name = "query_normalized_frame_energy"

    def __init__(
        self,
        *args,
        base_keep: float = 0.995,
        compression_strength: float = 0.25,
        **kwargs,
    ) -> None:
        if not 0.0 < base_keep <= 1.0:
            raise ValueError("base_keep must be in (0, 1]")
        if not 0.0 < compression_strength <= 1.0:
            raise ValueError("compression_strength must be in (0, 1]")
        super().__init__(*args, **kwargs)
        self.base_keep = float(base_keep)
        self.compression_strength = float(compression_strength)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del condition_tensor, text_condition_tensor
        return _query_normalized_frame_energy(
            residual,
            input_tensor,
            self.base_keep,
            self.compression_strength,
        )


class PoincareCMHOTAttentionV20FIDV13(_R056CalibrationBase):
    """Soft robust-head attention: smoothly compress high-energy body heads."""

    mechanism_name = "soft_head_energy"

    def __init__(
        self,
        *args,
        cap_ratio: float = 1.10,
        compression_strength: float = 0.35,
        **kwargs,
    ) -> None:
        if cap_ratio < 1.0:
            raise ValueError("cap_ratio must be at least 1")
        if not 0.0 < compression_strength <= 1.0:
            raise ValueError("compression_strength must be in (0, 1]")
        super().__init__(*args, **kwargs)
        self.cap_ratio = float(cap_ratio)
        self.compression_strength = float(compression_strength)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del input_tensor, condition_tensor, text_condition_tensor
        heads = self._split_heads(residual)
        calibrated = _soft_head_energy_compression(
            heads,
            self.cap_ratio,
            self.compression_strength,
        )
        return calibrated.reshape_as(residual)


class PoincareCMHOTAttentionV20FIDV14(_R056CalibrationBase):
    """Bilateral attention: mildly regularize left/right anti-symmetric energy."""

    mechanism_name = "bilateral_balance"
    _BILATERAL_PAIRS = ((3, 5), (4, 6), (7, 9), (8, 10))

    def __init__(self, *args, antisymmetric_keep: float = 0.985, **kwargs) -> None:
        if not 0.0 < antisymmetric_keep <= 1.0:
            raise ValueError("antisymmetric_keep must be in (0, 1]")
        super().__init__(*args, **kwargs)
        self.antisymmetric_keep = float(antisymmetric_keep)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del input_tensor, condition_tensor, text_condition_tensor
        heads = self._split_heads(residual)
        calibrated = heads.clone()
        for right, left in self._BILATERAL_PAIRS:
            center = 0.5 * (heads[:, :, right] + heads[:, :, left])
            calibrated[:, :, right] = center + self.antisymmetric_keep * (
                heads[:, :, right] - center
            )
            calibrated[:, :, left] = center + self.antisymmetric_keep * (
                heads[:, :, left] - center
            )
        return calibrated.reshape_as(residual)


class PoincareCMHOTAttentionV20FIDV15(_R056CalibrationBase):
    """Topology-diffusion attention: regularize discontinuous adjacent heads."""

    mechanism_name = "topology_diffusion"

    def __init__(self, *args, topology_mix: float = 0.025, **kwargs) -> None:
        if not 0.0 <= topology_mix <= 1.0:
            raise ValueError("topology_mix must be in [0, 1]")
        super().__init__(*args, **kwargs)
        self.topology_mix = float(topology_mix)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del input_tensor, condition_tensor, text_condition_tensor
        heads = self._split_heads(residual)
        calibrated = _topology_diffusion(
            heads,
            self.head_graph_adj,
            self.topology_mix,
        )
        return calibrated.reshape_as(residual)


class PoincareCMHOTAttentionV20FIDV16(_R056CalibrationBase):
    """Token-entropy attention: damp residuals for diffuse word alignment."""

    mechanism_name = "token_entropy_gate"

    def __init__(
        self,
        *args,
        minimum_keep: float = 0.960,
        maximum_keep: float = 0.995,
        entropy_temperature: float = 0.25,
        **kwargs,
    ) -> None:
        if not 0.0 < minimum_keep <= maximum_keep <= 1.0:
            raise ValueError("keep bounds must satisfy 0 < min <= max <= 1")
        if entropy_temperature <= 0.0:
            raise ValueError("entropy_temperature must be positive")
        super().__init__(*args, **kwargs)
        self.minimum_keep = float(minimum_keep)
        self.maximum_keep = float(maximum_keep)
        self.entropy_temperature = float(entropy_temperature)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del input_tensor
        keep = _token_entropy_keep(
            condition_tensor,
            text_condition_tensor,
            self.minimum_keep,
            self.maximum_keep,
            self.entropy_temperature,
        )
        return keep[:, None, None].to(dtype=residual.dtype) * residual


class PoincareCMHOTAttentionV20FIDV17(_R056CalibrationBase):
    """Motion-agreement attention: gate residuals by query/residual direction."""

    mechanism_name = "motion_agreement_gate"

    def __init__(
        self,
        *args,
        minimum_keep: float = 0.960,
        maximum_keep: float = 0.995,
        **kwargs,
    ) -> None:
        if not 0.0 < minimum_keep <= maximum_keep <= 1.0:
            raise ValueError("keep bounds must satisfy 0 < min <= max <= 1")
        super().__init__(*args, **kwargs)
        self.minimum_keep = float(minimum_keep)
        self.maximum_keep = float(maximum_keep)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del condition_tensor, text_condition_tensor
        agreement = 0.5 * (
            F.cosine_similarity(residual, input_tensor, dim=-1) + 1.0
        )
        keep = self.minimum_keep + (
            self.maximum_keep - self.minimum_keep
        ) * agreement.clamp(0.0, 1.0)
        return keep[:, :, None].to(dtype=residual.dtype) * residual


class PoincareCMHOTAttentionV20FIDV18(_R056CalibrationBase):
    """Temporal-energy attention: query gating plus normalized frame energy."""

    mechanism_name = "temporal_energy_hybrid"

    def __init__(
        self,
        *args,
        temporal_mix: float = 0.025,
        minimum_keep: float = 0.975,
        maximum_keep: float = 0.995,
        base_keep: float = 0.997,
        compression_strength: float = 0.20,
        **kwargs,
    ) -> None:
        if not 0.0 <= temporal_mix <= 1.0:
            raise ValueError("temporal_mix must be in [0, 1]")
        if not 0.0 < minimum_keep <= maximum_keep <= 1.0:
            raise ValueError("keep bounds must satisfy 0 < min <= max <= 1")
        if not 0.0 < base_keep <= 1.0:
            raise ValueError("base_keep must be in (0, 1]")
        if not 0.0 < compression_strength <= 1.0:
            raise ValueError("compression_strength must be in (0, 1]")
        super().__init__(*args, **kwargs)
        self.temporal_mix = float(temporal_mix)
        self.minimum_keep = float(minimum_keep)
        self.maximum_keep = float(maximum_keep)
        self.base_keep = float(base_keep)
        self.compression_strength = float(compression_strength)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del condition_tensor, text_condition_tensor
        residual = _temporal_lowpass(residual, self.temporal_mix)
        keep = _query_temporal_keep(
            input_tensor,
            self.minimum_keep,
            self.maximum_keep,
        )
        residual = keep.to(dtype=residual.dtype) * residual
        return _query_normalized_frame_energy(
            residual,
            input_tensor,
            self.base_keep,
            self.compression_strength,
        )


class PoincareCMHOTAttentionV20FIDV19(_R056CalibrationBase):
    """Topology-energy attention: diffuse neighbors then compress head outliers."""

    mechanism_name = "topology_energy_hybrid"

    def __init__(
        self,
        *args,
        topology_mix: float = 0.015,
        cap_ratio: float = 1.15,
        compression_strength: float = 0.25,
        **kwargs,
    ) -> None:
        if not 0.0 <= topology_mix <= 1.0:
            raise ValueError("topology_mix must be in [0, 1]")
        if cap_ratio < 1.0:
            raise ValueError("cap_ratio must be at least 1")
        if not 0.0 < compression_strength <= 1.0:
            raise ValueError("compression_strength must be in (0, 1]")
        super().__init__(*args, **kwargs)
        self.topology_mix = float(topology_mix)
        self.cap_ratio = float(cap_ratio)
        self.compression_strength = float(compression_strength)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del input_tensor, condition_tensor, text_condition_tensor
        heads = _topology_diffusion(
            self._split_heads(residual),
            self.head_graph_adj,
            self.topology_mix,
        )
        heads = _soft_head_energy_compression(
            heads,
            self.cap_ratio,
            self.compression_strength,
        )
        return heads.reshape_as(residual)


class PoincareCMHOTAttentionV20FIDV20(_R056CalibrationBase):
    """Semantic-energy attention: combine word certainty and robust head energy."""

    mechanism_name = "semantic_energy_hybrid"

    def __init__(
        self,
        *args,
        minimum_keep: float = 0.965,
        maximum_keep: float = 0.995,
        entropy_temperature: float = 0.25,
        cap_ratio: float = 1.20,
        compression_strength: float = 0.30,
        **kwargs,
    ) -> None:
        if not 0.0 < minimum_keep <= maximum_keep <= 1.0:
            raise ValueError("keep bounds must satisfy 0 < min <= max <= 1")
        if entropy_temperature <= 0.0:
            raise ValueError("entropy_temperature must be positive")
        if cap_ratio < 1.0:
            raise ValueError("cap_ratio must be at least 1")
        if not 0.0 < compression_strength <= 1.0:
            raise ValueError("compression_strength must be in (0, 1]")
        super().__init__(*args, **kwargs)
        self.minimum_keep = float(minimum_keep)
        self.maximum_keep = float(maximum_keep)
        self.entropy_temperature = float(entropy_temperature)
        self.cap_ratio = float(cap_ratio)
        self.compression_strength = float(compression_strength)

    def _calibrate(self, residual, input_tensor, condition_tensor, text_condition_tensor):
        del input_tensor
        keep = _token_entropy_keep(
            condition_tensor,
            text_condition_tensor,
            self.minimum_keep,
            self.maximum_keep,
            self.entropy_temperature,
        )
        heads = self._split_heads(residual)
        heads = _soft_head_energy_compression(
            heads,
            self.cap_ratio,
            self.compression_strength,
        )
        calibrated = keep[:, None, None, None].to(dtype=heads.dtype) * heads
        return calibrated.reshape_as(residual)


__all__ = [
    "PoincareCMHOTAttentionV20FIDV11",
    "PoincareCMHOTAttentionV20FIDV12",
    "PoincareCMHOTAttentionV20FIDV13",
    "PoincareCMHOTAttentionV20FIDV14",
    "PoincareCMHOTAttentionV20FIDV15",
    "PoincareCMHOTAttentionV20FIDV16",
    "PoincareCMHOTAttentionV20FIDV17",
    "PoincareCMHOTAttentionV20FIDV18",
    "PoincareCMHOTAttentionV20FIDV19",
    "PoincareCMHOTAttentionV20FIDV20",
]
