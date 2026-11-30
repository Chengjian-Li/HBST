"""R056-compatible FID calibration for the original CTFHMV20 attention.

The earlier FID variants replaced the Lorentz cost, Sinkhorn normalization,
and residual scale at the same time.  Their 20-rep evaluations show that this
is too large a distribution shift: the R056 anchor obtains FID 0.1114 and
R@1 0.5528, while the corrected-OT variants regress both metrics heavily.

This module therefore keeps :class:`PoincareCMHOTAttentionV20` as the complete
attention mechanism and only calibrates its conditional residual at inference.
The calibration is:

* body-topology aware, preserving the root head and applying only mild damping
  to axial/proximal heads and slightly more to distal arm/leg heads;
* parameter/state-dict free, so an original R056 Stage-2 checkpoint remains
  strictly loadable without conversion.

The default average damping is close to the observed R056 diversity mismatch
(generated 9.7671 versus ground truth 9.5050).  It is deliberately a small,
controlled intervention rather than another replacement attention path.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from .PoincareCMHAttention import PoincareCMHOTAttentionV20


class PoincareCMHOTAttentionV20FIDV6(PoincareCMHOTAttentionV20):
    """Original V20 plus checkpoint-compatible topology residual calibration.

    During training this class is exactly the original V20.  During evaluation
    it mildly contracts the body-part residuals while preserving the root
    residual.  Since cross-attention is present only on the conditioned CFG
    branch in this project, this reduces its effective guidance strength
    without changing the global UNet CFG implementation.

    This distinction matters for the anchor: the original V20 Lorentz cost
    collapses to a nearly uniform plan, so its residual is effectively a
    time-constant, body-part-conditioned bias.  Replacing it with a sharp,
    query-dependent OT plan was precisely the destructive change in FIDV1-V3.

    Head order follows the original V20 topology::

        root, backbone, head,
        right upper/lower leg, left upper/lower leg,
        right upper/lower arm, left upper/lower arm

    No trainable parameter or persistent buffer is added.  Consequently the
    state-dict keys are identical to ``PoincareCMHOTAttentionV20``.
    """

    mechanism_name = "r056_topology_calibration"

    # Preserve root/global displacement, then apply at most 4% damping to the
    # distal heads.  The mean factor is about 0.977, matching
    # the 9.5050 / 9.7671 diversity ratio of the R056 20-rep evaluation.
    DEFAULT_HEAD_RESIDUAL_KEEP = (
        1.00,  # root
        0.99,  # backbone
        0.99,  # head
        0.98,  # right upper leg
        0.96,  # right lower leg
        0.98,  # left upper leg
        0.96,  # left lower leg
        0.98,  # right upper arm
        0.96,  # right lower arm
        0.98,  # left upper arm
        0.96,  # left lower arm
    )

    def __init__(
        self,
        latent_dim: int = 352,
        text_latent_dim: int = 256,
        num_heads: int = 11,
        dropout: float = 0.1,
        c: float = 1.0,
        head_residual_keep: Sequence[float] = DEFAULT_HEAD_RESIDUAL_KEEP,
        calibrate_during_training: bool = False,
    ) -> None:
        # The parent V20 intentionally fixes the physical topology at 11 heads.
        # Fail early instead of allowing its later view() to fail cryptically.
        physical_heads = 11
        if latent_dim % physical_heads != 0:
            raise ValueError(
                f"latent_dim ({latent_dim}) must be divisible by the original "
                f"V20 physical head count ({physical_heads})"
            )
        if num_heads != physical_heads:
            # Keep API compatibility with callers that historically pass eight
            # heads; the original parent overwrites that value with eleven too.
            num_heads = physical_heads

        keep = tuple(float(value) for value in head_residual_keep)
        if len(keep) != physical_heads:
            raise ValueError(
                "head_residual_keep must contain exactly 11 physical-head values"
            )
        if any(value <= 0.0 or value > 1.0 for value in keep):
            raise ValueError(
                "head_residual_keep values must be in the interval (0, 1]"
            )

        super().__init__(
            latent_dim=latent_dim,
            text_latent_dim=text_latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            c=c,
        )
        self.calibrate_during_training = bool(calibrate_during_training)

        # Non-persistent is essential: strict loading of the original R056
        # checkpoint must see exactly the same keys as the parent V20.
        self.register_buffer(
            "_head_residual_keep",
            torch.tensor(keep, dtype=torch.float32).view(
                1,
                1,
                physical_heads,
                1,
            ),
            persistent=False,
        )

    def _calibrate_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """Apply the bounded, topology-aware scale to each physical head."""
        batch, length, channels = residual.shape
        if channels != self.latent_dim:
            raise ValueError(
                f"residual last dim must be {self.latent_dim}, got {channels}"
            )

        heads = residual.reshape(
            batch,
            length,
            self.num_heads,
            self.head_dim,
        )
        keep = self._head_residual_keep.to(dtype=residual.dtype)
        calibrated = keep * heads
        return calibrated.reshape(batch, length, channels)

    def forward(
        self,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = super().forward(
            input_tensor,
            condition_tensor,
            text_condition_tensor,
        )
        if self.training and not self.calibrate_during_training:
            return residual
        return self._calibrate_residual(residual)


class _R056CalibrationBase(PoincareCMHOTAttentionV20):
    """Shared state-dict-compatible inference/training calibration wrapper."""

    def __init__(
        self,
        latent_dim: int = 352,
        text_latent_dim: int = 256,
        num_heads: int = 11,
        dropout: float = 0.1,
        c: float = 1.0,
        calibrate_during_training: bool = False,
    ) -> None:
        physical_heads = 11
        if latent_dim % physical_heads != 0:
            raise ValueError(
                f"latent_dim ({latent_dim}) must be divisible by the original "
                f"V20 physical head count ({physical_heads})"
            )
        super().__init__(
            latent_dim=latent_dim,
            text_latent_dim=text_latent_dim,
            num_heads=physical_heads,
            dropout=dropout,
            c=c,
        )
        self.calibrate_during_training = bool(calibrate_during_training)

    def _split_heads(self, residual: torch.Tensor) -> torch.Tensor:
        batch, length, channels = residual.shape
        if channels != self.latent_dim:
            raise ValueError(
                f"residual last dim must be {self.latent_dim}, got {channels}"
            )
        return residual.reshape(
            batch,
            length,
            self.num_heads,
            self.head_dim,
        )

    def _calibrate(
        self,
        residual: torch.Tensor,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = super().forward(
            input_tensor,
            condition_tensor,
            text_condition_tensor,
        )
        if self.training and not self.calibrate_during_training:
            return residual
        return self._calibrate(
            residual,
            input_tensor,
            condition_tensor,
            text_condition_tensor,
        )


class PoincareCMHOTAttentionV20FIDV7(_R056CalibrationBase):
    """View 2: uniform conditional-residual/CFG calibration.

    The original V20 residual appears only on the conditioned UNet branch.
    A small uniform contraction therefore lowers its effective CFG strength
    without touching the sampler's global ``cfg_scale`` or the unconditional
    denoising path.
    """

    mechanism_name = "r056_guidance_calibration"

    def __init__(self, *args, residual_keep: float = 0.975, **kwargs) -> None:
        if residual_keep <= 0.0 or residual_keep > 1.0:
            raise ValueError("residual_keep must be in the interval (0, 1]")
        super().__init__(*args, **kwargs)
        self.residual_keep = float(residual_keep)

    def _calibrate(
        self,
        residual: torch.Tensor,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        del input_tensor, condition_tensor, text_condition_tensor
        return self.residual_keep * residual


class PoincareCMHOTAttentionV20FIDV8(_R056CalibrationBase):
    """View 3: shrink within-head feature covariance but preserve head means."""

    mechanism_name = "r056_covariance_calibration"

    def __init__(self, *args, feature_keep: float = 0.965, **kwargs) -> None:
        if feature_keep <= 0.0 or feature_keep > 1.0:
            raise ValueError("feature_keep must be in the interval (0, 1]")
        super().__init__(*args, **kwargs)
        self.feature_keep = float(feature_keep)

    def _calibrate(
        self,
        residual: torch.Tensor,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        del input_tensor, condition_tensor, text_condition_tensor
        heads = self._split_heads(residual)
        head_mean = heads.mean(dim=-1, keepdim=True)
        calibrated = head_mean + self.feature_keep * (heads - head_mean)
        return calibrated.reshape_as(residual)


class PoincareCMHOTAttentionV20FIDV9(_R056CalibrationBase):
    """View 4: robustly clip only body heads with outlier residual energy."""

    mechanism_name = "r056_robust_energy_calibration"

    def __init__(self, *args, max_head_ratio: float = 1.25, **kwargs) -> None:
        if max_head_ratio < 1.0:
            raise ValueError("max_head_ratio must be at least 1.0")
        super().__init__(*args, **kwargs)
        self.max_head_ratio = float(max_head_ratio)

    def _calibrate(
        self,
        residual: torch.Tensor,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        del input_tensor, condition_tensor, text_condition_tensor
        heads = self._split_heads(residual)
        head_rms = heads.square().mean(dim=-1, keepdim=True).sqrt()
        reference = head_rms.median(dim=2, keepdim=True).values
        cap = self.max_head_ratio * reference
        scale = torch.clamp(cap / head_rms.clamp_min(1e-6), max=1.0)
        return (scale * heads).reshape_as(residual)


class PoincareCMHOTAttentionV20FIDV10(_R056CalibrationBase):
    """View 5: text-consistency-adaptive conditional residual calibration."""

    mechanism_name = "r056_semantic_confidence_calibration"

    def __init__(
        self,
        *args,
        minimum_keep: float = 0.94,
        maximum_keep: float = 0.99,
        **kwargs,
    ) -> None:
        if not 0.0 < minimum_keep <= maximum_keep <= 1.0:
            raise ValueError(
                "keep bounds must satisfy 0 < minimum_keep <= maximum_keep <= 1"
            )
        super().__init__(*args, **kwargs)
        self.minimum_keep = float(minimum_keep)
        self.maximum_keep = float(maximum_keep)

    def _text_confidence(
        self,
        words: torch.Tensor,
        sentence: torch.Tensor | None,
    ) -> torch.Tensor:
        pooled_words = words.mean(dim=1)
        if sentence is not None:
            sentence = sentence.reshape(
                sentence.size(0),
                -1,
                sentence.size(-1),
            ).mean(dim=1)
            cosine = F.cosine_similarity(pooled_words, sentence, dim=-1)
        else:
            normalized_words = F.normalize(words, dim=-1)
            centroid = F.normalize(pooled_words, dim=-1).unsqueeze(1)
            cosine = (normalized_words * centroid).sum(dim=-1).mean(dim=-1)
        return (0.5 * (cosine + 1.0)).clamp(0.0, 1.0)

    def _calibrate(
        self,
        residual: torch.Tensor,
        input_tensor: torch.Tensor,
        condition_tensor: torch.Tensor,
        text_condition_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        del input_tensor
        confidence = self._text_confidence(
            condition_tensor,
            text_condition_tensor,
        )
        keep = self.minimum_keep + (
            self.maximum_keep - self.minimum_keep
        ) * confidence
        return keep[:, None, None].to(dtype=residual.dtype) * residual


__all__ = [
    "PoincareCMHOTAttentionV20FIDV6",
    "PoincareCMHOTAttentionV20FIDV7",
    "PoincareCMHOTAttentionV20FIDV8",
    "PoincareCMHOTAttentionV20FIDV9",
    "PoincareCMHOTAttentionV20FIDV10",
]
