"""
med_granite_vision — Granite Vision with a swapped medical CLIP vision encoder.

Architecture (Option B — lightweight):
    medical CLIP vision encoder (frozen)
        → trainable linear DimAdapter (clip_dim → granite_hidden_dim)
        → Granite Vision multi_modal_projector (frozen or trainable)
        → Granite Vision LLM decoder (LoRA applied)

The swap is achieved by replacing model.vision_tower with a
CLIPVisionTowerWrapper that accepts CLIP-preprocessed pixel_values.

Usage::

    from med_granite_vision import build_med_granite_vision
    model, processor, clip_processor = build_med_granite_vision(
        clip_encoder_id="microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        clip_out_dim=512,
    )
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForVision2Seq, AutoProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling

GRANITE_VISION_ID = "ibm-granite/granite-vision-3.2-2b"
# SigLIP hidden size used inside Granite Vision's LlavaNext projector.
GRANITE_SIGLIP_HIDDEN_SIZE = 1152


class DimAdapter(nn.Module):
    """Single-layer linear projection to bridge encoder output dim to the
    expected hidden dim of Granite Vision's multi_modal_projector."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=True)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class CLIPVisionTowerWrapper(nn.Module):
    """
    Drop-in replacement for Granite Vision's SigLIP vision tower.

    Runs a medical CLIP vision model and adapts its output dimensionality to
    match what Granite Vision's multi_modal_projector expects.

    Args:
        clip_encoder: Loaded ``AutoModel`` with a ``vision_model`` sub-module.
        dim_adapter:  :class:`DimAdapter` instance (trainable).
    """

    def __init__(
        self,
        clip_encoder: nn.Module,
        dim_adapter: DimAdapter,
        clip_image_size: int = 224,
        target_spatial: int = 27,
    ) -> None:
        super().__init__()
        self.clip_encoder = clip_encoder
        self.dim_adapter = dim_adapter
        self.clip_image_size = clip_image_size
        # Spatial grid size expected by LLaVA-Next's pack_image_features.
        # Siglip in Granite Vision uses image_size=384, patch_size=14 → 27×27.
        self.target_spatial = target_spatial

    def forward(
        self,
        pixel_values: torch.Tensor,
        output_hidden_states: bool = False,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        # CLIP encoder is loaded in float32 — always run it in float32.
        # Granite Vision's processor outputs images at its native resolution
        # (e.g. 384×384), but CLIP-family encoders typically expect 224×224.
        # Resize here so the wrapper is resolution-agnostic.
        pv = pixel_values.float()  # float32 for CLIP; handles bf16 train and fp32 infer
        if pv.shape[-1] != self.clip_image_size:
            pv = F.interpolate(
                pv,
                size=(self.clip_image_size, self.clip_image_size),
                mode="bilinear",
                align_corners=False,
            )
        with torch.no_grad():
            clip_out = self.clip_encoder.vision_model(pixel_values=pv)

        features = clip_out.last_hidden_state  # [B, N, clip_dim]  float32

        # Cast to the adapter's dtype (bfloat16 via dim_adapter.to(model_dtype)
        # at build time). Guarantees wrapper output matches multi_modal_projector
        # regardless of whether pixel_values arrived as bf16 (training, autocast) or
        # fp32 (inference; .to(device) does NOT cast dtype).
        adapter_dtype = next(self.dim_adapter.parameters()).dtype
        adapted = self.dim_adapter(
            features.to(adapter_dtype)
        )  # [B, N, granite_hidden_dim]

        # Granite Vision uses Siglip which has NO CLS token — it returns exactly
        # target_spatial^2 tokens (e.g. 729 = 27×27).  Granite's config sets
        # vision_feature_select_strategy="full", so ALL returned tokens are used.
        # CLIP has a CLS token at index 0, which we must drop before upsampling so that
        # we also return exactly target_spatial^2 tokens, matching Siglip's format.
        patch_tokens = adapted[:, 1:, :]  # [B, NP, D]  — skip CLS
        B, NP, D = patch_tokens.shape
        clip_spatial = int(NP**0.5)  # e.g. 7 for ViT-B/32, 14 for ViT-B/16
        if clip_spatial != self.target_spatial:
            # [B, NP, D] → [B, D, clip_spatial, clip_spatial]
            patch_tokens = patch_tokens.reshape(
                B, clip_spatial, clip_spatial, D
            ).permute(0, 3, 1, 2)
            patch_tokens = F.interpolate(
                patch_tokens,
                size=(self.target_spatial, self.target_spatial),
                mode="bilinear",
                align_corners=False,
            )
            # [B, D, target, target] → [B, target^2, D]
            patch_tokens = patch_tokens.permute(0, 2, 3, 1).reshape(
                B, self.target_spatial * self.target_spatial, D
            )
        # patch_tokens: [B, target_spatial^2, D] in adapter_dtype (bfloat16)
        # — shape and dtype both match what Siglip would have returned.

        # Return 27 copies so all vision_feature_layer indices ([-24,-20,-12,-1]) are
        # valid.
        hidden_states = (patch_tokens,) * 27 if output_hidden_states else None
        return BaseModelOutputWithPooling(
            last_hidden_state=patch_tokens,
            pooler_output=patch_tokens.mean(dim=1),  # mean-pool like Siglip
            hidden_states=hidden_states,
        )


def build_med_granite_vision(
    clip_encoder_id: str,
    clip_out_dim: int,
    granite_vision_id: str = GRANITE_VISION_ID,
    granite_hidden_dim: int = GRANITE_SIGLIP_HIDDEN_SIZE,
    freeze_projector: bool = False,
) -> tuple:
    """
    Load Granite Vision and replace its SigLIP vision tower with a medical
    CLIP encoder + :class:`DimAdapter`.

    Args:
        clip_encoder_id:   HuggingFace model ID for the medical CLIP encoder
                           (e.g.
                           ``microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224``).
        clip_out_dim:      Output hidden size of the CLIP vision model
                           (512 for ViT-B/16 CLIP variants).
        granite_vision_id: HuggingFace model ID for Granite Vision.
        granite_hidden_dim: Hidden dim expected by Granite Vision's projector
                            (1152 for SigLIP-SO400M-384 used in Granite Vision 3.2).
        freeze_projector:  If ``True``, also freeze ``multi_modal_projector`` so
                           only :class:`DimAdapter` (+ any LoRA on LLM) is trained.

    Returns:
        ``(model, granite_processor, clip_processor)`` where:

        * ``model`` — ``AutoModelForVision2Seq`` with vision tower replaced.
        * ``granite_processor`` — used for text tokenisation and image-token layout.
        * ``clip_processor`` — used to preprocess raw images for the CLIP encoder.
    """
    # --- Load base Granite Vision ---
    granite_processor = AutoProcessor.from_pretrained(granite_vision_id)
    model = AutoModelForVision2Seq.from_pretrained(
        granite_vision_id, torch_dtype="auto"
    )

    # --- Load medical CLIP encoder ---
    clip_encoder = AutoModel.from_pretrained(clip_encoder_id, trust_remote_code=True)
    clip_encoder.requires_grad_(False)  # Freeze CLIP
    clip_processor = AutoProcessor.from_pretrained(
        clip_encoder_id, trust_remote_code=True
    )

    # --- Build dim adapter (only trainable component besides LoRA) ---
    # Prefer the actual hidden_size reported by the model over the config value.
    # Standard CLIPModel ViT-B backbones have last_hidden_state with hidden_size=768,
    # but the config yaml may carry out_dim=512 (the projected embedding size).
    # Auto-detect here so DimAdapter always matches the actual feature dimension.
    try:
        clip_feature_dim = clip_encoder.config.vision_config.hidden_size
    except AttributeError:
        clip_feature_dim = clip_out_dim  # fallback for custom trust_remote_code models
    dim_adapter = DimAdapter(clip_feature_dim, granite_hidden_dim)
    # Cast adapter to the model's dtype (bfloat16 with torch_dtype="auto") so the
    # wrapper always outputs bfloat16, matching multi_modal_projector, whether
    # pixel_values arrive as bfloat16 (training) or float32 (inference from processor).
    dim_adapter = dim_adapter.to(dtype=next(model.parameters()).dtype)

    # --- Resolve CLIP image size from encoder config ---
    try:
        clip_image_size = clip_encoder.config.vision_config.image_size
    except AttributeError:
        clip_image_size = 224  # safe default for all CLIP ViT variants

    # --- Compute the spatial grid the original Siglip tower would have produced ---
    # LLaVA-Next's pack_image_features uses:
    #   height = width = vision_config.image_size // vision_config.patch_size
    # We must upsample CLIP's patch tokens to this same grid.
    try:
        target_spatial = (
            model.config.vision_config.image_size
            // model.config.vision_config.patch_size
        )
    except AttributeError:
        target_spatial = 27  # Siglip-SO400M-384 in Granite Vision 3.x uses 27

    # --- Replace vision tower ---
    # NOTE: vision_tower is a @property on LlavaNextForConditionalGeneration that
    # delegates to model.model.vision_tower.  Setting it on the outer model only
    # populates model._modules without changing what the property getter returns,
    # which would cause PEFT's get_submodule traversal to fail.  We must set it on
    # the inner LlavaNextModel where the attribute is a plain nn.Module registration.
    wrapper = CLIPVisionTowerWrapper(
        clip_encoder,
        dim_adapter,
        clip_image_size=clip_image_size,
        target_spatial=target_spatial,
    )
    model.model.vision_tower = wrapper

    # --- Freeze Granite's LLM and projector (except LoRA which is added later) ---
    model.language_model.requires_grad_(False)
    if freeze_projector and hasattr(model, "multi_modal_projector"):
        model.multi_modal_projector.requires_grad_(False)

    return model, granite_processor, clip_processor
