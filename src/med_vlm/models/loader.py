"""Model loader and PEFT wrapper helpers.

This module provides a small, typed scaffold for loading CLIP-like / VLM models
and attaching PEFT adapters (LoRA / AdaLoRA / DoRA) using the `peft` library.
"""

from functools import lru_cache

import torch

import med_vlm.enums
from med_vlm.models.registry import MODEL_REGISTRY, ModelBundle

# Extra from_pretrained kwargs for models that benefit from specific dtypes.
# Kept out of ModelConfig to preserve its frozen / hashable contract.
_LOAD_KWARGS: dict[med_vlm.enums.ModelName, dict] = {
    med_vlm.enums.ModelName.GRANITE_VISION: {"dtype": "auto"},
    # bfloat16 ensures vision encoder and LM head share the same dtype;
    # "auto" would load SmolVLM's vision encoder as float16 and LM as bfloat16.
    med_vlm.enums.ModelName.QWEN2VL: {"dtype": torch.bfloat16},
    med_vlm.enums.ModelName.SMOLVLM: {"dtype": torch.bfloat16},
    med_vlm.enums.ModelName.LLAVA_MED: {"dtype": "auto", "trust_remote_code": True},
    # BiomedCLIP is an OpenCLIP model registered via custom code on HF Hub.
    med_vlm.enums.ModelName.BIOMEDCLIP: {"trust_remote_code": True},
}

# Extra from_pretrained kwargs for the processor (separate from model kwargs).
_PROCESSOR_LOAD_KWARGS: dict[med_vlm.enums.ModelName, dict] = {
    med_vlm.enums.ModelName.LLAVA_MED: {"trust_remote_code": True},
    med_vlm.enums.ModelName.BIOMEDCLIP: {"trust_remote_code": True},
}

# Qwen2VL uses dynamic resolution; without a pixel cap it generates thousands of
# visual tokens that exceed max_length and break the image-token/input_ids count
# invariant.  512×512 yields ~336 visual tokens, safely under our 2048 max_length.
_QWEN2VL_MAX_PIXELS: int = 512 * 512


@lru_cache
def load_model_bundle(model_name: med_vlm.enums.ModelName) -> ModelBundle:
    """
    Loads a model bundle (model, tokenizer, processor) based on the provided model
    name enum.
    Args:
        model_name (enums.ModelName): The enum value representing the model to load.
    Returns:
        ModelBundle: A dataclass containing the loaded model, tokenizer, and processor
        (if available).
    Raises:
        ValueError: If the provided model name is not supported or if there is an issue
        during loading.
    """
    config = MODEL_REGISTRY[model_name]
    load_kwargs = _LOAD_KWARGS.get(model_name, {})

    model = config.model_cls.from_pretrained(model_name.value, **load_kwargs)

    # SmolVLM's vision encoder sub-module may load in float16 even when
    # dtype=bfloat16 is passed; cast the whole model to ensure consistency.
    if model_name == med_vlm.enums.ModelName.SMOLVLM:
        model = model.to(torch.bfloat16)

    tokenizer = (
        config.tokenizer_cls.from_pretrained(model_name.value)
        if config.tokenizer_cls
        else None
    )

    processor = (
        config.processor_cls.from_pretrained(
            model_name.value, **_PROCESSOR_LOAD_KWARGS.get(model_name, {})
        )
        if config.processor_cls
        else None
    )

    if model_name == med_vlm.enums.ModelName.QWEN2VL and processor is not None:
        img_proc = getattr(processor, "image_processor", None)
        if img_proc is not None:
            img_proc.max_pixels = _QWEN2VL_MAX_PIXELS
            img_proc.min_pixels = 4 * 28 * 28

    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
    )
