from typing import Callable

from PIL import Image as PILImage

from med_vlm.enums import ModelName
from med_vlm.training.collators import (
    build_causal_lm_vqa_collator,
    build_chat_template_vqa_collator,
)
from med_vlm.training.generation import generate_blip2, generate_chat_template
from med_vlm.training.specs import ModelSpec
from med_vlm.utils import blip2_vqa_prompt


def build_blip2_spec(
    max_length: int = 256,
    augment_fn: Callable[[PILImage.Image], PILImage.Image] | None = None,
) -> ModelSpec:
    prompt_fn = blip2_vqa_prompt

    return ModelSpec(
        prompt_fn=prompt_fn,
        build_collator=lambda processor: build_causal_lm_vqa_collator(
            processor,
            prompt_fn=prompt_fn,
            max_length=max_length,
            augment_fn=augment_fn,
        ),
        generate_fn=generate_blip2,
        default_max_length=max_length,
        default_max_new_tokens=16,
    )


def build_chat_template_spec(
    max_length: int = 2048,
    augment_fn: Callable[[PILImage.Image], PILImage.Image] | None = None,
    wrap_images_per_sample: bool = False,
) -> ModelSpec:
    return ModelSpec(
        prompt_fn=lambda q: q,  # prompt formatting handled by apply_chat_template
        build_collator=lambda processor: build_chat_template_vqa_collator(
            processor,
            max_length=max_length,
            augment_fn=augment_fn,
            wrap_images_per_sample=wrap_images_per_sample,
        ),
        generate_fn=generate_chat_template,
        default_max_length=max_length,
        default_max_new_tokens=64,
    )


MODEL_SPECS: dict[ModelName, Callable[..., ModelSpec]] = {
    ModelName.BLIP: build_blip2_spec,
    ModelName.GRANITE_VISION: build_chat_template_spec,
    ModelName.QWEN2VL: build_chat_template_spec,
    ModelName.SMOLVLM: lambda max_length=2048, augment_fn=None: (
        build_chat_template_spec(
            max_length=max_length, augment_fn=augment_fn, wrap_images_per_sample=True
        )
    ),
    ModelName.LLAVA_MED: build_chat_template_spec,
    # MedVLM-R1: registered for zero-shot evaluation only.
    # Fine-tuning is intentionally skipped (potential train-set contamination).
    ModelName.MEDVLM: build_chat_template_spec,
}
