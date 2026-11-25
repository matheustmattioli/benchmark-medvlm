"""
Training entry point for the encoder-swap (med_granite_vision) experiments.

Runs a single training loop for the encoder-swap setup. If LoRA is enabled by the
script configuration, it is applied before training rather than in a separate
second phase.

Usage::

    poetry run python -m med_granite_vision.train \
        --clip_encoder_id microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 \
        --clip_out_dim 512 \
        --dataset COMBINED \
        --output_dir ./outputs/biomedclip_granite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

from med_granite_vision.model import build_med_granite_vision
from med_vlm.data.loader import load_dataset_by_enum
from med_vlm.enums import DatasetName
from med_vlm.training.evaluation import evaluate_vqa
from med_vlm.training.specs import ModelSpec
from med_vlm.training.trainer import TrainConfig, train_vqa_generation


def _collate_raw(batch: list[dict]) -> list[dict]:
    return batch


def _build_encoder_swap_collator(
    granite_processor,
    clip_processor,
    max_length: int = 512,
):
    """
    Collator that:
    - Tokenises text + encodes image-token layout with the Granite processor.
    - Overwrites ``pixel_values`` with CLIP-preprocessed images.

    This ensures the text side (input_ids, attention_mask, labels) matches Granite's
    expected format while the vision tower receives CLIP-formatted pixels.
    """
    from med_vlm.training.collators import build_chat_template_vqa_collator

    base_collate = build_chat_template_vqa_collator(
        granite_processor, max_length=max_length
    )

    def collate(batch: list[dict]) -> dict:
        output = base_collate(batch)
        # Replace pixel_values with CLIP-preprocessed images
        images = [x["image"] for x in batch]
        clip_inputs = clip_processor(images=images, return_tensors="pt")
        output["pixel_values"] = clip_inputs["pixel_values"].to(
            output["pixel_values"].dtype
        )
        return output

    return collate


def _build_encoder_swap_generate_fn(clip_processor):
    """Wraps generate_chat_template to substitute CLIP pixel_values."""

    def generate_fn(model, processor, examples, max_new_tokens=64):
        # We generate one sample at a time for simplicity
        preds = []
        for ex in examples:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": ex["question"]},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            # Use Granite processor for text layout
            inputs = processor(
                text=[prompt],
                images=[ex["image"]],
                return_tensors="pt",
            )
            # Substitute CLIP pixel_values
            clip_inputs = clip_processor(images=[ex["image"]], return_tensors="pt")
            inputs["pixel_values"] = clip_inputs["pixel_values"].to(
                inputs["pixel_values"].dtype
            )
            inputs = {
                k: v.to(model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            input_len = inputs["input_ids"].shape[1]
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
            new_ids = out_ids[0][input_len:]
            text = processor.decode(new_ids, skip_special_tokens=True)
            preds.append(text.strip())
        return preds

    return generate_fn


def run_encoder_swap_experiment(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = DatasetName[args.dataset]
    train_ds = load_dataset_by_enum(dataset_name, split="train")
    test_ds = load_dataset_by_enum(dataset_name, split="test")

    # ---- Build model ----
    model, granite_processor, clip_processor = build_med_granite_vision(
        clip_encoder_id=args.clip_encoder_id,
        clip_out_dim=args.clip_out_dim,
        freeze_projector=True,  # Phase 1: only DimAdapter is trainable
    )

    # ---- Apply LoRA to LLM decoder ----
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---- DataLoaders ----
    collate_fn = _build_encoder_swap_collator(
        granite_processor, clip_processor, max_length=args.max_length
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    eval_dl = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=_collate_raw,
    )

    # ---- Train ----
    train_cfg = TrainConfig(
        lr=args.lr,
        epochs=args.epochs,
        grad_accum_steps=args.grad_accum_steps,
        max_grad_norm=1.0,
        log_every=50,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    train_vqa_generation(model=model, train_dl=train_dl, cfg=train_cfg)

    # ---- Evaluate ----
    generate_fn = _build_encoder_swap_generate_fn(clip_processor)
    spec = ModelSpec(
        prompt_fn=lambda q: q,
        build_collator=lambda p: collate_fn,
        generate_fn=generate_fn,
        default_max_new_tokens=64,
    )
    metrics = evaluate_vqa(
        model=model,
        processor=granite_processor,
        spec=spec,
        eval_dl=eval_dl,
        max_new_tokens=64,
    )

    print(json.dumps(metrics, indent=2))
    result = {
        "clip_encoder_id": args.clip_encoder_id,
        "clip_out_dim": args.clip_out_dim,
        "dataset": dataset_name.value,
        "metrics": metrics,
    }
    out_path = output_dir / "results.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Results saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Granite Vision with a swapped medical CLIP encoder."
    )
    parser.add_argument(
        "--clip_encoder_id",
        required=True,
        help="HF model ID for the medical CLIP encoder.",
    )
    parser.add_argument(
        "--clip_out_dim",
        type=int,
        required=True,
        help="Hidden size of the CLIP vision model (e.g. 512 for ViT-B).",
    )
    parser.add_argument("--dataset", default="COMBINED", help="DatasetName enum key.")
    parser.add_argument("--output_dir", default="./outputs/encoder_swap")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    args = parser.parse_args()
    run_encoder_swap_experiment(args)


if __name__ == "__main__":
    main()
