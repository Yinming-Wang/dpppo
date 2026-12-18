"""Run supervised fine-tuning on D1 split."""

from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.optim import AdamW

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.dataset_utils import (  # noqa: E402
    SFTDataset,
    build_sft_collate_fn,
    load_canonical_feedback_dataset,
    strict_three_way_split,
)
from models.lora_utils import LoraHyperParams, get_device, load_causal_lm_with_lora, load_tokenizer  # noqa: E402
from models.lora_utils import align_tokenizer_and_model_embeddings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT training on Reddit TL;DR D1 split")
    parser.add_argument("--model_name", type=str, default="gpt2-medium")
    parser.add_argument("--dataset_name", type=str, default="openai/summarize_from_feedback")
    parser.add_argument("--dataset_config", type=str, default="comparisons")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--save_dir", type=str, default="checkpoints/sft")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    tokenizer = load_tokenizer(args.model_name)
    model = load_causal_lm_with_lora(args.model_name, lora_cfg=LoraHyperParams())
    align_tokenizer_and_model_embeddings(model, tokenizer)
    device = get_device()
    model.to(device)

    samples = load_canonical_feedback_dataset(
        dataset_name=args.dataset_name,
        config_name=args.dataset_config,
        split=args.split,
    )
    d1, _, _ = strict_three_way_split(samples, seed=args.seed)

    loader = torch.utils.data.DataLoader(
        SFTDataset(d1),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=build_sft_collate_fn(tokenizer, max_length=args.max_length),
    )

    optimizer = AdamW(model.parameters(), lr=args.lr)
    model.train()
    vocab_size = int(model.get_input_embeddings().num_embeddings)

    for epoch in range(args.epochs):
        running = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}

            input_ids = batch["input_ids"]
            labels = batch["labels"]
            max_input = int(input_ids.max().item())
            min_input = int(input_ids.min().item())
            if min_input < 0 or max_input >= vocab_size:
                raise ValueError(
                    f"[SFT] input_ids out of range: min={min_input}, max={max_input}, vocab_size={vocab_size}"
                )

            valid_labels = labels[labels != -100]
            if valid_labels.numel() > 0:
                max_label = int(valid_labels.max().item())
                min_label = int(valid_labels.min().item())
                if min_label < 0 or max_label >= vocab_size:
                    raise ValueError(
                        f"[SFT] labels out of range: min={min_label}, max={max_label}, vocab_size={vocab_size}"
                    )

            out = model(**batch)
            loss = out.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            running += float(loss.item())
            if step % 20 == 0:
                print(f"[SFT] epoch={epoch + 1} step={step} loss={running / step:.4f}")

    model.save_pretrained(args.save_dir)
    tokenizer.save_pretrained(args.save_dir)
    print(f"Saved SFT checkpoint to {args.save_dir}")


if __name__ == "__main__":
    main()
