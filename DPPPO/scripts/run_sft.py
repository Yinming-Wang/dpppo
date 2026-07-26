"""Run IMDb supervised fine-tuning on the D1 split."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpppo.data import SFTTextDataset, load_imdb_texts, make_sft_collate, split_imdb_texts
from dpppo.modeling import (
    LoraSettings,
    align_tokenizer_and_model,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    parse_target_modules,
)
from dpppo.privacy import estimate_noise_multiplier, make_privacy_report, manual_dp_sgd_step, trainable_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IMDb SFT before DPPPO.")
    parser.add_argument("--model_name", default="gpt2")
    parser.add_argument("--dataset_name", default="imdb")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text_column", default="text")
    parser.add_argument("--save_dir", default="outputs/imdb_sft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--torch_dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_targets", default="q_proj,v_proj,c_attn")
    parser.add_argument("--privacy_enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--noise_multiplier", type=float, default=0.0)
    parser.add_argument("--target_epsilon", type=float, default=0.0)
    parser.add_argument("--delta", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer(args.model_name, local_files_only=args.local_files_only)
    model = load_causal_lm(args.model_name, torch_dtype=args.torch_dtype, local_files_only=args.local_files_only)
    align_tokenizer_and_model(tokenizer, model)
    if args.use_lora:
        model = maybe_apply_lora(
            model,
            LoraSettings(
                r=args.lora_r,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
                target_modules=parse_target_modules(args.lora_targets),
            ),
        )
    model.to(device)
    model.train()

    texts = load_imdb_texts(args.dataset_name, split=args.split, text_column=args.text_column)
    splits = split_imdb_texts(texts, seed=args.seed)
    d1_texts = splits.d1_texts[: args.max_train_samples] if args.max_train_samples > 0 else splits.d1_texts
    dataset = SFTTextDataset(d1_texts, tokenizer=tokenizer, max_length=args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=make_sft_collate(tokenizer))
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=args.learning_rate)

    steps_per_epoch = len(loader)
    planned_steps = args.epochs * steps_per_epoch
    if args.max_steps > 0:
        planned_steps = min(planned_steps, args.max_steps)
    noise_multiplier = args.noise_multiplier
    if args.privacy_enabled and args.target_epsilon > 0:
        delta = args.delta or (1.0 / max(1, len(dataset)))
        noise_multiplier = estimate_noise_multiplier(
            target_epsilon=args.target_epsilon,
            target_delta=delta,
            sample_rate=min(1.0, args.batch_size / max(1, len(dataset))),
            steps=max(1, planned_steps),
        )

    global_step = 0
    metrics_path = Path(args.save_dir) / "sft_metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for _ in range(args.epochs):
            for batch in tqdm(loader, desc="sft"):
                batch = {key: value.to(device) for key, value in batch.items()}
                if args.privacy_enabled:
                    losses = []
                    for row in range(batch["input_ids"].shape[0]):
                        sample = {key: value[row : row + 1] for key, value in batch.items()}
                        losses.append(model(**sample).loss)
                    stats = manual_dp_sgd_step(
                        losses=losses,
                        parameters=trainable_parameters(model),
                        optimizer=optimizer,
                        max_grad_norm=args.max_grad_norm,
                        noise_multiplier=noise_multiplier,
                    )
                    loss_value = float(torch.stack([loss.detach().cpu() for loss in losses]).mean())
                else:
                    optimizer.zero_grad(set_to_none=True)
                    loss = model(**batch).loss
                    loss.backward()
                    optimizer.step()
                    loss_value = float(loss.detach().cpu())
                    stats = {}
                global_step += 1
                record = {"step": global_step, "loss": loss_value, **stats}
                handle.write(json.dumps(record) + "\n")
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

    model.save_pretrained(args.save_dir)
    tokenizer.save_pretrained(args.save_dir)
    if args.privacy_enabled:
        delta = args.delta or (1.0 / max(1, len(dataset)))
        report = make_privacy_report(
            noise_multiplier=noise_multiplier,
            batch_size=args.batch_size,
            dataset_size=len(dataset),
            steps=global_step,
            delta=delta,
        )
        (Path(args.save_dir) / "privacy_sft.json").write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    print(f"Saved SFT checkpoint to {args.save_dir}")


if __name__ == "__main__":
    main()
