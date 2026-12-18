"""Train reward model on D2 split using preference pairs."""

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
    RewardDataset,
    build_reward_collate_fn,
    load_canonical_feedback_dataset,
    strict_three_way_split,
)
from models.lora_utils import LoraHyperParams, get_device, load_causal_lm_with_lora, load_tokenizer  # noqa: E402
from models.lora_utils import align_tokenizer_and_model_embeddings  # noqa: E402
from reward.modeling_reward import RewardModel, infer_hidden_size  # noqa: E402
from reward.trainer import RewardTrainConfig, RewardTrainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reward model training")
    parser.add_argument("--model_name", type=str, default="gpt2-medium")
    parser.add_argument("--dataset_name", type=str, default="openai/summarize_from_feedback")
    parser.add_argument("--dataset_config", type=str, default="comparisons")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--save_dir", type=str, default="checkpoints/reward")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    tokenizer = load_tokenizer(args.model_name)
    backbone = load_causal_lm_with_lora(args.model_name, lora_cfg=LoraHyperParams())
    align_tokenizer_and_model_embeddings(backbone, tokenizer)
    reward_model = RewardModel(backbone=backbone, hidden_size=infer_hidden_size(backbone))

    device = get_device()
    reward_model.to(device)

    samples = load_canonical_feedback_dataset(
        dataset_name=args.dataset_name,
        config_name=args.dataset_config,
        split=args.split,
    )
    _, d2, _ = strict_three_way_split(samples, seed=args.seed)

    loader = torch.utils.data.DataLoader(
        RewardDataset(d2),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=build_reward_collate_fn(tokenizer, max_length=args.max_length),
    )

    optimizer = AdamW(reward_model.parameters(), lr=args.lr)
    trainer = RewardTrainer(
        model=reward_model,
        optimizer=optimizer,
        device=device,
        cfg=RewardTrainConfig(num_epochs=args.epochs),
    )
    trainer.train(loader)

    torch.save(reward_model.state_dict(), os.path.join(args.save_dir, "reward_model.pt"))
    tokenizer.save_pretrained(args.save_dir)
    backbone.save_pretrained(args.save_dir)
    print(f"Saved reward model to {args.save_dir}")


if __name__ == "__main__":
    main()
