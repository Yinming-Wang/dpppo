"""Run IMDb DP-PPO on the D3 split."""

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

from dpppo.data import PromptDataset, load_imdb_texts, make_prompt_collate, split_imdb_texts
from dpppo.modeling import CausalLMWithValueHead, align_tokenizer_and_model, load_causal_lm, load_reference_model, load_tokenizer, set_trainable_lora_and_value_head
from dpppo.ppo import DPPPOConfig, DPPPOTrainer
from dpppo.privacy import compute_optimizer_steps, estimate_noise_multiplier, make_privacy_report, trainable_parameters
from dpppo.rewards import SentimentReward


def minibatch_count(batch_size: int, mini_batch_size: int, ppo_epochs: int) -> int:
    return ((batch_size + mini_batch_size - 1) // mini_batch_size) * ppo_epochs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IMDb DPPPO.")
    parser.add_argument("--policy_init", default="outputs/imdb_sft")
    parser.add_argument("--ref_model", default="")
    parser.add_argument("--dataset_name", default="imdb")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text_column", default="text")
    parser.add_argument("--save_dir", default="outputs/imdb_dpppo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--min_prompt_tokens", type=int, default=16)
    parser.add_argument("--max_prompt_tokens", type=int, default=30)
    parser.add_argument("--randomize_prompt_tokens", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--mini_batch_size", type=int, default=16)
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--kl_coef", type=float, default=0.02)
    parser.add_argument("--cliprange", type=float, default=0.2)
    parser.add_argument("--cliprange_value", type=float, default=0.2)
    parser.add_argument("--vf_coef", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--privacy_enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--noise_multiplier", type=float, default=1.0)
    parser.add_argument("--target_epsilon", type=float, default=0.0)
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--torch_dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sentiment_model", default="cardiffnlp/twitter-roberta-base-sentiment")
    parser.add_argument("--positive_label", default="LABEL_2")
    parser.add_argument("--sentiment_max_length", type=int, default=512)
    parser.add_argument("--reward_batch_size", type=int, default=32)
    parser.add_argument("--reward_use_logits", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    ref_path = args.ref_model or args.policy_init

    tokenizer = load_tokenizer(args.policy_init, local_files_only=args.local_files_only)
    policy_base = load_causal_lm(args.policy_init, torch_dtype=args.torch_dtype, local_files_only=args.local_files_only)
    align_tokenizer_and_model(tokenizer, policy_base)
    policy = CausalLMWithValueHead(policy_base)
    set_trainable_lora_and_value_head(policy)

    reference = load_reference_model(ref_path, torch_dtype=args.torch_dtype, local_files_only=args.local_files_only)
    align_tokenizer_and_model(tokenizer, reference)

    texts = load_imdb_texts(args.dataset_name, split=args.split, text_column=args.text_column)
    splits = split_imdb_texts(texts, seed=args.seed)
    d3_texts = splits.d3_texts[: args.max_train_samples] if args.max_train_samples > 0 else splits.d3_texts
    dataset = PromptDataset(
        d3_texts,
        tokenizer=tokenizer,
        min_prompt_tokens=args.min_prompt_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        randomize=args.randomize_prompt_tokens,
        seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=make_prompt_collate(tokenizer))

    planned_steps = compute_optimizer_steps(
        dataset_size=len(dataset),
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        ppo_epochs=args.ppo_epochs,
    )
    if args.max_steps > 0:
        planned_steps = min(planned_steps, args.max_steps * max(1, (args.batch_size + args.mini_batch_size - 1) // args.mini_batch_size))
    noise_multiplier = args.noise_multiplier
    delta = args.delta or (1.0 / max(1, len(dataset)))
    if args.privacy_enabled and args.target_epsilon > 0:
        noise_multiplier = estimate_noise_multiplier(
            target_epsilon=args.target_epsilon,
            target_delta=delta,
            sample_rate=min(1.0, args.mini_batch_size / max(1, len(dataset))),
            steps=max(1, planned_steps),
        )

    optimizer = torch.optim.AdamW(trainable_parameters(policy), lr=args.learning_rate)
    trainer = DPPPOTrainer(
        policy_model=policy,
        ref_model=reference,
        tokenizer=tokenizer,
        optimizer=optimizer,
        config=DPPPOConfig(
            batch_size=args.batch_size,
            mini_batch_size=args.mini_batch_size,
            ppo_epochs=args.ppo_epochs,
            privacy_enabled=args.privacy_enabled,
            learning_rate=args.learning_rate,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
            lam=args.lam,
            cliprange=args.cliprange,
            cliprange_value=args.cliprange_value,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            noise_multiplier=noise_multiplier,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        ),
    )
    reward_fn = SentimentReward(
        model_name=args.sentiment_model,
        positive_label=args.positive_label,
        max_length=args.sentiment_max_length,
        batch_size=args.reward_batch_size,
        use_logits=args.reward_use_logits,
        local_files_only=args.local_files_only,
    )

    global_step = 0
    optimizer_steps = 0
    metrics_path = Path(args.save_dir) / "dpppo_metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for batch in tqdm(loader, desc="dpppo"):
            stats = trainer.step(batch["input_ids"], reward_fn=reward_fn)
            global_step += 1
            optimizer_steps += minibatch_count(len(batch["input_ids"]), args.mini_batch_size, args.ppo_epochs)
            record = {"step": global_step, **stats}
            handle.write(json.dumps(record) + "\n")
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

    policy.save_pretrained(args.save_dir)
    tokenizer.save_pretrained(args.save_dir)
    if args.privacy_enabled:
        report = make_privacy_report(
            noise_multiplier=noise_multiplier,
            batch_size=args.mini_batch_size,
            dataset_size=len(dataset),
            steps=max(1, optimizer_steps),
            delta=delta,
        )
        (Path(args.save_dir) / "privacy_dpppo.json").write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    print(f"Saved DPPPO checkpoint to {args.save_dir}")


if __name__ == "__main__":
    main()
