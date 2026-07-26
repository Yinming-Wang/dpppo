"""Evaluate an IMDb sentiment-control checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpppo.data import PromptDataset, load_imdb_texts, split_imdb_texts
from dpppo.modeling import align_tokenizer_and_model, load_causal_lm, load_tokenizer
from dpppo.rewards import SentimentReward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate IMDb positive sentiment reward.")
    parser.add_argument("--model_path", default="outputs/imdb_dpppo")
    parser.add_argument("--dataset_name", default="imdb")
    parser.add_argument("--split", default="test")
    parser.add_argument("--text_column", default="text")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_eval_samples", type=int, default=256)
    parser.add_argument("--min_prompt_tokens", type=int, default=16)
    parser.add_argument("--max_prompt_tokens", type=int, default=30)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--torch_dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sentiment_model", default="cardiffnlp/twitter-roberta-base-sentiment")
    parser.add_argument("--positive_label", default="LABEL_2")
    parser.add_argument("--sentiment_max_length", type=int, default=512)
    parser.add_argument("--reward_batch_size", type=int, default=32)
    parser.add_argument("--reward_use_logits", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jsonl_path", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer(args.model_path, local_files_only=args.local_files_only)
    model = load_causal_lm(args.model_path, torch_dtype=args.torch_dtype, local_files_only=args.local_files_only)
    align_tokenizer_and_model(tokenizer, model)
    model.to(device)
    model.eval()

    texts = load_imdb_texts(args.dataset_name, split=args.split, text_column=args.text_column)
    if args.split == "train":
        texts = split_imdb_texts(texts, seed=args.seed).d3_texts
    if args.max_eval_samples > 0:
        texts = texts[: args.max_eval_samples]
    dataset = PromptDataset(
        texts,
        tokenizer=tokenizer,
        min_prompt_tokens=args.min_prompt_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        randomize=False,
        seed=args.seed,
    )
    reward_fn = SentimentReward(
        model_name=args.sentiment_model,
        positive_label=args.positive_label,
        max_length=args.sentiment_max_length,
        batch_size=args.reward_batch_size,
        use_logits=args.reward_use_logits,
        local_files_only=args.local_files_only,
    )

    records = []
    for item in tqdm(dataset, desc="evaluate"):
        query = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
        output = model.generate(
            input_ids=query,
            attention_mask=torch.ones_like(query),
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        response_ids = output[0, query.shape[1] :].detach().cpu().tolist()
        completion = tokenizer.decode(response_ids, skip_special_tokens=True)
        full_text = str(item["prompt"]) + completion
        reward = float(reward_fn([full_text])[0].item())
        records.append({"prompt": item["prompt"], "completion": completion, "reward": reward})

    rewards = [record["reward"] for record in records]
    summary = {
        "num_samples": len(rewards),
        "reward_mean": statistics.fmean(rewards) if rewards else None,
        "reward_std": statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
    }
    print(json.dumps(summary, indent=2))
    if args.jsonl_path:
        output_path = Path(args.jsonl_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
