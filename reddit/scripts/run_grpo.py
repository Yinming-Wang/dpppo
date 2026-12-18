"""Run GRPO training on prompt-only D3 split."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import torch
from torch.optim import AdamW
from transformers import set_seed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.dataset_utils import (  # noqa: E402
    GRPODataset,
    build_grpo_collate_fn,
    load_canonical_feedback_dataset,
    strict_three_way_split,
)
from grpo.trainer import GRPOConfig, GRPOTrainer  # noqa: E402
from models.lora_utils import (  # noqa: E402
    LoraHyperParams,
    align_tokenizer_and_model_embeddings,
    get_device,
    load_causal_lm_with_lora,
    load_reference_causal_lm,
    load_tokenizer,
)
from reward.modeling_reward import RewardModel, infer_hidden_size  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO training")
    parser.add_argument("--policy_init", type=str, default="checkpoints/sft")
    parser.add_argument("--ref_model", type=str, default="checkpoints/sft")
    parser.add_argument("--reward_model_dir", type=str, default="checkpoints/reward")
    parser.add_argument("--dataset_name", type=str, default="openai/summarize_from_feedback")
    parser.add_argument("--dataset_config", type=str, default="comparisons")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=0.02)
    parser.add_argument(
        "--dp-rank-enabled",
        "--dp_rank_enabled",
        dest="dp_rank_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use formally calibrated private rank advantages by default.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.5,
        help="Per-invocation privacy budget; use inf for the non-private rank ablation.",
    )
    parser.add_argument(
        "--relative_reward_clip",
        type=float,
        default=1.0,
        help="Relative-utility clipping bound C.",
    )
    parser.add_argument(
        "--reward_sensitivity",
        type=float,
        default=None,
        help="Deprecated compatibility check; when set it must equal 2 * relative_reward_clip.",
    )
    parser.add_argument(
        "--dp_noise_scale",
        type=float,
        default=0.0,
        help="Manual Gumbel scale override. 0 uses 4*C*(G-1)/epsilon; smaller overrides are rejected.",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Stop after this many optimizer steps; 0 means no limit.",
    )
    parser.add_argument(
        "--save_every_steps",
        type=int,
        default=0,
        help="Save policy and tokenizer every N optimizer steps; 0 disables intermediate saves.",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Model dtype. Prefer bfloat16/float32 for numerical stability in sampling.",
    )
    parser.add_argument("--save_dir", type=str, default="checkpoints/grpo")
    return parser.parse_args()


def _resolve_torch_dtype(name: str) -> Optional[torch.dtype]:
    if name == "float32":
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        raise ValueError(
            "float16 is disabled for GRPO due to frequent NaN/Inf in full-sequence logprob. "
            "Use --torch_dtype bfloat16 (preferred) or --torch_dtype float32."
        )
    # auto
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def main() -> None:
    args = parse_args()
    if args.save_every_steps < 0:
        raise ValueError("save_every_steps must be >= 0.")
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    torch_dtype = _resolve_torch_dtype(args.torch_dtype)

    tokenizer = load_tokenizer(args.policy_init)
    policy = load_causal_lm_with_lora(args.policy_init, lora_cfg=LoraHyperParams(), torch_dtype=torch_dtype)
    ref = load_reference_causal_lm(args.ref_model, torch_dtype=torch_dtype)
    align_tokenizer_and_model_embeddings(policy, tokenizer)
    align_tokenizer_and_model_embeddings(ref, tokenizer)

    with torch.no_grad():
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id
        if eos_id is None or pad_id is None:
            raise ValueError("Tokenizer must define both eos_token_id and pad_token_id for stable GRPO training.")

        # Safe pad initialization: reuse eos embedding scale to avoid random outliers.
        p_in = policy.get_input_embeddings().weight
        p_in[pad_id].copy_(p_in[eos_id])
        p_out_layer = policy.get_output_embeddings()
        if p_out_layer is not None:
            p_out_layer.weight[pad_id].copy_(p_out_layer.weight[eos_id])

        # Keep reference model exactly aligned with policy at initialization to prevent KL spikes.
        r_in = ref.get_input_embeddings().weight
        r_in.copy_(p_in)
        r_out_layer = ref.get_output_embeddings()
        if r_out_layer is not None and p_out_layer is not None:
            r_out_layer.weight.copy_(p_out_layer.weight)

    reward_backbone = load_causal_lm_with_lora(
        args.reward_model_dir,
        lora_cfg=LoraHyperParams(),
        torch_dtype=torch_dtype,
    )
    reward_model = RewardModel(reward_backbone, hidden_size=infer_hidden_size(reward_backbone))
    reward_state = torch.load(
        os.path.join(args.reward_model_dir, "reward_model.pt"),
        map_location="cpu",
    )
    reward_model.load_state_dict(reward_state, strict=False)
    # Important: resize after loading checkpoint to avoid size mismatch
    # when checkpoint vocab (e.g. 50257) differs from runtime tokenizer vocab.
    align_tokenizer_and_model_embeddings(reward_backbone, tokenizer)

    with torch.no_grad():
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id
        if eos_id is not None and pad_id is not None:
            rb_in = reward_backbone.get_input_embeddings().weight
            rb_in[pad_id].copy_(rb_in[eos_id])
            rb_out_layer = reward_backbone.get_output_embeddings()
            if rb_out_layer is not None:
                rb_out_layer.weight[pad_id].copy_(rb_out_layer.weight[eos_id])

    for p in reward_model.parameters():
        p.requires_grad = False
    reward_model.eval()

    device = get_device()
    policy.to(device)
    ref.to(device)
    reward_model.to(device)

    samples = load_canonical_feedback_dataset(
        dataset_name=args.dataset_name,
        config_name=args.dataset_config,
        split=args.split,
    )
    _, _, d3 = strict_three_way_split(samples, seed=args.seed)

    loader = torch.utils.data.DataLoader(
        GRPODataset(d3),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=build_grpo_collate_fn(tokenizer),
    )

    optimizer = AdamW(policy.parameters(), lr=args.lr)
    trainer = GRPOTrainer(
        policy_model=policy,
        ref_model=ref,
        reward_model=reward_model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        device=device,
        cfg=GRPOConfig(
            num_epochs=args.epochs,
            group_size=args.group_size,
            clip_eps=args.clip_eps,
            kl_beta=args.kl_beta,
            max_steps=args.max_steps,
            save_every_steps=args.save_every_steps,
            dp_rank_enabled=args.dp_rank_enabled,
            epsilon=args.epsilon,
            relative_reward_clip=args.relative_reward_clip,
            reward_sensitivity=args.reward_sensitivity,
            dp_noise_scale=args.dp_noise_scale,
        ),
    )
    trainer.train(loader, save_dir=args.save_dir)

    policy.save_pretrained(args.save_dir)
    tokenizer.save_pretrained(args.save_dir)
    print(f"Saved GRPO policy to {args.save_dir}")


if __name__ == "__main__":
    main()
