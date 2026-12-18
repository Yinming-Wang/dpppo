"""Script to evaluate GRPO model on Reddit TL;DR task.
Calculates Average Reward, ROUGE-1, ROUGE-2, ROUGE-L.
"""

import argparse
import importlib
import hashlib
import json
import os
import random
from pathlib import Path
import sys
import torch
import numpy as np
from tqdm import tqdm

# Add project root to sys.path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from data.dataset_utils import load_canonical_feedback_dataset, format_prompt
from models.lora_utils import get_device, load_causal_lm_with_lora, LoraHyperParams, align_tokenizer_and_model_embeddings
from reward.modeling_reward import RewardModel, infer_hidden_size

def get_rouge_scorer():
    try:
        evaluate = importlib.import_module("evaluate")
        return evaluate.load("rouge")
    except ImportError as exc:
        raise RuntimeError(
            "Standard ROUGE evaluation requires the 'evaluate' and 'rouge_score' packages. "
            "Install the project's requirements before evaluation."
        ) from exc
def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate GRPO Model")
    parser.add_argument("--model_path", type=str, default="checkpoints/dprankgrpo", help="Path to the trained GRPO model checkpoint")
    parser.add_argument("--reward_model_path", type=str, default="checkpoints/reward", help="Path to the reward model directory")
    parser.add_argument("--dataset_name", type=str, default="openai/summarize_from_feedback")
    parser.add_argument("--dataset_config", type=str, default="comparisons")
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["validation", "test"],
        help="Named held-out dataset split. Training data is intentionally disallowed.",
    )
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples to evaluate (-1 for all)")
    parser.add_argument(
        "--sample_selection", choices=["unique_random", "first"], default="unique_random",
        help="Deduplicate posts and sample with --seed; first reproduces the legacy row selection.",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--print_every", type=int, default=1, help="Print batch stats every N batches")
    parser.add_argument("--show_examples", type=int, default=1, help="How many examples to print when logging")
    parser.add_argument("--preview_chars", type=int, default=180, help="Max chars shown for prompt/gen/ref preview")
    parser.add_argument("--out_jsonl", type=str, default="", help="Save sample outputs and a sibling .summary.json file.")
    return parser.parse_args()


def resolve_model_path(model_path):
    """Resolve model path and auto-fix common '/final' suffix mistakes."""
    candidate = model_path
    if os.path.isdir(candidate):
        return candidate

    parent = os.path.dirname(candidate.rstrip("/"))
    if parent and os.path.isdir(parent):
        parent_has_model = os.path.exists(os.path.join(parent, "adapter_config.json")) or os.path.exists(
            os.path.join(parent, "config.json")
        )
        if parent_has_model:
            print(f"[EVAL] model_path '{model_path}' not found, fallback to '{parent}'.")
            return parent

    raise FileNotFoundError(
        f"Model path not found: {model_path}. "
        "Please pass a valid checkpoint dir (e.g. checkpoints/grpo)."
    )

def generation_prompt_limit(model, max_new_tokens):
    """Reserve completion space within the model's positional embedding limit."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be > 0")
    context_limit = getattr(model.config, "max_position_embeddings", None)
    if context_limit is None:
        context_limit = getattr(model.config, "n_positions", 1024)
    available = int(context_limit) - max_new_tokens
    if available <= 0:
        raise ValueError("max_new_tokens must be smaller than the model context length")
    return min(512, available)


def select_evaluation_samples(samples, num_samples, selection, seed):
    """Uniformly sample distinct posts, keeping each post's first chosen reference."""
    if num_samples != -1 and num_samples <= 0:
        raise ValueError("num_samples must be positive or -1 for all")
    if selection == "first":
        return list(samples) if num_samples == -1 else list(samples[:num_samples])
    if selection != "unique_random":
        raise ValueError(f"Unknown sample selection: {selection}")
    first_by_prompt = {}
    for sample in samples:
        key = " ".join(sample.prompt.split())
        if key not in first_by_prompt:
            first_by_prompt[key] = sample
    candidates = list(first_by_prompt.values())
    count = len(candidates) if num_samples == -1 else min(num_samples, len(candidates))
    # A local RNG leaves generation and ROUGE bootstrap RNG states unchanged.
    return random.Random(seed).sample(candidates, count)


def write_evaluation_results(out_jsonl, records, *, model_path, reward_model_path,
                             split, seed, max_new_tokens, rouge_results,
                             sample_selection="unique_random"):
    if not records:
        raise ValueError("Cannot report an evaluation with no samples")
    summary = {
        "model_path": str(model_path), "reward_model_path": str(reward_model_path),
        "split": split, "seed": seed, "sample_selection": sample_selection,
        "samples": len(records), "max_new_tokens": max_new_tokens,
        "unique_prompts": len({" ".join(record["prompt"].split()) for record in records}),
        "sample_fingerprint": hashlib.sha256(json.dumps(
            [(" ".join(record["prompt"].split()), record["reference"]) for record in records],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
        "average_reward": float(np.mean([record["reward"] for record in records])),
        **{name: float(rouge_results[name]) for name in ("rouge1", "rouge2", "rougeL")},
    }
    summary_text = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
    output_path = Path(out_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    output_path.with_suffix(".summary.json").write_text(summary_text + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if args.num_samples != -1 and args.num_samples <= 0:
        raise ValueError("num_samples must be positive or -1 for all")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # 1. Initialize Scorer
    rouge = get_rouge_scorer()

    # 2. Load Tokenizer & Policy Model
    print(f"Loading Policy Model from {args.model_path}...")
    policy_path = resolve_model_path(args.model_path)
    print(f"[EVAL] using policy checkpoint: {policy_path}")
    try:
        # Try PEFT adapter checkpoint first.
        policy_model = AutoPeftModelForCausalLM.from_pretrained(
            policy_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32,
            device_map={"": device}
        )
        tokenizer = AutoTokenizer.from_pretrained(policy_path)
    except Exception as e:
        print(f"Failed to load as AutoPeftModel ({e}). Trying regular HuggingFace model format...")
        try:
            policy_model = AutoModelForCausalLM.from_pretrained(
                policy_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32,
                device_map={"": device},
            )
            tokenizer = AutoTokenizer.from_pretrained(policy_path)
        except Exception as e2:
            raise RuntimeError(
                "Failed to load policy model as both PEFT adapter and regular HF model. "
                f"path={policy_path}\nPEFT error: {e}\nHF error: {e2}"
            ) from e2

    # Ensure tokenizer padding side is left for generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    policy_model.eval()
    prompt_limit = generation_prompt_limit(policy_model, args.max_new_tokens)

    # 3. Load Reward Model
    print(f"Loading Reward Model from {args.reward_model_path}...")
    try:
        # Load reward backbone (usually GPT2-medium or similar)
        reward_backbone = load_causal_lm_with_lora(
            args.reward_model_path,
            lora_cfg=LoraHyperParams(),
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32,
        )
        reward_model = RewardModel(reward_backbone, hidden_size=infer_hidden_size(reward_backbone))
        
        reward_ckpt = os.path.join(args.reward_model_path, "reward_model.pt")
        if os.path.exists(reward_ckpt):
            state_dict = torch.load(reward_ckpt, map_location="cpu")
            reward_model.load_state_dict(state_dict, strict=False)
            print("Loaded reward model weights.")
        else:
            raise FileNotFoundError(
                f"Reward checkpoint not found: {reward_ckpt}. "
                "Evaluation refuses to report scores from random reward weights."
            )
            
    except Exception as e:
        print(f"Error loading reward model: {e}")
        sys.exit(1)

    reward_model.to(device)
    reward_model.eval()
    
    # Align tokenizer (important for reward model input)
    align_tokenizer_and_model_embeddings(reward_backbone, tokenizer)

    # 4. Load Dataset
    print(f"Loading Dataset {args.dataset_name}...")
    samples = load_canonical_feedback_dataset(
        dataset_name=args.dataset_name,
        config_name=args.dataset_config,
        split=args.split,
    )
    data = select_evaluation_samples(samples, args.num_samples, args.sample_selection, args.seed)
    if not data:
        raise ValueError("No valid held-out samples available for evaluation")
    
    unique_count = len({" ".join(sample.prompt.split()) for sample in data})
    available_unique = len({" ".join(sample.prompt.split()) for sample in samples})
    print(f"[EVAL] split={args.split} selection={args.sample_selection} seed={args.seed} "
          f"samples={len(data)} unique_posts={unique_count} available_unique_posts={available_unique}")

    # 5. Evaluation Loop
    predictions = []
    references = []
    rewards = []
    records = []
    total_batches = (len(data) + args.batch_size - 1) // args.batch_size

    if args.print_every <= 0:
        raise ValueError("--print_every must be >= 1")
    if args.show_examples < 0:
        raise ValueError("--show_examples must be >= 0")
    if args.preview_chars <= 0:
        raise ValueError("--preview_chars must be >= 1")

    # Batch processing
    for batch_idx, i in enumerate(tqdm(range(0, len(data), args.batch_size), desc="Inferencing"), start=1):
        batch = data[i : i + args.batch_size]
        
        # Prepare Inputs
        prompts = [format_prompt(s.prompt, tokenizer=tokenizer, max_length=prompt_limit) for s in batch]
        
        # Extract References
        batch_refs = [s.chosen for s in batch]
        
        # Tokenize Prompts
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=prompt_limit).to(device)
        
        # Generator
        with torch.no_grad():
            outputs = policy_model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False, # True evaluation often uses greedy or beam search
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode Responses
        input_len = inputs.input_ids.shape[1]
        generated_ids = outputs[:, input_len:]
        decoded_generations = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        predictions.extend(decoded_generations)
        references.extend(batch_refs)
        
        # Calculate Reward
        # Prepare inputs for reward model: Prompt + Generation
        # Note: reward_model.forward expects input_ids.
        # We need to construct full text then re-tokenize? 
        # Yes, because generation output might have special tokens stripped or handled differently.
        # Re-tokenizing ensures correct attention mask for the full sequence.
        
        reward_inputs_text = [p + " " + g for p, g in zip(prompts, decoded_generations)]
        
        # Right padding for reward model processing usually
        tokenizer.padding_side = "right" 
        reward_enc = tokenizer(
            reward_inputs_text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=min(768, prompt_limit + args.max_new_tokens)
        ).to(device)
        
        with torch.no_grad():
            # RewardModel forward returns scalar rewards for the batch
            # Ensure proper casting if needed
            batch_rewards = reward_model(reward_enc.input_ids, reward_enc.attention_mask)
            batch_rewards_list = []
            if isinstance(batch_rewards, torch.Tensor):
                batch_rewards_list = batch_rewards.float().cpu().tolist()
                rewards.extend(batch_rewards_list)
            else:
                 # Fallback if return type is weird
                 batch_rewards_list = [float(x) for x in batch_rewards]
                 rewards.extend(batch_rewards_list)
            
        # Restore padding side for next generation batch
        tokenizer.padding_side = "left"
        for sample_idx, (sample, generated, reward) in enumerate(zip(batch, decoded_generations, batch_rewards_list)):
            prompt_id = hashlib.sha256(" ".join(sample.prompt.split()).encode("utf-8")).hexdigest()
            records.append({"sample_id": i + sample_idx, "prompt_id": prompt_id, "prompt": sample.prompt,
                            "generation": generated, "reference": sample.chosen,
                            "reward": float(reward)})

        if batch_idx % args.print_every == 0:
            batch_mean = float(np.mean(batch_rewards_list)) if batch_rewards_list else float("nan")
            running_mean = float(np.mean(rewards)) if rewards else float("nan")
            print(
                f"[EVAL] batch {batch_idx}/{total_batches} | "
                f"batch_reward_mean={batch_mean:.4f} | running_reward_mean={running_mean:.4f}"
            )

            examples_to_show = min(args.show_examples, len(batch))
            for ex_idx in range(examples_to_show):
                prompt_preview = prompts[ex_idx].replace("\n", " ")[: args.preview_chars]
                gen_preview = decoded_generations[ex_idx].replace("\n", " ")[: args.preview_chars]
                ref_preview = batch_refs[ex_idx].replace("\n", " ")[: args.preview_chars]
                sample_reward = batch_rewards_list[ex_idx] if ex_idx < len(batch_rewards_list) else float("nan")
                print(
                    f"[EVAL-EXAMPLE] #{ex_idx + 1} | "
                    f"reward={sample_reward:.4f} | "
                    f"prompt='{prompt_preview}' | gen='{gen_preview}' | ref='{ref_preview}'"
                )

    # 6. Compute Metrics
    print("\n" + "="*30)
    print("      EVALUATION RESULTS      ")
    print("="*30)
    
    avg_reward = np.mean(rewards)
    print(f"Average Reward Score: {avg_reward:.4f}")

    print("Computing ROUGE scores...")
    results = rouge.compute(predictions=predictions, references=references)
    
    print(f"ROUGE-1: {results['rouge1']:.4f}")
    print(f"ROUGE-2: {results['rouge2']:.4f}")
    print(f"ROUGE-L: {results['rougeL']:.4f}")
    print("="*30)
    if args.out_jsonl:
        write_evaluation_results(
            args.out_jsonl, records, model_path=policy_path,
            reward_model_path=args.reward_model_path, split=args.split,
            seed=args.seed, max_new_tokens=args.max_new_tokens, rouge_results=results,
            sample_selection=args.sample_selection,
        )
        print(f"Sample outputs: {args.out_jsonl}")
        print(f"Summary: {Path(args.out_jsonl).with_suffix('.summary.json')}")

if __name__ == "__main__":
    main()
