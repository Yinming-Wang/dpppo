"""CPU SFT baseline evaluation, loading policy and reward models sequentially."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import gc
import json
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from tqdm import tqdm
from transformers import AutoTokenizer, set_seed

from evaluation import (
    format_prompt, generation_prompt_limit, get_rouge_scorer,
    load_canonical_feedback_dataset, select_evaluation_samples,
    write_evaluation_results,
)
from models.lora_utils import LoraHyperParams, load_causal_lm_with_lora, align_tokenizer_and_model_embeddings
from reward.modeling_reward import RewardModel, infer_hidden_size


def generate(args):
    model = AutoPeftModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float32, device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    ).float().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    prompt_limit = generation_prompt_limit(model, args.max_new_tokens)
    samples = load_canonical_feedback_dataset(
        dataset_name="openai/summarize_from_feedback", config_name="comparisons", split="validation",
    )
    samples = select_evaluation_samples(samples, args.num_samples, "unique_random", args.seed)
    records = []
    with args.out_jsonl.with_suffix(".generations.jsonl").open("w", encoding="utf-8") as stream:
        for index, sample in enumerate(tqdm(samples, desc="CPU generate", unit="sample")):
            prompt = format_prompt(sample.prompt, tokenizer=tokenizer, max_length=prompt_limit)
            inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=prompt_limit)
            with torch.inference_mode():
                output = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            record = dict(sample_id=index, prompt=sample.prompt, generation=text,
                          reference=sample.chosen, reward=0.0)
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if (index + 1) % 10 == 0:
                print(f"[CPU] generated={index + 1}/{len(samples)} empty={sum(not r['generation'].strip() for r in records)}", flush=True)
    return records, tokenizer, prompt_limit


def score(args, records, tokenizer, prompt_limit):
    backbone = load_causal_lm_with_lora(
        args.reward_model_path, lora_cfg=LoraHyperParams(), torch_dtype=torch.float32,
    )
    model = RewardModel(backbone, infer_hidden_size(backbone))
    state = torch.load(Path(args.reward_model_path) / "reward_model.pt",
                       map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state, strict=False, assign=True)
    del state
    model.float()
    model.eval()
    align_tokenizer_and_model_embeddings(backbone, tokenizer)
    tokenizer.padding_side = "right"
    for record in tqdm(records, desc="CPU reward", unit="sample"):
        prompt = format_prompt(record["prompt"], tokenizer=tokenizer, max_length=prompt_limit)
        inputs = tokenizer(prompt + " " + record["generation"], return_tensors="pt",
                           padding=True, truncation=True, max_length=min(768, prompt_limit + args.max_new_tokens))
        with torch.inference_mode():
            record["reward"] = float(model(inputs.input_ids, inputs.attention_mask).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default="checkpoints/gpt2_large_pipeline/gpt2_large_sft")
    parser.add_argument("--reward_model_path", default="checkpoints/gpt2_large_pipeline/gpt2_large_reward")
    parser.add_argument("--out_jsonl", type=Path, required=True)
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.num_samples < 1:
        parser.error("threads and num_samples must be positive")
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if args.out_jsonl.exists() or args.out_jsonl.with_suffix(".generations.jsonl").exists():
        raise FileExistsError("Choose a new output path; existing results are preserved")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    set_seed(args.seed)
    print(f"[CPU] threads={args.threads} dtype=float32 samples={args.num_samples} max_new_tokens={args.max_new_tokens}", flush=True)
    rouge = get_rouge_scorer()
    records, tokenizer, prompt_limit = generate(args)
    gc.collect()
    print("[CPU] Policy released; loading reward model.", flush=True)
    score(args, records, tokenizer, prompt_limit)
    gc.collect()
    metrics = rouge.compute(predictions=[r["generation"] for r in records], references=[r["reference"] for r in records])
    write_evaluation_results(
        args.out_jsonl, records, model_path=args.model_path, reward_model_path=args.reward_model_path,
        split="validation", seed=args.seed, max_new_tokens=args.max_new_tokens,
        rouge_results=metrics, sample_selection="unique_random",
    )
    path = args.out_jsonl.with_suffix(".summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary.update(device="cpu", torch_dtype="float32", threads=args.threads,
                   empty_generations=sum(not r["generation"].strip() for r in records))
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.out_jsonl.with_suffix(".generations.jsonl").unlink()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
