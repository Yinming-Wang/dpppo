from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dpppo.config import load_experiment_config
from dpppo.data.collators import CausalLMCollator
from dpppo.data.imdb import load_imdb, prepare_imdb_ppo_dataset, prepare_imdb_sft_dataset
from dpppo.data.splits import select_dataset_splits
from dpppo.models.loading import create_reference_model, load_causal_lm, load_tokenizer, load_value_head_model
from dpppo.privacy.accounting import PrivacyTracker, compute_ppo_optimizer_steps, compute_sample_rate
from dpppo.privacy.opacus_utils import make_private_optimizer, wrap_model_for_private_gradients
from dpppo.rewards.sentiment import SentimentReward
from dpppo.scripts.common import (
    create_monitor,
    generate_responses,
    maybe_apply_lora,
    output_dir,
    privacy_delta,
    privacy_report_extra,
    resolve_noise_multiplier,
    save_model_and_tokenizer,
)
from dpppo.trainers.dpppo_trainer import DPPPOTrainer, DPPPOTrainerConfig
from dpppo.trainers.sft import SFTTrainer, SFTTrainerConfig
from dpppo.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IMDb DP SFT + DPPPO reproduction.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    seed_everything(config.training.seed)

    monitor = create_monitor(config)
    tokenizer = load_tokenizer(
        config.model.name,
        config.model.tokenizer_name,
        cache_dir=config.model.cache_dir,
        local_files_only=config.model.local_files_only,
    )
    raw = load_imdb(split=config.data.split, dataset_name=config.data.name)
    splits = select_dataset_splits(raw, config.data.split_ratios, config.training.seed)

    monitor.start_stage("sft")
    sft_dataset = prepare_imdb_sft_dataset(
        splits["sft"],
        tokenizer=tokenizer,
        max_length=config.data.max_length,
        text_column=config.data.text_column,
    )
    sft_model = maybe_apply_lora(
        load_causal_lm(
            config.model.name,
            cache_dir=config.model.cache_dir,
            local_files_only=config.model.local_files_only,
        ),
        config,
    )
    sft_steps = _num_steps(len(sft_dataset), config.training.per_device_train_batch_size, config.training.num_train_epochs)
    sft_noise = resolve_noise_multiplier(config, len(sft_dataset), sft_steps, config.training.per_device_train_batch_size)
    sft_delta = privacy_delta(config, len(sft_dataset))
    sft_trainer = SFTTrainer(
        model=sft_model,
        config=SFTTrainerConfig(
            batch_size=config.training.per_device_train_batch_size,
            learning_rate=config.training.learning_rate,
            num_epochs=config.training.num_train_epochs,
            max_steps=config.training.max_steps,
            weight_decay=config.training.weight_decay,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            private=config.privacy.enabled,
            noise_multiplier=sft_noise,
            max_grad_norm=config.privacy.max_grad_norm,
            target_delta=sft_delta,
            secure_rng=config.privacy.secure_rng,
        ),
        train_dataset=sft_dataset,
        data_collator=CausalLMCollator(tokenizer),
        monitor=monitor,
    )
    sft_result = sft_trainer.fit()
    sft_dir = output_dir(config, "sft")
    save_model_and_tokenizer(sft_model, tokenizer, sft_dir)
    monitor.stop_stage(extra=sft_result)

    monitor.start_stage("ppo")
    policy = load_value_head_model(
        str(sft_dir),
        cache_dir=config.model.cache_dir,
        local_files_only=config.model.local_files_only,
    )
    reference = create_reference_model(policy)
    ppo_steps = compute_ppo_optimizer_steps(
        dataset_size=len(splits["ppo"]),
        batch_size=config.ppo.batch_size,
        mini_batch_size=config.ppo.mini_batch_size,
        ppo_epochs=config.ppo.ppo_epochs,
    )
    ppo_tracker = None
    if config.privacy.enabled:
        policy = wrap_model_for_private_gradients(policy)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.ppo.learning_rate)
    if config.privacy.enabled:
        ppo_noise = resolve_noise_multiplier(config, len(splits["ppo"]), ppo_steps, config.ppo.mini_batch_size)
        ppo_delta = privacy_delta(config, len(splits["ppo"]))
        ppo_sample_rate = compute_sample_rate(config.ppo.mini_batch_size, len(splits["ppo"]))
        ppo_tracker = PrivacyTracker(
            noise_multiplier=ppo_noise,
            sample_rate=ppo_sample_rate,
            delta=ppo_delta,
            accountant=config.privacy.accountant,
        )
        optimizer = make_private_optimizer(
            optimizer,
            noise_multiplier=ppo_noise,
            max_grad_norm=config.privacy.max_grad_norm,
            expected_batch_size=config.ppo.mini_batch_size,
        )
    ppo_trainer = DPPPOTrainer(
        model=policy,
        ref_model=reference,
        optimizer=optimizer,
        config=DPPPOTrainerConfig(
            batch_size=config.ppo.batch_size,
            mini_batch_size=config.ppo.mini_batch_size,
            ppo_epochs=config.ppo.ppo_epochs,
            privacy_enabled=config.privacy.enabled,
            learning_rate=config.ppo.learning_rate,
            kl_coef=config.ppo.kl_coef,
            gamma=config.ppo.gamma,
            lam=config.ppo.lam,
            cliprange=config.ppo.cliprange,
            cliprange_value=config.ppo.cliprange_value,
            vf_coef=config.ppo.vf_coef,
            seed=config.training.seed,
        ),
        monitor=monitor,
        privacy_tracker=ppo_tracker,
    )
    reward_fn = SentimentReward(
        model_name=config.model.reward_model_name or "cardiffnlp/twitter-roberta-base-sentiment",
        cache_dir=config.model.cache_dir,
        local_files_only=config.model.local_files_only,
    )
    ppo_dataset = prepare_imdb_ppo_dataset(
        splits["ppo"],
        tokenizer=tokenizer,
        seed=config.training.seed,
        min_prompt_tokens=config.data.prompt_min_tokens,
        max_prompt_tokens=config.data.prompt_max_tokens,
        text_column=config.data.text_column,
    )
    loader = DataLoader(ppo_dataset, batch_size=config.ppo.batch_size, shuffle=True, collate_fn=_ppo_collate)
    for step, batch in enumerate(loader, start=1):
        queries = [torch.tensor(ids, dtype=torch.long) for ids in batch["input_ids"]]
        responses = generate_responses(policy, tokenizer, queries, config.ppo.max_new_tokens)
        texts = [query + tokenizer.decode(response, skip_special_tokens=True) for query, response in zip(batch["query"], responses)]
        rewards = reward_fn(texts)
        ppo_trainer.step(queries, responses, rewards, step_id=step)
    ppo_dir = output_dir(config, "ppo")
    save_model_and_tokenizer(policy, tokenizer, ppo_dir)
    ppo_extra = ppo_tracker.report().as_dict() if ppo_tracker is not None else {}
    monitor.stop_stage(extra=ppo_extra)
    monitor.close()


def _num_steps(dataset_size: int, batch_size: int, epochs: int) -> int:
    return max(1, ((dataset_size + batch_size - 1) // batch_size) * max(epochs, 1))


def _ppo_collate(features):
    return {key: [feature[key] for feature in features] for key in features[0]}


if __name__ == "__main__":
    main()
