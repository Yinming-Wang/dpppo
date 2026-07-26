from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dpppo.config import load_experiment_config
from dpppo.data.collators import CausalLMCollator, PreferenceDataCollator
from dpppo.data.splits import select_dataset_splits
from dpppo.data.summarization import (
    format_ppo_prompt,
    format_preference_pair,
    format_sft_sample,
    load_openai_preferences,
    load_tldr,
    tokenize_preference_pair,
)
from dpppo.models.loading import create_reference_model, load_causal_lm, load_reward_model, load_tokenizer, load_value_head_model
from dpppo.privacy.accounting import PrivacyTracker, compute_ppo_optimizer_steps, compute_sample_rate
from dpppo.privacy.opacus_utils import make_private_optimizer, wrap_model_for_private_gradients
from dpppo.rewards.summarization import RewardModelScorer
from dpppo.scripts.common import (
    create_monitor,
    generate_responses,
    maybe_apply_lora,
    output_dir,
    privacy_delta,
    resolve_noise_multiplier,
    save_model_and_tokenizer,
)
from dpppo.trainers.dpppo_trainer import DPPPOTrainer, DPPPOTrainerConfig
from dpppo.trainers.reward_modeling import RewardModelTrainer, RewardModelTrainerConfig
from dpppo.trainers.sft import SFTTrainer, SFTTrainerConfig
from dpppo.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Run summarization DP SFT + DP reward model + DPPPO reproduction.")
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
    raw = load_tldr(split=config.data.split, dataset_name=config.data.name)
    splits = select_dataset_splits(raw, config.data.split_ratios, config.training.seed)

    monitor.start_stage("sft")
    sft_dataset = splits["sft"].map(
        lambda sample: format_sft_sample(
            sample,
            tokenizer=tokenizer,
            max_length=config.data.max_length,
            post_column=config.data.text_column,
            summary_column=config.data.summary_column,
        )
    )
    sft_model = maybe_apply_lora(
        load_causal_lm(
            config.model.name,
            cache_dir=config.model.cache_dir,
            local_files_only=config.model.local_files_only,
        ),
        config,
    )
    sft_noise = resolve_noise_multiplier(
        config,
        len(sft_dataset),
        _num_steps(len(sft_dataset), config.training.per_device_train_batch_size, config.training.num_train_epochs),
        config.training.per_device_train_batch_size,
    )
    sft_delta = privacy_delta(config, len(sft_dataset))
    sft_result = SFTTrainer(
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
    ).fit()
    sft_dir = output_dir(config, "sft")
    save_model_and_tokenizer(sft_model, tokenizer, sft_dir)
    monitor.stop_stage(extra=sft_result)

    monitor.start_stage("reward_model")
    from dpppo.data.splits import select_fraction

    preference_data = load_openai_preferences(split=config.data.preference_split)
    preference_data = select_fraction(preference_data, config.data.preference_fraction, config.training.seed)
    preference_data = preference_data.map(lambda sample: format_preference_pair(sample, separator="\nTL;DR: "))
    preference_data = preference_data.map(lambda sample: tokenize_preference_pair(sample, tokenizer=tokenizer, max_length=config.data.max_length))
    reward_model = maybe_apply_lora(
        load_reward_model(
            config.model.name,
            cache_dir=config.model.cache_dir,
            local_files_only=config.model.local_files_only,
        ),
        config,
        task_type="SEQ_CLS",
    )
    reward_noise = resolve_noise_multiplier(
        config,
        len(preference_data),
        _num_steps(len(preference_data), config.training.per_device_train_batch_size, config.training.num_train_epochs),
        config.training.per_device_train_batch_size,
    )
    reward_delta = privacy_delta(config, len(preference_data))
    reward_result = RewardModelTrainer(
        model=reward_model,
        config=RewardModelTrainerConfig(
            batch_size=config.training.per_device_train_batch_size,
            learning_rate=config.training.learning_rate,
            num_epochs=config.training.num_train_epochs,
            max_steps=config.training.max_steps,
            weight_decay=config.training.weight_decay,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            private=config.privacy.enabled,
            noise_multiplier=reward_noise,
            max_grad_norm=config.privacy.max_grad_norm,
            target_delta=reward_delta,
            secure_rng=config.privacy.secure_rng,
        ),
        train_dataset=preference_data,
        data_collator=PreferenceDataCollator(tokenizer),
        monitor=monitor,
    ).fit()
    reward_dir = output_dir(config, "reward_model")
    save_model_and_tokenizer(reward_model, tokenizer, reward_dir)
    monitor.stop_stage(extra=reward_result)

    monitor.start_stage("ppo")
    policy = load_value_head_model(
        str(sft_dir),
        cache_dir=config.model.cache_dir,
        local_files_only=config.model.local_files_only,
    )
    reference = create_reference_model(policy)
    scorer = RewardModelScorer(reward_model, tokenizer)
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
    ppo_dataset = splits["ppo"].map(
        lambda sample: format_ppo_prompt(
            sample,
            tokenizer=tokenizer,
            max_length=config.data.max_length,
            post_column=config.data.text_column,
        )
    )
    loader = DataLoader(ppo_dataset, batch_size=config.ppo.batch_size, shuffle=True, collate_fn=_ppo_collate)
    for step, batch in enumerate(loader, start=1):
        queries = [torch.tensor(ids, dtype=torch.long) for ids in batch["input_ids"]]
        responses = generate_responses(policy, tokenizer, queries, config.ppo.max_new_tokens)
        texts = [query + tokenizer.decode(response, skip_special_tokens=True) for query, response in zip(batch["query"], responses)]
        rewards = scorer(texts)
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
