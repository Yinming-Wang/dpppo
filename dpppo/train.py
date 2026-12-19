"""Train the Reddit policy-stage DP-PPO baseline using the existing SFT and reward models."""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory

from ppo import ActorCritic, generalized_advantage, ppo_loss
from privacy import PrivateGradient, calibrate_noise, poisson_indices
import torch


ROOT = Path(__file__).resolve().parent
REDDIT_ROOT = ROOT.parent / 'reddit'
DATASET = 'openai/summarize_from_feedback'


def serialized_epsilon(value):
    return 'inf' if value == math.inf else value


def accountant_name(target_epsilon):
    return 'none (zero-noise baseline)' if target_epsilon == math.inf else 'Opacus RDP (Poisson sampling)'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-init', type=Path, default=REDDIT_ROOT / 'checkpoints/sft')
    parser.add_argument('--reward-model-dir', type=Path, default=REDDIT_ROOT / 'checkpoints/reward')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume-policy-from', type=Path,
                        help='Continue from saved actor weights with a fresh value head and optimizer')
    parser.add_argument('--target-epsilon', type=float, required=True,
                        help='Target for the entire PPO stage; inf runs the zero-noise clipped-gradient control')
    parser.add_argument('--delta', type=float, default=1e-5)
    parser.add_argument('--steps', type=int, default=2000, help='Number of Poisson-sampled optimizer updates')
    parser.add_argument('--sample-rate', type=float, default=0.001, help='Fixed inclusion probability per D3 row and update')
    parser.add_argument('--gradient-normalizer', type=float, default=32.0, help='Fixed public denominator for the noisy gradient sum')
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--noise-multiplier', type=float, help='Optional override, checked against the requested budget')
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--rollout-refresh-steps', type=int, default=4, help='Refresh the old policy every N independent updates')
    parser.add_argument('--clip-range', type=float, default=0.2)
    parser.add_argument('--value-coefficient', type=float, default=0.5)
    parser.add_argument('--kl-beta', type=float, default=0.02)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--gae-lambda', type=float, default=0.95)
    parser.add_argument('--max-prompt-tokens', type=int, default=512)
    parser.add_argument('--max-new-tokens', type=int, default=96)
    parser.add_argument('--rollout-batch-size', type=int, default=8,
                        help='Number of Poisson-sampled prompts generated together per batch')
    parser.add_argument('--save-every', type=int, default=500, help='0 saves the final checkpoint only')
    parser.add_argument('--seed', type=int, default=42, help='Public seed for model initialization only')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    if (args.steps < 1 or args.rollout_refresh_steps < 1 or args.save_every < 0
            or args.max_prompt_tokens < 32 or args.max_new_tokens < 1 or args.rollout_batch_size < 1):
        parser.error('Invalid step count, save interval, or token limit.')
    if math.isnan(args.target_epsilon) or args.target_epsilon <= 0:
        parser.error('--target-epsilon must be positive or inf.')
    if not 0 < args.delta < 1 or not 1e-8 <= args.sample_rate <= 1:
        parser.error('--delta must be in (0, 1) and --sample-rate in [1e-8, 1].')
    for value in (args.gradient_normalizer, args.max_grad_norm, args.learning_rate):
        if not math.isfinite(value) or value <= 0:
            parser.error('The gradient normalizer, clipping norm and learning rate must be finite and positive.')
    if args.noise_multiplier is not None:
        if args.target_epsilon == math.inf:
            if args.noise_multiplier != 0.0:
                parser.error('epsilon=inf requires zero noise; omit --noise-multiplier or use 0.')
        elif not math.isfinite(args.noise_multiplier) or args.noise_multiplier <= 0:
            parser.error('--noise-multiplier must be finite and positive for finite epsilon.')
    if not 0 < args.clip_range < 1 or not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        parser.error('Invalid PPO clip range, gamma or GAE lambda.')
    if any(not math.isfinite(v) or v < 0 for v in (args.kl_beta, args.value_coefficient)):
        parser.error('KL beta and the value coefficient must be finite and nonnegative.')
    return args


def repository_modules():
    """Use the existing project assets without coupling it to this trainer."""
    cache = ROOT.parent / 'imdb' / '.hf_cache'
    if cache.is_dir():
        os.environ.setdefault('HF_HOME', str(cache))
    sys.path.insert(0, str(REDDIT_ROOT))
    from data import dataset_utils
    from models import lora_utils
    from reward import modeling_reward

    return dataset_utils, lora_utils, modeling_reward


def load_actor(path, models, tokenizer):
    actor = models.load_causal_lm_with_lora(str(path), torch_dtype=torch.float32)
    models.align_tokenizer_and_model_embeddings(actor, tokenizer)
    with torch.no_grad():
        embeddings = actor.get_input_embeddings().weight
        embeddings[tokenizer.pad_token_id].copy_(embeddings[tokenizer.eos_token_id])
    return actor


def load_models(args, device, models, rewards):
    tokenizer = models.load_tokenizer(str(args.policy_init))
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError('The SFT tokenizer must have EOS and pad tokens.')
    actor = load_actor(args.policy_init, models, tokenizer)
    context = getattr(actor.config, 'max_position_embeddings', 1024)
    if args.max_prompt_tokens + args.max_new_tokens > context:
        raise ValueError(f'Prompt plus response exceeds the policy context length ({context}).')
    policy = ActorCritic(actor, rewards.infer_hidden_size(actor)).eval()
    reference = deepcopy(policy).requires_grad_(False).to(device)
    if args.resume_policy_from is not None:
        policy.language_model = load_actor(args.resume_policy_from, models, tokenizer)
        policy.eval()
    rollout_policy = deepcopy(policy).requires_grad_(False).to(device)
    policy.to(device)

    reward_backbone = models.load_causal_lm_with_lora(str(args.reward_model_dir), torch_dtype=torch.float32)
    reward_model = rewards.RewardModel(reward_backbone, hidden_size=rewards.infer_hidden_size(reward_backbone))
    state = torch.load(args.reward_model_dir / 'reward_model.pt', map_location='cpu', weights_only=True)
    loaded = reward_model.load_state_dict(state, strict=False)
    if any(key.startswith('value_head.') for key in loaded.missing_keys):
        raise ValueError('The reward checkpoint does not contain the trained scalar head.')
    models.align_tokenizer_and_model_embeddings(reward_model.backbone, tokenizer)
    reward_model.requires_grad_(False).eval().to(device)
    return tokenizer, policy, rollout_policy, reference, reward_model


def example_loss(prompt, args, device, tokenizer, policy, rollout_policy, reference, reward_model, format_prompt):
    formatted = format_prompt(prompt, tokenizer=tokenizer, max_length=args.max_prompt_tokens)
    inputs = tokenizer(formatted, return_tensors='pt', truncation=True, max_length=args.max_prompt_tokens).to(device)
    prompt_length = inputs.input_ids.size(1)
    with torch.no_grad():
        # A separate random draw per record avoids data-dependent RNG consumption
        # by one rollout becoming an input to the next record's gradient.
        torch.manual_seed(secrets.randbits(64))
        tokens = rollout_policy.language_model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
            temperature=1.0, top_k=0, top_p=1.0,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
        completion = tokenizer.decode(tokens[0, prompt_length:], skip_special_tokens=True)
        reward_input = tokenizer(formatted + ' ' + completion, return_tensors='pt', truncation=True,
                                 max_length=min(768, args.max_prompt_tokens + args.max_new_tokens)).to(device)
        terminal_reward = reward_model(reward_input.input_ids, reward_input.attention_mask)[0].float()
        old_logprobs, old_values = rollout_policy.response_stats(tokens, prompt_length)
        reference_logprobs, _ = reference.response_stats(tokens, prompt_length, values=False)
        token_rewards = -args.kl_beta * (old_logprobs - reference_logprobs)
        token_rewards[-1] += terminal_reward
        advantages, returns = generalized_advantage(token_rewards, old_values, gamma=args.gamma, lam=args.gae_lambda)

    logprobs, values = policy.response_stats(tokens, prompt_length)
    return ppo_loss(logprobs, values, old_logprobs, advantages, returns,
                    clip_range=args.clip_range, value_coefficient=args.value_coefficient)


def iter_example_losses(prompt_list, args, device, tokenizer, policy, rollout_policy, reference,
                        reward_model, format_prompt, batch_size):
    """Yield per-example PPO losses while batching generation/reward/no-grad forwards."""
    for chunk_start in range(0, len(prompt_list), batch_size):
        chunk_prompts = prompt_list[chunk_start:chunk_start + batch_size]
        formatted = [format_prompt(prompt, tokenizer=tokenizer, max_length=args.max_prompt_tokens)
                     for prompt in chunk_prompts]
        enc = tokenizer(formatted, return_tensors='pt', padding=True, truncation=True,
                        max_length=args.max_prompt_tokens)
        input_ids = enc['input_ids'].to(device)
        prompt_mask = enc['attention_mask'].to(device)
        prompt_width = input_ids.size(1)
        batch_size_now = input_ids.size(0)
        with torch.no_grad():
            torch.manual_seed(secrets.randbits(64))
            generated = rollout_policy.language_model.generate(
                input_ids=input_ids, attention_mask=prompt_mask,
                max_new_tokens=args.max_new_tokens, do_sample=True,
                temperature=1.0, top_k=0, top_p=1.0,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
            response_ids = generated[:, prompt_width:]
            response_mask = (response_ids != tokenizer.pad_token_id).long()
            completions = [tokenizer.decode(response_ids[i], skip_special_tokens=True)
                           for i in range(batch_size_now)]
            reward_texts = [formatted[i] + ' ' + completions[i] for i in range(batch_size_now)]
            reward_inputs = tokenizer(
                reward_texts, return_tensors='pt', padding=True, truncation=True,
                max_length=min(768, args.max_prompt_tokens + args.max_new_tokens),
            ).to(device)
            terminal_rewards = reward_model(reward_inputs['input_ids'],
                                            reward_inputs['attention_mask']).float()
            full_mask = torch.cat([prompt_mask, response_mask], dim=1)
            old_logprobs, old_values = rollout_policy.response_stats_masked(
                generated, prompt_width, full_mask, values=True)
            reference_logprobs, _ = reference.response_stats_masked(
                generated, prompt_width, full_mask, values=False)
        for i in range(batch_size_now):
            length = int(response_mask[i].sum().item())
            if length <= 0:
                continue
            old_lp_i = old_logprobs[i, :length]
            old_v_i = old_values[i, :length]
            ref_lp_i = reference_logprobs[i, :length]
            token_rewards = -args.kl_beta * (old_lp_i - ref_lp_i)
            token_rewards = token_rewards.clone()
            token_rewards[-1] = token_rewards[-1] + terminal_rewards[i]
            advantages, returns = generalized_advantage(
                token_rewards, old_v_i, gamma=args.gamma, lam=args.gae_lambda)
            row_tokens = generated[i:i + 1]
            row_mask = full_mask[i:i + 1]
            logprobs, values = policy.response_stats_masked(
                row_tokens, prompt_width, row_mask, values=True)
            logprobs = logprobs[0, :length]
            values = values[0, :length]
            yield ppo_loss(logprobs, values, old_lp_i, advantages, returns,
                           clip_range=args.clip_range, value_coefficient=args.value_coefficient)


def save_model(directory, policy, tokenizer, metadata, step, epsilon):
    summary = dict(metadata, completed_steps=step, accounted_epsilon=serialized_epsilon(epsilon))
    with TemporaryDirectory(prefix='.checkpoint-', dir=directory.parent) as staging:
        checkpoint = Path(staging) / directory.name
        policy.language_model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        with (checkpoint / 'training_summary.json').open('x', encoding='utf-8') as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        checkpoint.rename(directory)


def prepare_accounting(args):
    if args.resume_policy_from is None:
        noise, accountant = calibrate_noise(args.target_epsilon, args.delta, args.sample_rate,
                                            args.steps, args.noise_multiplier)
        return 0, noise, accountant

    saved = json.loads((args.resume_policy_from / 'training_summary.json').read_text(encoding='utf-8'))
    runtime_settings = {'device', 'output_dir', 'save_every', 'noise_multiplier', 'resume_policy_from'}
    expected = {name: str(value.resolve()) if isinstance(value, Path) else value
                for name, value in vars(args).items() if name not in runtime_settings}
    expected['target_epsilon'] = serialized_epsilon(args.target_epsilon)
    expected.update(dataset=DATASET, dataset_config='comparisons', training_split='train / D3',
                    partition_seed=42, accountant=accountant_name(args.target_epsilon))
    for name, value in expected.items():
        if saved.get(name) != value:
            raise ValueError(f'Continuation setting {name}: expected {saved.get(name)!r}, got {value!r}')
    start_step = saved['completed_steps']
    if type(start_step) is not int or not 0 < start_step < args.steps:
        raise ValueError('The saved step must be between 1 and the planned final step.')
    noise = saved['accounted_noise_multiplier']
    if not math.isfinite(noise) or noise < 0 or (noise == 0 and args.target_epsilon != math.inf):
        raise ValueError('Invalid saved noise multiplier.')
    if args.noise_multiplier is not None and args.noise_multiplier != noise:
        raise ValueError('Continuation must use the saved noise multiplier.')
    noise, accountant = calibrate_noise(args.target_epsilon, args.delta, args.sample_rate, args.steps, noise)
    accountant.history = [(noise, args.sample_rate, start_step)]
    if not math.isclose(accountant.get_epsilon(args.delta), float(saved['accounted_epsilon']), rel_tol=1e-9):
        raise ValueError('Saved epsilon does not match the restored accounting history.')
    return start_step, noise, accountant


def main():
    args = parse_args()
    resuming = args.resume_policy_from is not None
    if args.output_dir.exists() and not resuming:
        raise FileExistsError(f'Output already exists, choose a new directory: {args.output_dir}')
    final_dir = args.output_dir / (f'checkpoint-step-{args.steps}' if resuming else 'final')
    model_paths = [args.policy_init, args.reward_model_dir]
    if resuming:
        model_paths.append(args.resume_policy_from)
    for model in model_paths:
        if not (model / 'adapter_config.json').is_file():
            raise FileNotFoundError(f'Missing local LoRA adapter: {model}')
    if not (args.reward_model_dir / 'reward_model.pt').is_file():
        raise FileNotFoundError(f'Missing reward checkpoint: {args.reward_model_dir}')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but PyTorch does not see a CUDA device.')
    if device.type == 'cuda' and os.environ.get('DPPPO_DISABLE_TF32', '0') != '1':
        # TF32 tensor-core matmuls for FP32 models on Ampere/newer GPUs (e.g. RTX 4090).
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    start_step, multiplier, accountant = prepare_accounting(args)
    intermediate_steps = range(args.save_every or args.steps, args.steps, args.save_every or args.steps)
    destinations = [final_dir, *(args.output_dir / f'checkpoint-step-{step}'
                                 for step in intermediate_steps if step > start_step)]
    for destination in destinations:
        if destination.exists():
            raise FileExistsError(f'Checkpoint already exists: {destination}')
    torch.manual_seed(args.seed)
    datasets, models, rewards = repository_modules()
    data = datasets.load_canonical_feedback_dataset(dataset_name=DATASET, config_name='comparisons', split='train')
    _, _, prompts = datasets.strict_three_way_split(data, seed=42)
    tokenizer, policy, rollout, reference, reward_model = load_models(args, device, models, rewards)
    parameters = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    old_parameters = dict(rollout.named_parameters())
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.learning_rate)
    noise_generator = torch.Generator(device=device).manual_seed(secrets.randbits(64))
    private_gradient = PrivateGradient(parameters.values(), max_norm=args.max_grad_norm, noise_multiplier=multiplier,
                                       normalizer=args.gradient_normalizer, generator=noise_generator)
    metadata = {
        **{name: str(value.resolve()) if isinstance(value, Path) else value for name, value in vars(args).items()},
        'method': 'DP-PPO (policy stage)', 'dataset': DATASET, 'dataset_config': 'comparisons',
        'training_split': 'train / D3', 'partition_seed': 42, 'device_used': str(device),
        'privacy_scope': 'one added or removed row in fixed, preassigned D3, conditional on frozen upstream artifacts',
        'accountant': accountant_name(args.target_epsilon), 'accounted_noise_multiplier': multiplier,
    }
    if args.target_epsilon == math.inf:
        metadata.update(target_epsilon='inf', method='PPO (zero-noise clipped-gradient baseline)',
                        privacy_scope='no finite differential privacy guarantee (epsilon=inf)')
    if resuming:
        metadata.update(resume_mode='actor weights only', resumed_from_step=start_step,
                        value_head_reset=True, optimizer_reset=True)
    args.output_dir.mkdir(parents=True, exist_ok=resuming)
    print(f'Policy-stage DP-PPO on {device}: planned steps={args.steps}, target ε={args.target_epsilon:g}, '
          f'δ={args.delta:g}, noise multiplier={multiplier:.4g}', flush=True)
    if resuming:
        print(f'Continuing from step {start_step} with a fresh value head and AdamW state; '
              f'accounted ε={accountant.get_epsilon(args.delta):.4f}', flush=True)
    for step in range(start_step + 1, args.steps + 1):
        if (step - 1) % args.rollout_refresh_steps == 0:
            with torch.no_grad():
                for name, parameter in parameters.items():
                    old_parameters[name].copy_(parameter)
        step_indices = list(poisson_indices(len(prompts), args.sample_rate))
        step_prompts = [prompts[index].prompt for index in step_indices]
        for loss in iter_example_losses(
            step_prompts, args, device, tokenizer, policy, rollout, reference, reward_model,
            datasets.format_prompt, args.rollout_batch_size,
        ):
            private_gradient.add_example(loss)
        private_gradient.step(optimizer)
        accountant.step(noise_multiplier=multiplier, sample_rate=args.sample_rate)
        save_intermediate = args.save_every and step % args.save_every == 0 and step < args.steps
        report_epsilon = (step == start_step + 1 or step % 50 == 0 or step == args.steps or save_intermediate)
        if report_epsilon:
            epsilon = accountant.get_epsilon(delta=args.delta)
            print(f'step={step}/{args.steps} accounted ε={epsilon:.4f}', flush=True)
        else:
            print(f'step={step}/{args.steps}', flush=True)
        if save_intermediate:
            save_model(args.output_dir / f'checkpoint-step-{step}', policy, tokenizer, metadata, step, epsilon)
    save_model(final_dir, policy, tokenizer, metadata, args.steps, epsilon)
    print(f'Final policy: {final_dir.resolve()}', flush=True)


if __name__ == '__main__':
    main()
