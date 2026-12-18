"""Score a DP-PPO checkpoint under the saved Reddit DP-Rank-GRPO evaluation protocol."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REDDIT_ROOT = Path(__file__).resolve().parent.parent / 'reddit'
DEFAULT_REFERENCE = (REDDIT_ROOT / 'results/grpo_unique_eval_20261201-170303-656'
                     / 'epsilon_8/step_2000/eval_results.summary.json')
PROTOCOL_FIELDS = ('split', 'seed', 'samples', 'sample_selection', 'max_new_tokens', 'sample_fingerprint')


def comparable_arguments(reference, model, output, *, reward_model=None):
    if reward_model is None:
        reward_model = REDDIT_ROOT / reference['reward_model_path'].replace('\\', '/')
    settings = {
        'model_path': model.resolve(),
        'reward_model_path': reward_model.resolve(),
        'dataset_name': 'openai/summarize_from_feedback',
        'dataset_config': 'comparisons',
        'split': reference['split'],
        'seed': reference['seed'],
        'num_samples': reference['samples'],
        'sample_selection': reference['sample_selection'],
        'max_new_tokens': reference['max_new_tokens'],
        'batch_size': 1,
        'print_every': 10,
        'show_examples': 0,
        'out_jsonl': output.resolve(),
    }
    return [part for key, value in settings.items() for part in ('--' + key, str(value))]


def verify_same_samples(reference, actual):
    for key in PROTOCOL_FIELDS:
        if reference.get(key) is None or actual.get(key) != reference[key]:
            raise ValueError(f'Evaluation mismatch for {key}: expected {reference.get(key)!r}, got {actual.get(key)!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True, type=Path)
    parser.add_argument('--reference-summary', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--reward-model-dir', type=Path,
                        help='Override the reward model while keeping the reference sample protocol')
    parser.add_argument('--out-jsonl', required=True, type=Path)
    args = parser.parse_args()
    model = args.model_path.resolve()
    if not (model / 'adapter_config.json').is_file():
        parser.error('--model-path must point to a saved adapter (e.g. checkpoints/gpt2_dpppo_eps8/final).')
    reference = json.loads(args.reference_summary.read_text(encoding='utf-8-sig'))
    verify_same_samples(reference, reference)
    output = args.out_jsonl.resolve()
    if output.suffix != '.jsonl':
        parser.error('--out-jsonl must end with .jsonl.')
    summary_path = output.with_suffix('.summary.json')
    comparison_path = output.with_suffix('.comparison.json')
    if any(path.exists() for path in (output, summary_path, comparison_path)):
        raise FileExistsError(f'Evaluation outputs already exist for {output}. Choose a new path.')
    output.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    cache = REDDIT_ROOT.parent / 'imdb' / '.hf_cache'
    if cache.is_dir():
        environment.setdefault('HF_HOME', str(cache))
    subprocess.run([sys.executable, str(REDDIT_ROOT / 'scripts/evaluation.py'),
                    *comparable_arguments(reference, model, output, reward_model=args.reward_model_dir)],
                   check=True, cwd=REDDIT_ROOT, env=environment)
    actual = json.loads(summary_path.read_text(encoding='utf-8-sig'))
    verify_same_samples(reference, actual)
    with comparison_path.open('x', encoding='utf-8') as stream:
        json.dump({'reference_summary': str(args.reference_summary.resolve()), 'evaluation_summary': str(summary_path),
                   'sample_fingerprint': actual['sample_fingerprint'], 'protocol_verified': True},
                  stream, ensure_ascii=False, indent=2)
    print(f'Confirmed the same {actual["samples"]} prompts and references: {comparison_path}')


if __name__ == '__main__':
    main()
