# coding=utf-8
# Copyright 2022 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
#import mlflow
from dataclasses import dataclass, field
from typing import Optional
import logging
import os
import os.path as osp
import sys
import argparse

import dp_ppo

import torch
import datasets
from datasets import load_dataset
from tqdm import tqdm
import transformers
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    HfArgumentParser, 
    pipeline,
    DefaultFlowCallback,
)

from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, set_seed
from trl.core import LengthSampler

from dp_ppo.layers.dp_merged_linear import mark_only_lora_as_trainable
from dp_ppo.module_modification import convert_gpt2_attention_to_lora

from helper import print_allocated_memory

logger = logging.getLogger(__name__)

tqdm.pandas()

########################################################################
# This is a fully working simple example to use trl with accelerate.
#
# This example fine-tunes a GPT2 model on the IMDB dataset using PPO
# (proximal policy optimization).
# in any of the following settings (with the same script):
#   - single CPU or single GPU
#   - multi GPUS (using PyTorch distributed mode)
#   - multi GPUS (using DeepSpeed ZeRO-Offload stages 1 & 2)
#   - fp16 (mixed-precision) or fp32 (normal precision)
#
# To run it in each of these various modes, first initialize the accelerate
# configuration with `accelerate config`
#
########################################################################


# We first define the configuration of the experiment, defining the model, the dataset,
# the training parameters, and the PPO parameters.
# Check the default arguments in the `PPOConfig` class for more details.
# If you want to log with tensorboard, add the kwarg
# `accelerator_kwargs={"logging_dir": PATH_TO_LOGS}` to the PPOConfig.
# Define and parse arguments.

@dataclass
class DataArguments:
    dataset_name: str = field(default="../", metadata={
        "help": "Dataset name in HuggingFace, e.g. 'wikitext'"
    })

    n_samples: int = field(default=20000, metadata={
        "help": "number of samples to generate"
    })


@dataclass
class ModelArguments:
    model_name: Optional[str] = field(default="gpt2", metadata={"help": "the model name"})

    model_dir: str = field(default="model_dir", metadata={
        "help": "directory of SFT model"
    })

    reward_model_dir: str = field(default="reward_model_dir", metadata={
        "help": "directory of reward model"
    })    

    lora_dim: int = field(default=0, metadata={
        "help": "LoRA dimension; 0 means LoRA is disabled"
    })

    sequence_len: int = field(default=560, metadata={
        "help": "Model sequence length"
    })

    lora_dropout: float = field(default=0.0, metadata={
        "help": "Dropout probability for LoRA layers"
    })

    lora_alpha: int = field(default=32, metadata={
        "help": "LoRA attention alpha"
    })

@dataclass
class Arguments:
    train: dp_ppo.TrainingArguments
    privacy: dp_ppo.PrivacyArguments
    model: ModelArguments
    data: DataArguments

def convert_model(checkpoint_path):
    sd = torch.load(osp.join(checkpoint_path, "pytorch_model.bin"), map_location="cpu")
    state_dict = {}
    for key, value in sd.items():
        key = key.replace("_module.module.", "")
        state_dict[key] = value

    return state_dict

arg_parser = HfArgumentParser((dp_ppo.TrainingArguments, dp_ppo.PrivacyArguments, ModelArguments, DataArguments))
train_args, privacy_args, model_args, data_args = arg_parser.parse_args_into_dataclasses()

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

log_level = train_args.get_process_log_level()
logger.setLevel(log_level)
datasets.utils.logging.set_verbosity(log_level)
transformers.utils.logging.set_verbosity(log_level)
transformers.utils.logging.enable_default_handler()
transformers.utils.logging.enable_explicit_format()

# Log on each process the small summary:
logger.warning(
    f"Process rank: {train_args.local_rank}, device: {train_args.device}, n_gpu: {train_args.n_gpu}, "
    f"distributed training: {bool(train_args.local_rank != -1)}, 16-bits training: {train_args.fp16}"
)
logger.info(f"Training/evaluation parameters {train_args}")

config = PPOConfig(
    model_name=model_args.model_name,
    learning_rate=train_args.learning_rate,
    log_with=train_args.log_with,
    mini_batch_size=train_args.mini_batch_size,
    batch_size=train_args.batch_size,
    ppo_epochs=train_args.ppo_epochs,
)

# set seed before initializing value head for deterministic eval
set_seed(config.seed)


# load the trained reward model
reward_pipe = pipeline("text-classification", 
                       model=model_args.reward_model_dir, 
                       tokenizer=model_args.reward_model_dir,
                       device=train_args.device)
print('loading reward model done!')

# We then define the arguments to pass to the reward model pipeline.
# We set `return_all_scores` to True to get the sentiment score for each token.
pipe_kwargs = {"return_all_scores": True, "function_to_apply": "none", "batch_size": 16}


device = 0 if torch.cuda.is_available() else "cpu"  # to avoid a `pipeline` bug
#device = "cpu"

def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])

# Load data
# dataset = load_dataset(
#     'json', 
#     data_files=osp.join(data_args.dataset_name, 'tldr-training-data-d3-hq-gpt2.jsonl'),
# )['train'].select(range(data_args.n_samples))
# dataset = load_dataset('json', data_files='train.jsonl')
dataset = load_dataset('json', data_files='tldr-training-data-d3-hq-gpt2.jsonl')['train'].select(range(data_args.n_samples))
# dataset = dataset['train']
print(f'the number of RLHF training samples: {len(dataset)}')

# Load tokenizer
tokenizer = transformers.AutoTokenizer.from_pretrained(model_args.model_dir)
num_added_toks = tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# Load model
def initialize_model():
    model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name)
    model.pretrained_model.resize_token_embeddings(len(tokenizer))
    if model_args.model_dir:
        state_dict = convert_model(model_args.model_dir)
        model.pretrained_model.load_state_dict(state_dict)
    model = model.to(train_args.device)
    return model

model = initialize_model()
ref_model = initialize_model()


# Tokenize data
def preprocess_function(examples):
    # 1. prepare the input format required by the RLHF model
    batch_content = []
    for t in range(len(examples['content'])):
        text_content = examples['content'][t] + " tldr:"
        batch_content.append(text_content)

    result_content = tokenizer(batch_content, padding=False)

    # 2. prepare the input format required by the reward model
    result_content['query'] = copy.deepcopy(result_content['input_ids'])
    for i in range(len(result_content['query'])):
        result_content['query'][i] = " " + reward_pipe.tokenizer.bos_token + " " + examples['content'][i]
    return result_content

with train_args.main_process_first(desc="tokenizing dataset"):
    dataset = dataset.map(
        preprocess_function,
        batched=True, desc="tokenizing dataset",
        remove_columns=dataset.column_names)
    
    dataset.set_format(type="torch")

print('building dataset done!')



if model_args.lora_dim > 0:
    from dp_ppo.grad_sample.lora import lora_layer
else:
    from dp_ppo.grad_sample.transformers import conv_1d



if model_args.lora_dim > 0:
    model.pretrained_model.transformer = convert_gpt2_attention_to_lora(
        model.pretrained_model.transformer, r=model_args.lora_dim, lora_alpha=model_args.lora_alpha, lora_dropout=model_args.lora_dropout,
        enable_lora=[True, False, True], merge_weights=False
    )
    mark_only_lora_as_trainable(model)

# if train_args.local_rank == 0 or train_args.local_rank == -1:
#     print(f"Total number of parameters of the model: {model.num_parameters(only_trainable=False)}")
#     print(f"Fine-tuned number of parameters of the model: {model.num_parameters(only_trainable=True)}")


# We then build the PPOTrainer, passing the model, the reference model, the tokenizer
ppo_trainer = dp_ppo.dp_utils_no_acc.OpacusDPPPOTrainerNoAcc(
    config=config, 
    model=model, 
    ref_model=ref_model, 
    tokenizer=tokenizer, 
    dataset=dataset, 
    data_collator=collator,
    train_args=train_args,
    privacy_args=privacy_args)

print('PPO trainer init done!')



print_allocated_memory(device=device, desc='loading the models and the pipeline')

# We then define the arguments to pass to the `generate` function. These arguments
# are passed to the `generate` function of the PPOTrainer, which is a wrapper around
# the `generate` function of the trained model.
generation_kwargs = {
    "min_length": -1,
    "max_length": model_args.sequence_len,
    "top_k": 0.0,
    "top_p": 1.0,
    "do_sample": True,
    "pad_token_id": tokenizer.pad_token_id,
    "eos_token_id": tokenizer.eos_token_id,
}
# generation_kwargs = {"num_beams": 5, "no_repeat_ngram_size": 3,
#                       "num_return_sequences": 1, "early_stopping": True, "max_length": model_args.sequence_len,
#                       "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id}


for epoch in tqdm(range(train_args.epoch)):
    for iter, batch in tqdm(enumerate(ppo_trainer.dataloader)):

        query_tensors = batch["input_ids"]

        response_tensors = ppo_trainer.generate(
            query_tensor=query_tensors,
            length_sampler=None,
            batch_size=16,
            return_prompt=False,
            **generation_kwargs
        )

        batch["response"] = [tokenizer.decode(r.squeeze(), skip_special_tokens=True) 
                            for r in response_tensors]

        # Compute reward value
        # using r + q to be consistent with the format of the reward model
        texts = [r + q for q, r in zip(batch["query"], batch["response"])]
        pipe_outputs = reward_pipe(texts, **pipe_kwargs)

        rewards = [torch.tensor(output[0]["score"]) for output in pipe_outputs]
        print(f"Outer loop rewards: {torch.mean(torch.stack(rewards))}")

        # Run PPO step
        response_tensors = [x[x != tokenizer.pad_token_id] for x in response_tensors]
        stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
        print_allocated_memory(device=device, desc='step')
        ppo_trainer.log_stats(stats, batch, rewards)

        print(f'[epoch {epoch}, iter {iter}] rewards = {rewards}, reward mean = {torch.mean(torch.stack(rewards))}')
        print(f'global step = {ppo_trainer.state.global_step}')

    # perform gradient clipping if needed
    ppo_trainer.clip_decay_if_needed()


# with mlflow.start_run() as run:
#     for epoch in tqdm(range(train_args.epoch)):
#         for iter, batch in tqdm(enumerate(ppo_trainer.dataloader)):

#             query_tensors = batch["input_ids"]

#             response_tensors = ppo_trainer.generate(
#                 query_tensor=query_tensors,
#                 length_sampler=None,
#                 batch_size=8,
#                 return_prompt=False,
#                 **generation_kwargs
#             )

#             batch["response"] = [tokenizer.decode(r.squeeze(), skip_special_tokens=True) 
#                                 for r in response_tensors]

#             # Compute reward value
#             # using r + q to be consistent with the format of the reward model
#             texts = [r + q for q, r in zip(batch["query"], batch["response"])]
#             pipe_outputs = reward_pipe(texts, **pipe_kwargs)

#             rewards = [torch.tensor(output[0]["score"]) for output in pipe_outputs]

#             # Run PPO step
#             stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
#             print_allocated_memory(device=device, desc='step')
#             ppo_trainer.log_stats(stats, batch, rewards)

#             print(f'[epoch {epoch}, iter {iter}] rewards = {rewards}, reward mean = {torch.mean(torch.stack(rewards))}')
#             print(f'global step = {ppo_trainer.state.global_step}')

#         # perform gradient clipping if needed
#         ppo_trainer.clip_decay_if_needed()

#     model.save_pretrained(train_args.output_dir)
#     tokenizer.save_pretrained(train_args.output_dir)

# print('global_step', ppo_trainer.state.global_step)
# print('num_steps', ppo_trainer.num_steps)

# assert ppo_trainer.state.global_step <= ppo_trainer.num_steps, \
#     f'global_step = {ppo_trainer.state.global_step} > ppo_trainer.num_steps = {ppo_trainer.num_steps}'

# eps_prv = ppo_trainer.get_prv_epsilon()
# eps_rdp = ppo_trainer.get_rdp_epsilon()

# print('final_epsilon_prv', eps_prv)
# print('final_epsilon_rdp', eps_rdp)
