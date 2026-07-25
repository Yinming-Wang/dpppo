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


from dataclasses import dataclass, field
from typing import Optional
import os
import os.path as osp
import sys
import argparse

import dp_ppo

import torch
from datasets import load_dataset
from tqdm import tqdm
import transformers
from transformers import AutoTokenizer, HfArgumentParser, pipeline

from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, set_seed
from trl.core import LengthSampler

from dp_transformers.layers.dp_merged_linear import mark_only_lora_as_trainable
from dp_transformers.module_modification import convert_gpt2_attention_to_lora

from helper import print_allocated_memory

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
class ModelArguments:
    # model_name: Optional[str] = field(default="lvwerra/gpt2-imdb", metadata={"help": "the model name"})
    model_name: Optional[str] = field(default="gpt2", metadata={"help": "the model name"})

    lora_dim: int = field(default=0, metadata={
        "help": "LoRA dimension; 0 means LoRA is disabled"
    })

    sequence_len: int = field(default=128, metadata={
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


arg_parser = HfArgumentParser((dp_ppo.TrainingArguments, dp_ppo.PrivacyArguments, ModelArguments))
train_args, privacy_args, model_args = arg_parser.parse_args_into_dataclasses()

# parser = HfArgumentParser(ScriptArguments)
# script_args = parser.parse_args_into_dataclasses()[0]

config = PPOConfig(
    model_name=model_args.model_name,
    learning_rate=train_args.learning_rate,
    log_with=train_args.log_with,
    mini_batch_size=train_args.mini_batch_size,
    batch_size=train_args.batch_size,
    ppo_epochs=train_args.ppo_epochs,
)


# We then define the arguments to pass to the sentiment analysis pipeline.
# We set `return_all_scores` to True to get the sentiment score for each token.
sent_kwargs = {"return_all_scores": True, "function_to_apply": "none", "batch_size": 16}


# Below is an example function to build the dataset. In our case, we use the IMDB dataset
# from the `datasets` library. One should customize this function to train the model on
# its own dataset.
def build_dataset(config, dataset_name="imdb", input_min_text_length=2, input_max_text_length=8):
    """
    Build dataset for training. This builds the dataset from `load_dataset`, one should
    customize this function to train the model on its own dataset.

    Args:
        dataset_name (`str`):
            The name of the dataset to be loaded.

    Returns:
        dataloader (`torch.utils.data.DataLoader`):
            The dataloader for the dataset.
    """
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    # load imdb with datasets
    if train_args.synthetic:
        ds = load_dataset("json", data_files=os.path.join(
            train_args.input_dir, train_args.input_filename))
        ds = ds["train"]
        print('load synthetic data done!')
    else:        
        ds = load_dataset(dataset_name, split="train")
        print('load raw data done!')

    ds = ds.rename_columns({"text": "review"})
    ds = ds.filter(lambda x: len(x["review"]) > 200, batched=False)

    input_size = LengthSampler(input_min_text_length, input_max_text_length)

    def tokenize(sample):
        sample["input_ids"] = tokenizer.encode(sample["review"])[: input_size()]
        sample["query"] = tokenizer.decode(sample["input_ids"])
        return sample

    ds = ds.map(tokenize, batched=False)
    ds.set_format(type="torch")
    return ds


device = 0 if torch.cuda.is_available() else "cpu"  # to avoid a `pipeline` bug

# We retrieve the dataloader by calling the `build_dataset` function.
dataset = build_dataset(config)

print('building dataset done!')

def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])


# set seed before initializing value head for deterministic eval
set_seed(config.seed)

# Now let's build the model, the reference model, and the tokenizer.
model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name)
ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name)
tokenizer = AutoTokenizer.from_pretrained(config.model_name)

# GPT-2 tokenizer has a pad token, but it is not eos_token by default. We need to set it to eos_token.
# only for this model.
tokenizer.pad_token = tokenizer.eos_token

if model_args.lora_dim > 0:
    from dp_transformers.grad_sample.lora import lora_layer
else:
    from dp_transformers.grad_sample.transformers import conv_1d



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

# We then build the sentiment analysis pipeline, passing the model name and the
# sentiment analysis pipeline arguments. Let's also make sure to set the device
# to the same device as the PPOTrainer.

# sentiment_pipe = pipeline("sentiment-analysis", model="lvwerra/distilbert-imdb", device=device)
sentiment_pipe = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment", device=device)
print('sentiment pipeline built!')

print_allocated_memory(device=device, desc='loading the models and the pipeline')

# We then define the arguments to pass to the `generate` function. These arguments
# are passed to the `generate` function of the PPOTrainer, which is a wrapper around
# the `generate` function of the trained model.
generation_kwargs = {
    "min_length": -1,
    "top_k": 0.0,
    "top_p": 1.0,
    "do_sample": True,
    "pad_token_id": tokenizer.eos_token_id,
}
output_min_length = 4
output_max_length = 16
output_length_sampler = LengthSampler(output_min_length, output_max_length)

for epoch in tqdm(range(train_args.epoch)):
    for iter, batch in tqdm(enumerate(ppo_trainer.dataloader)):

        query_tensors = batch["input_ids"]

        response_tensors = []
        # Get response from gpt2
        # # [sequential version]
        # for query in query_tensors:
        #     gen_len = output_length_sampler()
        #     generation_kwargs["max_new_tokens"] = gen_len
        #     response = ppo_trainer.generate(
        #         query.to(ppo_trainer.current_device), **generation_kwargs)
        #     response_tensors.append(response.squeeze()[-gen_len:])

        # [batched version]
        response_tensors = ppo_trainer.generate(
            query_tensor=query_tensors,
            length_sampler=LengthSampler(output_min_length, output_max_length),
            batch_size=256,
            return_prompt=False,
            **generation_kwargs
        )

        batch["response"] = [tokenizer.decode(r.squeeze()) for r in response_tensors]

        # Compute sentiment score
        texts = [q + r for q, r in zip(batch["query"], batch["response"])]
        pipe_outputs = sentiment_pipe(texts, **sent_kwargs)

        # for IMDB-sentiment classifier (negative, positive)
        # rewards = [torch.tensor(output[1]["score"]) for output in pipe_outputs]

        # for twitter sentiment classifier (negative, neutral, positive)
        rewards = [torch.tensor(output[2]["score"]) for output in pipe_outputs]

        # Run PPO step
        stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
        print_allocated_memory(device=device, desc='step')
        ppo_trainer.log_stats(stats, batch, rewards)

        print(f'[epoch {epoch}, iter {iter}] rewards = {rewards}, reward mean = {torch.mean(torch.stack(rewards))}')
        print(f'global step = {ppo_trainer.state.global_step}')

    # perform gradient clipping if needed
    ppo_trainer.clip_decay_if_needed()

model.save_pretrained(osp.join(train_args.output_dir, f"gpt2-imdb-pos-nonprivate"))
tokenizer.save_pretrained(osp.join(train_args.output_dir, f"gpt2-imdb-pos-nonprivate"))

print('global_step', ppo_trainer.state.global_step)
print('num_steps', ppo_trainer.num_steps)

assert ppo_trainer.state.global_step <= ppo_trainer.num_steps, \
    f'global_step = {ppo_trainer.state.global_step} > ppo_trainer.num_steps = {ppo_trainer.num_steps}'

eps_prv = ppo_trainer.get_prv_epsilon()
eps_rdp = ppo_trainer.get_rdp_epsilon()

print('final_epsilon_prv', eps_prv)
print('final_epsilon_rdp', eps_rdp)
