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

# print('begin writing to file')
# with open(os.path.join(args.output_dir, "exp_log.txt"), "w") as f:
#     f.write("testing writing to file")
# print('end writing to file')

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, HfArgumentParser, pipeline

from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, set_seed
from trl.core import LengthSampler

from dp_transformers.layers.dp_merged_linear import mark_only_lora_as_trainable
from dp_transformers.module_modification import convert_gpt2_attention_to_lora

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
class ScriptArguments:
    """
    The name of the Casual LM model we wish to fine with PPO
    """

    # NOTE: gpt2 models use Conv1D instead of Linear layers which are not yet supported in 8 bit mode
    # models like gpt-neo* models are more suitable.
    # model_name: Optional[str] = field(default="lvwerra/gpt2-imdb", metadata={"help": "the model name"})
    model_name: Optional[str] = field(default="gpt2-large", metadata={"help": "the model name"})
    log_with: Optional[str] = field(default=None, metadata={"help": "use 'wandb' to log with wandb"})
    learning_rate: Optional[float] = field(default=1.41e-5, metadata={"help": "the learning rate"})
    mini_batch_size: Optional[int] = field(default=16, metadata={"help": "the PPO minibatch size"})
    batch_size: Optional[int] = field(default=256, metadata={"help": "the batch size"})
    gradient_accumulation_steps: Optional[int] = field(
        default=1, metadata={"help": "the number of gradient accumulation steps"}
    )
    model_dir: Optional[str] = field(default='./model_dir', metadata={"help": "path to trained models"})
    output_dir: Optional[str] = field(default='./output_dir', metadata={"help": "path to output files"})
    # early_stopping: Optional[bool] = field(default=False, metadata={"help": "whether to early stop"})
    # target_kl: Optional[float] = field(default=0.1, metadata={"help": "kl target for early stopping"})
    lora_dim: int = field(default=0, metadata={
        "help": "LoRA dimension; 0 means LoRA is disabled"
    })
    lora_dropout: float = field(default=0.0, metadata={
        "help": "Dropout probability for LoRA layers"
    })
    lora_alpha: int = field(default=32, metadata={
        "help": "LoRA attention alpha"
    })


parser = HfArgumentParser(ScriptArguments)
script_args = parser.parse_args_into_dataclasses()[0]

config = PPOConfig(
    model_name=script_args.model_name,
    learning_rate=script_args.learning_rate,
    log_with=script_args.log_with,
    mini_batch_size=script_args.mini_batch_size,
    batch_size=script_args.batch_size,
    gradient_accumulation_steps=script_args.gradient_accumulation_steps,
    # early_stopping=script_args.early_stopping,
    # target_kl=script_args.target_kl,
)

# set seed before initializing value head for deterministic eval
set_seed(config.seed)

model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name)
ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name)
tokenizer = AutoTokenizer.from_pretrained(config.model_name)


# # Now let's build the model, the reference model, and the tokenizer.
# model = AutoModelForCausalLMWithValueHead.from_pretrained(
#     osp.join(script_args.model_dir, "gpt2-imdb-pos-nonprivate"))
# ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
#     config.model_name)
# tokenizer = AutoTokenizer.from_pretrained(
#     osp.join(script_args.model_dir, "gpt2-imdb-pos-nonprivate"))

print('loading model succeed!')

if script_args.lora_dim > 0:
    from dp_transformers.grad_sample.lora import lora_layer
else:
    from dp_transformers.grad_sample.transformers import conv_1d

if script_args.lora_dim > 0:
    model.pretrained_model.transformer = convert_gpt2_attention_to_lora(
        model.pretrained_model.transformer, r=script_args.lora_dim, lora_alpha=script_args.lora_alpha, lora_dropout=script_args.lora_dropout,
        enable_lora=[True, False, True], merge_weights=False
    )
    mark_only_lora_as_trainable(model)

    # reload the model
    model.pretrained_model.load_state_dict(torch.load(
        osp.join(script_args.model_dir, "gpt2-imdb-pos-nonprivate", "pytorch_model.bin")
    ), strict=False)

    print('loading LoRA model succeeded!')


# # We then define the arguments to pass to the sentiment analysis pipeline.
# # We set `return_all_scores` to True to get the sentiment score for each token.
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
    ds = load_dataset(dataset_name, split="test")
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


# We retrieve the dataloader by calling the `build_dataset` function.
dataset = build_dataset(config)

print('building dataset done!')


# GPT-2 tokenizer has a pad token, but it is not eos_token by default. We need to set it to eos_token.
# only for this model.
tokenizer.pad_token = tokenizer.eos_token


def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])

# We then build the PPOTrainer, passing the model, the reference model, the tokenizer
ppo_trainer = PPOTrainer(config, model, ref_model, tokenizer, dataset=dataset, data_collator=collator)

print('PPO trainer init done!')

# We then build the sentiment analysis pipeline, passing the model name and the
# sentiment analysis pipeline arguments. Let's also make sure to set the device
# to the same device as the PPOTrainer.
device = ppo_trainer.accelerator.device
if ppo_trainer.accelerator.num_processes == 1:
    device = 0 if torch.cuda.is_available() else "cpu"  # to avoid a `pipeline` bug
# sentiment_pipe = pipeline("sentiment-analysis", model="lvwerra/distilbert-imdb", device=device)
sentiment_pipe = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment", device=device)
print('sentiment pipeline built!')

output_min_length = 4
output_max_length = 16
output_length_sampler = LengthSampler(output_min_length, output_max_length)

gen_kwargs = {"min_length": -1, "top_k": 0.0, "top_p": 1.0, "do_sample": True, "pad_token_id": tokenizer.eos_token_id}

#### get a batch from the dataset
n_test = len(dataset)
game_data = dict()
dataset.set_format("pandas")
# df_batch = dataset[:].sample(n_test)
# game_data["query"] = df_batch["query"].tolist()
# query_tensors = df_batch["input_ids"].tolist()
game_data["query"] = dataset["query"].tolist()
query_tensors = dataset["input_ids"].tolist()

# response_tensors_ref, response_tensors = [], []


# ### get response from gpt2 and gpt2_ref
# for i in tqdm(range(n_test)):
#     gen_len = output_length_sampler()
#     output = ref_model.generate(
#         torch.tensor(query_tensors[i]).unsqueeze(dim=0).to(device), max_new_tokens=gen_len, **gen_kwargs
#     ).squeeze()
#     output = output[-gen_len:]
#     response_tensors_ref.append(output)
#     output = model.generate(
#         torch.tensor(query_tensors[i]).unsqueeze(dim=0).to(device), max_new_tokens=gen_len, **gen_kwargs
#     ).squeeze()[-gen_len:]
#     response_tensors.append(output)

# (batched) get response from gpt2 and gpt2_ref

# from helper import obtain_response_tensors

# response_tensors_ref = obtain_response_tensors(
#     ref_model, tokenizer, query_tensors, output_length_sampler, 
#     device, gen_kwargs
# )

# response_tensors = obtain_response_tensors(
#     model, tokenizer, query_tensors, output_length_sampler, 
#     device, gen_kwargs
# )

from helper import generate_batched

response_tensors_ref = generate_batched(
    ref_model, tokenizer, device, 
    [torch.tensor(query_tensor) for query_tensor in query_tensors], 
    LengthSampler(output_min_length, output_max_length),
    batch_size=1000, return_prompt=False,
    **gen_kwargs
)

response_tensors = generate_batched(
    model, tokenizer, device, 
    [torch.tensor(query_tensor) for query_tensor in query_tensors], 
    LengthSampler(output_min_length, output_max_length),
    batch_size=1000, return_prompt=False,
    **gen_kwargs
)

#### decode responses
game_data["response (before)"] = [tokenizer.decode(response_tensors_ref[i]) for i in range(n_test)]
game_data["response (after)"] = [tokenizer.decode(response_tensors[i]) for i in range(n_test)]

#### sentiment analysis of query/response pairs before/after
texts = [q + r for q, r in zip(game_data["query"], game_data["response (before)"])]
game_data["rewards (before)"] = [output[2]["score"] for output in sentiment_pipe(texts, **sent_kwargs)]

texts = [q + r for q, r in zip(game_data["query"], game_data["response (after)"])]
game_data["rewards (after)"] = [output[2]["score"] for output in sentiment_pipe(texts, **sent_kwargs)]

import pandas as pd
# store results in a dataframe
df_results = pd.DataFrame(game_data)


df_results.to_csv(osp.join(script_args.output_dir, 'df_results.csv'))

print("mean:")
print(df_results[["rewards (before)", "rewards (after)"]].mean())
print()
print("median:")
print(df_results[["rewards (before)", "rewards (after)"]].median())