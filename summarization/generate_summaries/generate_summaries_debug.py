# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

'''Train GPT2 model series with DP (w/ parameter-efficient approach LoRA when lora_dim > 0)'''

import datasets
import json
import transformers
import torch
import sys
import logging
import os.path as osp

from dataclasses import dataclass, field
from datasets import load_dataset
from dp_merged_linear import mark_only_lora_as_trainable
from module_modification import convert_gpt2_attention_to_lora

from tqdm import tqdm

from helper import generate_batched, LengthSampler

logger = logging.getLogger(__name__)


@dataclass
class DataArguments:
    dataset_name: str = field(default="summarization", metadata={
        "help": "Dataset name in HuggingFace, e.g. 'wikitext'"
    })

    output_data_dir: str = field(default="summarization/generate_summaries/output_data_gpt2_dir", metadata={
        "help": "output dir of the concatenated text"
    })


@dataclass
class ModelArguments:
    model_name: str = field(default="gpt2", metadata={
        "help": "Model name in HuggingFace, e.g. 'gpt2'"
    })

    model_dir: str = field(default="", metadata={
        "help": "directory of SFT model"
    })

    lora_dim: int = field(default=0, metadata={
        "help": "LoRA dimension; 0 means LoRA is disabled"
    })

    sequence_len: int = field(default=512, metadata={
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
    train: transformers.TrainingArguments
    model: ModelArguments
    data: DataArguments


def convert_model(checkpoint_path):
    sd = torch.load(osp.join(checkpoint_path, "pytorch_model.bin"), map_location="cpu")
    state_dict = {}
    for key, value in sd.items():
        key = key.replace("_module.module.", "")
        state_dict[key] = value

    return state_dict


def main(args: Arguments):
    transformers.set_seed(args.train.seed)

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

    # Load data
    # trainset = load_dataset('json', data_files=osp.join(args.data.dataset_name, 'tldr-training-data-d1-gpt2.jsonl'))
    trainset = load_dataset('json', data_files='train.jsonl')

    train_ratio = 0.95
    num_examples = len(trainset['train'])
    num_train_examples = int(train_ratio * num_examples)

    train_dataset = trainset['train'].select(range(num_train_examples))
    val_dataset = trainset['train'].select(range(num_train_examples, num_examples))

    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model.model_dir)
    num_added_toks = tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    # if not args.model.model_dir:
    #     args.model.model_dir = args.model.model_name

    # Load model
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model.model_name)
    model.resize_token_embeddings(len(tokenizer))
    if args.model.model_dir:
        state_dict = convert_model(args.model.model_dir)
        model.load_state_dict(state_dict)
    model = model.to(train_args.device)

    # Tokenize data
    def preprocess_function(examples):
        batch_content = []
        for t in range(len(examples['content'])):
            text_content = examples['content'][t] + " tldr:"
            batch_content.append(text_content)

        result_content = tokenizer(batch_content, padding=False)
        
        return result_content

    # Tokenize data
    with train_args.main_process_first(desc="tokenizing dataset"):
        train_dataset = train_dataset.map(
            preprocess_function, batched=True, desc="tokenizing dataset", remove_columns=train_dataset.column_names
        )
        val_dataset = val_dataset.map(
            preprocess_function, batched=True, desc="tokenizing dataset", remove_columns=val_dataset.column_names
        )

    # def tokenize(sample):
    #     content_encodings = tokenizer(sample["content"], truncation=True)

    #     return {
    #         "input_ids": content_encodings.input_ids,
    #         "attention_mask": content_encodings.attention_mask
    #     }

    # # Tokenize data (without padding)
    # original_columns = dataset.column_names
    # with train_args.main_process_first(desc="tokenizing dataset"):
    #     dataset = dataset.map(
    #         tokenize,
    #         batched=True, num_proc=8, desc="tokenizing dataset",
    #         remove_columns=original_columns)

    if args.model.lora_dim > 0:
        model = convert_gpt2_attention_to_lora(
            model, r=args.model.lora_dim, lora_alpha=args.model.lora_alpha, lora_dropout=args.model.lora_dropout,
            enable_lora=[True, False, True], merge_weights=False
        )
        mark_only_lora_as_trainable(model)

    if train_args.local_rank == 0:
        logger.info(f"Total number of parameters of the model: {model.num_parameters(only_trainable=False)}")
        logger.info(f"Fine-tuned number of parameters of the model: {model.num_parameters(only_trainable=True)}")

    # model = model.cuda()
    model.eval()

    # prepare queries
    queries = val_dataset['input_ids']

    # perform generation
    device = 0 if torch.cuda.is_available() else "cpu"  # to avoid a `pipeline` bug
    # gen_kwargs = {"min_length": 24, "top_k": 0.0, "top_p": 1.0, "do_sample": True, "pad_token_id": tokenizer.pad_token_id}
    # output_tokens = generate_batched(
    #     model, tokenizer, device,
    #     [torch.tensor(query) for query in queries],
    #     LengthSampler(24, 48),
    #     batch_size=4, return_prompt=False,
    #     **gen_kwargs
    # )
    gen_kwargs = {"max_length": 512, "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id, "disable_tqdm": train_args.disable_tqdm}
    #gen_kwargs = {"max_length": 512, "num_beams":5, "early_stopping":True, "num_return_sequences":1, "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id, "disable_tqdm": train_args.disable_tqdm}
    output_tokens = generate_batched(
        model, tokenizer, device,
        [torch.tensor(query) for query in queries],
        None,
        batch_size=4, return_prompt=False,
        **gen_kwargs
    )

    # decode response
    decoded_output = [tokenizer.decode(g, skip_special_tokens=True) for g in output_tokens]

    # save the response to disk
    generated_summaries_dataset = datasets.Dataset.from_dict({"generated_summaries": decoded_output})

    # with open(osp.join(args.data.output_data_dir, "generated_summaries.jsonl"), "w") as f:
    #     for sample in tqdm(generated_summaries_dataset):
    #         json.dump(dict(sample), f)
    #         f.write('\n')


if __name__ == "__main__":
    arg_parser = transformers.HfArgumentParser((transformers.TrainingArguments, ModelArguments, DataArguments))
    train_args, model_args, data_args = arg_parser.parse_args_into_dataclasses()
    main(Arguments(train=train_args, model=model_args, data=data_args))
