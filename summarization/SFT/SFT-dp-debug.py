# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

'''Train GPT2 model series with DP (w/ parameter-efficient approach LoRA when lora_dim > 0)'''

import copy
import datasets
import dp_transformers
import transformers
import sys
import logging
import os.path as osp
#import mlflow

from dataclasses import dataclass, field
from datasets import load_dataset
from transformers.training_args import ParallelMode
from dp_transformers.layers.dp_merged_linear import mark_only_lora_as_trainable
from dp_transformers.module_modification import convert_gpt2_attention_to_lora


logger = logging.getLogger(__name__)


@dataclass
class DataArguments:
    dataset_name: str = field(default="summarization", metadata={
        "help": "Dataset name in HuggingFace, e.g. 'wikitext'"
    })


@dataclass
class ModelArguments:
    model_name: str = field(default="gpt2", metadata={
        "help": "Model name in HuggingFace, e.g. 'gpt2'"
    })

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

    output_model_dir: str = field(default="output_model_dir", metadata={
        "help": "Model output dir"
    })


@dataclass
class Arguments:
    train: dp_transformers.TrainingArguments
    privacy: dp_transformers.PrivacyArguments
    model: ModelArguments
    data: DataArguments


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
    logger.info(f"Privacy parameters {privacy_args}")

    # Load model
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model.model_name)
    model = model.to(train_args.device)

    # Load data
    # dataset = datasets.load_dataset(args.data.dataset_name)
    # trainset = load_dataset('json', data_files='summarization/tldr-training-data-d1-gpt2.jsonl')
    # trainset = load_dataset('json', data_files=osp.join(args.data.dataset_name, 'tldr-training-data-d1-gpt2.jsonl'))
    trainset = load_dataset('json', data_files='train.jsonl')

    train_ratio = 0.95
    num_examples = len(trainset['train'])
    num_train_examples = int(train_ratio * num_examples)

    train_dataset = trainset['train'].select(range(num_train_examples))
    val_dataset = trainset['train'].select(range(num_train_examples, num_examples))

    # testset = load_dataset('json', data_files='test.jsonl')

    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model.model_name)
    num_added_toks = tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    mean_tok_emb = model.transformer.wte.weight.data.mean(dim=0)
    model.resize_token_embeddings(len(tokenizer))

    # Initialize the newly-added token embedding to the mean of all token embeddings
    for i in range(num_added_toks):
        model.transformer.wte.weight.data[-(i + 1), :] = mean_tok_emb

    # Tokenize data
    def preprocess_function(examples):
        batch_full = []
        batch_content = []
        for t in range(len(examples['content'])):
            text_full = examples['content'][t] + " tldr: " + examples["summary"][t] + tokenizer.eos_token
            batch_full.append(text_full)
            text_content = examples['content'][t] + " tldr:"
            batch_content.append(text_content)

        result_full = tokenizer(batch_full, padding="max_length", truncation=True,
                           max_length=args.model.sequence_len)
        result_content = tokenizer(batch_content, padding="max_length", truncation=True,
                           max_length=args.model.sequence_len)
        
        result_full["labels"] = copy.deepcopy(result_full["input_ids"])
        result_full["position_ids"] = copy.deepcopy(result_full["input_ids"])
        for i in range(len(result_full["labels"])):
            content_mask = [jjj == tokenizer.pad_token_id for jjj in result_content["input_ids"][i]]
            result_full["labels"][i] = [result_full["labels"][i][jj] if content_mask[jj] else -100 for jj in range(len(result_full["labels"][i]))]
            result_full["labels"][i] = [result_full["labels"][i][jj] if result_full["labels"][i][jj] != tokenizer.pad_token_id else -100 for jj in range(len(result_full["labels"][i]))]
            input_ids = result_full["input_ids"][i]
            result_full["position_ids"][i] = list(range(len(input_ids)))

        return result_full

    # Tokenize data
    with train_args.main_process_first(desc="tokenizing dataset"):
        train_dataset = train_dataset.map(
            preprocess_function, batched=True, desc="tokenizing dataset", remove_columns=train_dataset.column_names
        )
        val_dataset = val_dataset.map(
            preprocess_function, batched=True, desc="tokenizing dataset", remove_columns=val_dataset.column_names
        )

    # def tokenize(sample):
    #     content_encodings = tokenizer(
    #         sample["content"],
    #         truncation=True,
    #         padding="max_length",
    #         max_length=args.model.sequence_len,  # Adjust this value according to your needs
    #     )

    #     summary_encodings = tokenizer(
    #         sample["summary"],
    #         truncation=True,
    #         padding="max_length",
    #         max_length=args.model.sequence_len,  # Adjust this value according to your needs
    #     )  

    #     input_ids = content_encodings.input_ids
    #     attention_mask = content_encodings.attention_mask
    #     labels = summary_encodings.input_ids
    #     decoder_attention_mask = summary_encodings.attention_mask
                
    #     return {
    #         "input_ids": input_ids,
    #         "attention_mask": attention_mask,
    #         "labels": labels,
    #         # "decoder_attention_mask": decoder_attention_mask,
    #     }

    # # Tokenize data
    # with train_args.main_process_first(desc="tokenizing dataset"):
    #     train_dataset = train_dataset.map(
    #         tokenize,
    #         batched=True, num_proc=8, desc="tokenizing dataset",
    #         remove_columns=['content', 'content_len', 'id', 'subreddit', 'subreddit_id', 'summary', 'summary_len', 'title'])

    #     val_dataset = val_dataset.map(
    #         tokenize,
    #         batched=True, num_proc=8, desc="tokenizing dataset",
    #         remove_columns=['content', 'content_len', 'id', 'subreddit', 'subreddit_id', 'summary', 'summary_len', 'title'])

    #     # testset = testset.map(
    #     #     lambda batch: tokenizer(batch['content'], padding="max_length", truncation=True, max_length=args.model.sequence_len),
    #     #     batched=True, num_proc=8, desc="tokenizing dataset", # remove_columns=dataset.column_names['train']
    #     # )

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
    model.train()

    if args.model.lora_dim > 0:
        from dp_transformers.grad_sample.lora import lora_layer
    else:
        from dp_transformers.grad_sample.transformers import conv_1d

    #data_collator = dp_transformers.DataCollatorForPrivateCausalLanguageModeling(tokenizer)

    trainer = dp_transformers.dp_utils.OpacusDPTrainer(
        args=train_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        privacy_args=privacy_args,
        tokenizer=tokenizer,
    )

    try:
        trainer.train()
    finally:
        eps_prv = trainer.get_prv_epsilon()
        eps_rdp = trainer.get_rdp_epsilon()
        trainer.log({
            "final_epsilon_prv": eps_prv,
            "final_epsilon_rdp": eps_rdp
        })

    if train_args.local_rank == 0 or train_args.local_rank == -1:
        trainer.save_model()

    # with mlflow.start_run() as run:
    #     try:
    #         trainer.train()
    #     finally:
    #         eps_prv = trainer.get_prv_epsilon()
    #         eps_rdp = trainer.get_rdp_epsilon()
    #         trainer.log({
    #             "final_epsilon_prv": eps_prv,
    #             "final_epsilon_rdp": eps_rdp
    #         })

    #     if train_args.local_rank == 0 or train_args.local_rank == -1:
    #         trainer.save_model()
    #         model.save_pretrained(args.model.output_model_dir)
    #         tokenizer.save_pretrained(args.model.output_model_dir)


if __name__ == "__main__":
    arg_parser = transformers.HfArgumentParser((dp_transformers.TrainingArguments, dp_transformers.PrivacyArguments, ModelArguments, DataArguments))
    train_args, privacy_args, model_args, data_args = arg_parser.parse_args_into_dataclasses()
    main(Arguments(train=train_args, privacy=privacy_args, model=model_args, data=data_args))
