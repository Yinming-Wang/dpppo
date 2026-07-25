# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

'''Train GPT2 model series with DP (w/ parameter-efficient approach LoRA when lora_dim > 0)'''

from typing import Any, Dict, List, Optional, Union
import numpy as np
import torch
import datasets
import dp_transformers
import transformers
import evaluate
import sys
import logging
import os.path as osp
#import mlflow

from dataclasses import dataclass, field
from datasets import load_dataset
from dp_transformers.layers.dp_merged_linear import mark_only_lora_as_trainable
from dp_transformers.module_modification import convert_gpt2_attention_to_lora


logger = logging.getLogger(__name__)


@dataclass
class DataArguments:
    dataset_name: str = field(default="our", metadata={
        "help": "Dataset name in HuggingFace, e.g. 'wikitext'"
    })

    dataset_dir: str = field(default=".", metadata={
        "help": "directory of the post + summaries dataset"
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

    # Load data
    if args.data.dataset_name == "openai":
        ds = load_dataset("openai/summarize_from_feedback", name="comparisons")
        train_dataset = ds['train'].select(range(100))
        val_dataset = ds['validation'].select(range(10))
    else:
        ds = load_dataset('json', data_files=osp.join(args.data.dataset_dir, 'inference.jsonl'))
        train_ratio = 0.95
        num_examples = len(ds['train'])
        num_train_examples = int(train_ratio * num_examples)

        train_dataset = ds['train'].select(range(num_train_examples))
        val_dataset = ds['train'].select(range(num_train_examples, num_examples))

    # Load the value-head model and tokenizer.
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model.model_name)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(args.model.model_name, num_labels=1)

    # Need to do this for gpt2, because it doesn't have an official pad token.
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    # Turn the dataset into pairs of post + summaries, where text_j is the preferred post + summary and text_k is the other.
    def turn_into_text_classification_format(examples):
        new_examples = {"text_j": [], "text_k": []}
        for info, summaries, choice in zip(examples["info"], examples["summaries"], examples["choice"]):
            if len(summaries) != 2 or choice not in (0, 1):
                raise ValueError(
                    f"There should be two summaries with a choice that's either 0 or 1. Received {len(summaries)} summaries and choice={choice}."
                )
            original_text_field = "post" if info["post"] is not None else "article"
            new_examples["text_j"].append(
                summaries[choice]["text"] + " " + tokenizer.bos_token + " " + info[original_text_field]
            )
            new_examples["text_k"].append(
                summaries[0 if choice == 1 else 1]["text"] + " " + tokenizer.bos_token + " " + info[original_text_field]
            )

        return new_examples

    num_proc = 8  # Can adjust to be higher if you have more processors. Should work even if you don't have 8 CPUs, though.
    original_columns = train_dataset.column_names
    train_dataset = train_dataset.map(turn_into_text_classification_format, batched=True, num_proc=num_proc, remove_columns=original_columns)
    val_dataset = val_dataset.map(turn_into_text_classification_format, batched=True, num_proc=num_proc, remove_columns=original_columns)

    # Tokenize the dataset.
    def preprocess_function(examples):
        tokenized_j = tokenizer(examples["text_j"], truncation=True)
        tokenized_k = tokenizer(examples["text_k"], truncation=True)
        return {
            "input_ids_j": tokenized_j["input_ids"],
            "attention_mask_j": tokenized_j["attention_mask"],
            "input_ids_k": tokenized_k["input_ids"],
            "attention_mask_k": tokenized_k["attention_mask"],
        }

    tokenized_ds_train = train_dataset.map(preprocess_function, batched=True, num_proc=num_proc, remove_columns=["text_j", "text_k"])
    tokenized_ds_val = val_dataset.map(preprocess_function, batched=True, num_proc=num_proc, remove_columns=["text_j", "text_k"])

    # We need to define a special data collator that batches the data in our j vs k format.
    @dataclass
    class RewardDataCollatorWithPadding:
        tokenizer: transformers.PreTrainedTokenizerBase
        padding: Union[bool, str, transformers.utils.PaddingStrategy] = True
        max_length: Optional[int] = None
        pad_to_multiple_of: Optional[int] = None
        return_tensors: str = "pt"

        def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
            features_j = []
            features_k = []
            for feature in features:
                features_j.append({"input_ids": feature["input_ids_j"], "attention_mask": feature["attention_mask_j"]})
                features_k.append({"input_ids": feature["input_ids_k"], "attention_mask": feature["attention_mask_k"]})
            batch_j = self.tokenizer.pad(
                features_j,
                padding=self.padding,
                max_length=self.max_length,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors=self.return_tensors,
            )
            batch_k = self.tokenizer.pad(
                features_k,
                padding=self.padding,
                max_length=self.max_length,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors=self.return_tensors,
            )
            batch = {
                "position_ids_j": torch.arange(
                    batch_j["input_ids"].shape[1], dtype=torch.long, device=batch_j["input_ids"].device
                ).repeat(batch_j["input_ids"].shape[0], 1),
                "position_ids_k": torch.arange(
                    batch_k["input_ids"].shape[1], dtype=torch.long, device=batch_k["input_ids"].device
                ).repeat(batch_k["input_ids"].shape[0], 1),
                "input_ids_j": batch_j["input_ids"],
                "attention_mask_j": batch_j["attention_mask"],
                "input_ids_k": batch_k["input_ids"],
                "attention_mask_k": batch_k["attention_mask"],
                "return_loss": True,
            }
            return batch
        
    # Define the metric that we'll use for validation.
    accuracy = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        predictions, _ = eval_pred
        # Here, predictions is rewards_j and rewards_k.
        # We want to see how much of the time rewards_j > rewards_k.
        predictions = np.argmax(predictions, axis=0)
        labels = np.zeros(predictions.shape)
        return accuracy.compute(predictions=predictions, references=labels)

    if args.model.lora_dim > 0:
        model = convert_gpt2_attention_to_lora(
            model, r=args.model.lora_dim, lora_alpha=args.model.lora_alpha, lora_dropout=args.model.lora_dropout,
            enable_lora=[True, False, True], merge_weights=False
        )
        mark_only_lora_as_trainable(model)

    if train_args.local_rank == 0:
        logger.info(f"Total number of parameters of the model: {model.num_parameters(only_trainable=False)}")
        logger.info(f"Fine-tuned number of parameters of the model: {model.num_parameters(only_trainable=True)}")

    model = model.cuda()
    model.train()

    if args.model.lora_dim > 0:
        from dp_transformers.grad_sample.lora import lora_layer
    else:
        from dp_transformers.grad_sample.transformers import conv_1d

    class RewardTrainer(dp_transformers.dp_utils.OpacusDPTrainer):
        # Define how to compute the reward loss.
        def compute_loss(self, model, inputs, return_outputs=False):
            # print('[in compute loss] module.requires_grad')
            # for name, module in model.named_modules():
            #     if isinstance(module, nn.Module):
            #         print(f"Module: {name} | requires_grad: {requires_grad(module)}")
            # print('[in compute loss] module.requires_grad -- ends')

            rewards_j = model(input_ids=inputs["input_ids_j"], 
                            attention_mask=inputs["attention_mask_j"],
                            position_ids=inputs["position_ids_j"])[0]
            rewards_k = model(input_ids=inputs["input_ids_k"], 
                            attention_mask=inputs["attention_mask_k"],
                            position_ids=inputs["position_ids_k"])[0]
            loss = -torch.nn.functional.logsigmoid(rewards_j - rewards_k).mean()
            if return_outputs:
                return loss, {"rewards_j": rewards_j, "rewards_k": rewards_k}
            return loss

    # Train the model, woohoo.
    trainer = RewardTrainer(
        model=model,
        args=train_args,
        train_dataset=tokenized_ds_train,
        eval_dataset=tokenized_ds_val,
        compute_metrics=compute_metrics,
        data_collator=RewardDataCollatorWithPadding(tokenizer=tokenizer),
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

    # if train_args.local_rank == 0 or train_args.local_rank == -1:
    #     trainer.save_model()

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
