import numpy as np
from tqdm import tqdm
import torch
from typing import Callable, List, Optional, Union

def print_allocated_memory(device, desc=''):
    memory_allocated = torch.cuda.memory_allocated(device=device) / 1024**3  # Convert bytes to GB
    print(f"GPU Memory Allocated [after {desc}]: {memory_allocated:.2f} GB")

def generate_batched(
    model,
    tokenizer,
    device,
    query_tensors: List[torch.Tensor],
    length_sampler: Callable = None,
    batch_size: int = 4,
    return_prompt: bool = True,
    pad_to_multiple_of: int = None,
    **generation_kwargs,
):
    outputs = []

    tokenizer.padding_side = "left"

    # in case we have fewer examples than bs
    batch_size = min(len(query_tensors), batch_size)

    for i in range(0, len(query_tensors), batch_size):
        if length_sampler is not None:
            generation_kwargs["max_new_tokens"] = length_sampler()

        # prevent overflow if query tensors are not even multiple of bs
        end_index = min(len(query_tensors), i + batch_size)

        batch = query_tensors[i:end_index]
        batch_mask = [torch.ones_like(element) for element in batch]
        inputs = {"input_ids": batch, "attention_mask": batch_mask}

        padded_inputs = tokenizer.pad(
            inputs,
            padding=True,
            max_length=None,
            pad_to_multiple_of=pad_to_multiple_of,
            return_tensors="pt",
        ).to(device)

        generations = model.generate(**padded_inputs, **generation_kwargs)

        for generation, mask in zip(generations, padded_inputs["attention_mask"]):
            output = generation[(1 - mask).sum() :]  # remove padding

            if not return_prompt:
                output = output[(mask).sum() :]  # remove prompt
            outputs.append(output)

    return outputs

# obsolete
def obtain_response_tensors(model, tokenizer, query_tensors, output_length_sampler, device, generation_kwargs):
    bs = 1000
    n_iter = (len(query_tensors) - 1) // bs + 1

    response_tensors = []

    for i in tqdm(range(n_iter)):
        cur_query_tensors = query_tensors[i*bs: min((i+1)*bs, len(query_tensors))]
        max_input_len = max(len(ids) for ids in cur_query_tensors)

        query_tensors_padded = [
            [tokenizer.pad_token_id] * (max_input_len - len(ids)) + ids.tolist() 
            for ids in cur_query_tensors
        ]
        attention_masks = [
            [0] * (max_input_len - len(ids)) + [1] * len(ids) 
            for ids in cur_query_tensors
        ]

        query_tensors_padded = torch.tensor(query_tensors_padded)
        attention_masks_tensor = torch.tensor(attention_masks)

        gen_len = [output_length_sampler() for _ in range(bs)]
        max_gen_len = max(gen_len)

        outputs = model.generate(
            query_tensors_padded.to(device), 
            attention_mask=attention_masks_tensor.to(device), 
            max_length=max_gen_len, **generation_kwargs)
        response_tensors += [output[max_input_len:max_input_len+output_len] for output, output_len in zip(outputs, gen_len)]

    return response_tensors