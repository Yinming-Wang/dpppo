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

    for i in tqdm(range(0, len(query_tensors), batch_size)):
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

        with torch.no_grad():
            generations = model.generate(**padded_inputs, **generation_kwargs)

        for generation, mask in zip(generations, padded_inputs["attention_mask"]):
            output = generation[(1 - mask).sum() :]  # remove padding

            if not return_prompt:
                output = output[(mask).sum() :]  # remove prompt
            outputs.append(output)

    return outputs


class LengthSampler:
    """
    Samples a length
    """

    def __init__(self, min_value, max_value):
        self.values = list(range(min_value, max_value))

    def __call__(self):
        return np.random.choice(self.values)
