import json
import logging
import os.path as osp

from dataclasses import dataclass, field

import transformers
import torch
from transformers import AutoTokenizer


logger = logging.getLogger(__name__)


@dataclass
class DataArguments:
    model_name: str = field(default="tiiuae/falcon-7b-instruct", metadata={
        "help": "Model name for annotation"
    })

    input_dir_0: str = field(default="summarization", metadata={
        "help": "Dataset name in HuggingFace, e.g. 'wikitext'"
    })

    input_dir_1: str = field(default="summarization", metadata={
        "help": "Dataset name in HuggingFace, e.g. 'wikitext'"
    })

    output_dir: str = field(default="summarization/generate_summaries/output_data_gpt2_dir", metadata={
        "help": "output dir of the concatenated text"
    })


@dataclass
class Arguments:
    data: DataArguments


def main(args: Arguments):

    # input_file = osp.join(args.data.input_dir, "openai-summarize_from_feedback-validation.jsonl")
    input_file_0 = osp.join(args.data.input_dir_0, "generated_summaries.jsonl")
    input_file_1 = osp.join(args.data.input_dir_1, "generated_summaries.jsonl")

    output_file = osp.join(args.data.output_dir, "inference.jsonl")

    datas_0 = []
    with open(input_file_0) as f:
        for line in f:
            data = json.loads(line)
            datas_0.append(data)
    
    datas_1 = []
    with open(input_file_1) as f:
        for line in f:
            data = json.loads(line)
            datas_1.append(data)

    assert len(datas_0) == len(datas_1)

    tokenizer = AutoTokenizer.from_pretrained(args.data.model_name)
    pipeline = transformers.pipeline(
        "text-generation",
        model=args.data.model_name,
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )

    for i in range(len(datas_0)):
        data_0 = datas_0[i]
        data_1 = datas_1[i]
        #print(data_0)

        post = data_0["content"]
        summary_0 = data_0["generated_summary"]
        summary_1 = data_1["generated_summary"]

        query = f"""Your job is to act like a human and provide a human preference over two summaries of a post.

            Post: {post}
            Summary 0: {summary_0}
            Summary 1: {summary_1}

            Human preference? (0 or 1). You must choose between 0 and 1 and only output 0 or 1."""
        sequences = pipeline(
            query,
            max_new_tokens=5,
            do_sample=False,
            num_return_sequences=1,
            eos_token_id=tokenizer.eos_token_id,
        )
        response = sequences[0]['generated_text'].removeprefix(query)

        print('Response:', response)

        if "0" in response and "1" in response:
            response = ""
        elif "0" in response:
            response = "0"
        elif "1" in response:
            response = "1"
        else:
            response = ""

        if response == "0" or response == "1":

            post = post.rstrip(" tldr:")
            preference_dict = {"info": {"post": post}, "summaries": [{"text": summary_0}, {"text": summary_1}], "choice":int(response)}

            print(preference_dict)

            with open(output_file, 'a') as outfile:
                json.dump(preference_dict, outfile)
                outfile.write('\n')

        print('-'*50)

if __name__ == "__main__":
    arg_parser = transformers.HfArgumentParser((DataArguments,))
    data_args, = arg_parser.parse_args_into_dataclasses()
    main(Arguments(data=data_args))
