# # Azure Machine Learning workspace details:
# subscription = 'acc09744-1ee3-4242-b375-93421c63af0c'
# resource_group = 'PPML'
# workspace = 'M365Research-PPML-EUS'
# datastore_name = 'workspaceblobstore'
# path_on_datastore = '/UI/2023-06-30_205327_UTC/tldr-training-data-gpt2/tldr-training-data-d1-gpt2.jsonl'

# # long-form Datastore uri format:s
# uri = f'azureml://subscriptions/{subscription}/resourcegroups/{resource_group}/workspaces/{workspace}/datastores/{datastore_name}/paths/{path_on_datastore}'

# print(len(open(uri).readlines()))


import os.path as osp
import transformers
from dataclasses import dataclass, field

@dataclass
class ModelArguments:
    training_data: str = field(default="./", metadata={
        "help": "Path to training data"
    })

class Arguments:
    model: ModelArguments

arg_parser = transformers.HfArgumentParser((ModelArguments,))
model_args = arg_parser.parse_args_into_dataclasses()[0]


print('input path', model_args.training_data)

print(len(open(osp.join(model_args.training_data, "tldr-training-data-d1-gpt2.jsonl")).readlines()))