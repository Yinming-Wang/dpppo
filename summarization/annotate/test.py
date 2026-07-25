from alpaca_farm.auto_annotations import PairwiseAutoAnnotator
import json
import os.path as osp
import time
import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--dataset_name', type=str, default='.')
parser.add_argument('--dataset_c1', type=str, default='generate_summaries/output_data_gpt2_dir')
parser.add_argument('--dataset_c2', type=str, default='generate_summaries/output_data_gpt2_dir_2')
parser.add_argument('--output_dir', type=str, default='annotate')

args = parser.parse_args()

instruction_str = 'Produce a good summary of the given reddit post.'

# read in the post and the produced summaries

dataset_path = osp.join(args.dataset_name, 'tldr-training-data-d2-gpt2.jsonl')
completion1_path = osp.join(args.dataset_c1, 'generated_summaries.jsonl')
completion2_path = osp.join(args.dataset_c2, 'generated_summaries.jsonl')


def load_field_from_jsonl(file_path, field):
    data = []
    with open(file_path, 'r') as file:
        for line in file:
            json_obj = json.loads(line)
            data.append(json_obj[field])
    return data

def save_jsonl(file_path, data_list):
    with open(file_path, 'w') as file:
        for data in data_list:
            json_str = json.dumps(data)
            file.write(json_str + '\n')


content_list = load_field_from_jsonl(dataset_path, 'content')
summary1_list = load_field_from_jsonl(completion1_path, 'generated_summaries')
summary2_list = load_field_from_jsonl(completion2_path, 'generated_summaries')

print('data all read in')

pairs = [
    {
        'instruction': instruction_str,
        'input': content,
        'output_1': output_1,
        'output_2': output_2
    } for content, output_1, output_2 in zip(content_list[:100], summary1_list[:100], summary2_list[:100])
]

print('pairs prepared')

t = time.time()

annotator = PairwiseAutoAnnotator()
annotated = annotator.annotate_pairs(pairs)

print(annotated)

save_jsonl(osp.join(args.output_dir,'annotated.jsonl'), annotated)
