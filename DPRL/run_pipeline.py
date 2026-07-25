import yaml
from azure.ml.component import Component
from azure.ml.component import dsl
from azureml.core import Dataset, Workspace
import argparse

# Load settings
with open("aml_config.yaml", "r") as settings_file:
    config = yaml.safe_load(settings_file)

AML_CONFIG = config['aml_config']
MODULE_NAMES = config['module_names']
# TRAINING_DATA = config['training_data']
DEFAULT_COMPUTE_TARGET = config['default_compute_target']

# Set up workspace and modules
ws = Workspace.get(name=AML_CONFIG['workspace_name'], subscription_id=AML_CONFIG['subscription_id'], resource_group=AML_CONFIG['resource_group'])

# preprocessing_module = Component.load(name=MODULE_NAMES['preprocessing'], version="0.0.0", workspace=ws)
# split_module = Component.load(name=MODULE_NAMES['split'], version="0.0.0", workspace=ws)
# finetuning_module = Component.from_yaml(yaml_file="finetuning_spec.yaml")
# generation_module = Component.from_yaml(yaml_file="generation_spec.yaml")
# classification_module = Component.from_yaml(yaml_file="classification_spec.yaml")

# gpt2_sentiment_module = Component.load(name=MODULE_NAMES['finetuning'], version="0.1.5", workspace=ws)
gpt2_sentiment_module = Component.from_yaml(yaml_file="sentiment_priv_no_acc_spec.yaml")
eval_module = Component.from_yaml(yaml_file="eval_spec.yaml")
# training_dataset = Dataset.get_by_name(ws, name=TRAINING_DATA['name'], version=TRAINING_DATA['version'])


@dsl.pipeline(
    name="GPT2 sentiment (non-priv, (4096, 16, 16, lora, 1.41e-4), gpt2-large)",
    description="GPT2 sentiment (non-priv, (4096, 16, 16, lora, 1.41e-4), gpt2-large)",
    default_compute_target=DEFAULT_COMPUTE_TARGET)
def gpt2_sentiment_finetuning_pipeline():
    """Creates a pipeline"""

    gpt2_sentiment_module_step = gpt2_sentiment_module()

    eval_module_step = eval_module(
        model_dir=gpt2_sentiment_module_step.outputs.output_dir
    )

    return 


if __name__ == "__main__":
    pipeline_instance = gpt2_sentiment_finetuning_pipeline()
    pipeline_instance.validate(workspace=ws)
    pipeline_instance.submit(workspace=ws, experiment_name="gpt2_sentiment_dp_rlhf")