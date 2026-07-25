import urllib.request
import json
import os
import os.path as osp
import ssl

from dataclasses import dataclass, field

import transformers


def allowSelfSignedHttps(allowed):
    # bypass the server certificate verification on client side
    if allowed and not os.environ.get('PYTHONHTTPSVERIFY', '') and getattr(ssl, '_create_unverified_context', None):
        ssl._create_default_https_context = ssl._create_unverified_context

allowSelfSignedHttps(True) # this line is needed if you use self-signed certificate in your scoring service.

url = 'https://m365research-ppml-eus-yioun.eastus.inference.ml.azure.com/score'
# Replace this with the primary/secondary key or AMLToken for the endpoint
api_key = 'KFo1zM4LEzRKv2quiOfDrC5HdBpdcgeQ'
if not api_key:
    raise Exception("A key should be provided to invoke the endpoint")

# The azureml-model-deployment header will force the request to go to a specific deployment.
# Remove this header to have the request observe the endpoint traffic rules
headers = {'Content-Type':'application/json', 'Authorization':('Bearer '+ api_key), 'azureml-model-deployment': 'llama-2-13b-4' }

@dataclass
class DataArguments:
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

    for i in range(len(datas_0)):
        data_0 = datas_0[i]
        data_1 = datas_1[i]
        #print(data_0)

        post = data_0["content"]
        summary_0 = data_0["generated_summary"]
        summary_1 = data_1["generated_summary"]

        query = f"Post: {post}\nSummary 0: {summary_0}\nSummary 1: {summary_1}\nI prefer Summary"
        
        # Request data goes here
        # The example below assumes JSON formatting which may be updated
        # depending on the format your endpoint expects.
        # More information can be found here:
        # https://docs.microsoft.com/azure/machine-learning/how-to-deploy-advanced-entry-script
        data =  {
        "input_data": {
            "input_string": [query],
                "parameters": {
                    "max_gen_len": 5
                }
            }
        }

        body = str.encode(json.dumps(data))

        req = urllib.request.Request(url, body, headers)

        try:
            response = urllib.request.urlopen(req)

            result = response.read()
        except urllib.error.HTTPError as error:
            print("The request failed with status code: " + str(error.code))

            # Print the headers - they include the requert ID and the timestamp, which are useful for debugging the failure
            print(error.info())
            print(error.read().decode("utf8", 'ignore'))

        strvalue = result.decode('utf-8') # '[{"0": "Post: This happened earlier th
        data = json.loads(strvalue[1:-1])
        response = str(data['0'])
        response = response.removeprefix(query)
        print('Response: ', response)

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





