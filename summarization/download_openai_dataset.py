# from datasets import load_dataset

# ds = load_dataset("openai/summarize_from_feedback", name="comparisons")

# for split, dataset in ds.items():
#     dataset.to_json(f"openai-summarize_from_feedback-{split}.jsonl")


from datasets import load_dataset

ds = load_dataset("imdb")

ds2 = ds["train"].select(range(12500))
ds3 = ds["train"].select(range(12500, 25000))
ds4 = ds["test"]

ds2.to_json("imdb-train-1.jsonl")
ds3.to_json("imdb-train-2.jsonl")
ds4.to_json("imdb-test.jsonl")