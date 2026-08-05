from datasets import load_dataset
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def _format_example(example, dataset_type: str, tokenizer: PreTrainedTokenizerBase):
    if dataset_type == "deepmath":
        prompt_msgs = example["messages"][:-1]
        completion = example["messages"][-1]["content"]
    elif dataset_type == "dolly":
        raw_prompt_content = example["prompt"]
        clean_content = raw_prompt_content.replace("\n\n### Response:\n", "").strip()
        prompt_msgs = [{"role": "user", "content": clean_content}]
        completion = example["output"]
    else:
        raise ValueError(f"Unsupported dataset_type: {dataset_type}")

    messages = prompt_msgs + [{"role": "assistant", "content": completion}]
    if tokenizer.chat_template is not None:
        prompt = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        if dataset_type == "dolly":
            prompt = raw_prompt_content
        else:
            prompt = prompt_msgs[-1]["content"]

    return {
        "prompt": prompt,
        "completion": completion,
        "messages": messages,
    }


def load_prompt_dataset(dataset_path: str, dataset_type: str, tokenizer: PreTrainedTokenizerBase):
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    return dataset.map(
        lambda x: _format_example(x, dataset_type=dataset_type, tokenizer=tokenizer),
        remove_columns=dataset.column_names,
        keep_in_memory=True,
    )
