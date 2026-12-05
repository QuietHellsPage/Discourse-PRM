from collections.abc import Iterator
from typing import TypedDict, cast

from datasets import DatasetDict
from transformers import PreTrainedTokenizerBase

from discourse_prm.config import DEFAULT_PREPARE_BATCH_SIZE
from discourse_prm.labels import Rating


class Question(TypedDict):
    problem: str


class Completion(TypedDict):
    text: str
    rating: int | None
    flagged: bool | None


class Step(TypedDict):
    completions: list[Completion]
    human_completion: str | None
    chosen_completion: int | None


class Label(TypedDict):
    steps: list[Step]


class RawBatch(TypedDict):
    question: list[Question]
    label: list[Label]


class PreparedBatch(TypedDict):
    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    labels: list[int]


def _token_ids(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    """
    Tokenize a text fragment without inserting special tokens.

    Args:
        tokenizer: Tokenizer for the model.
        text: Text fragment to tokenize.

    Returns:
        Token IDs for the fragment.
    """
    return cast(list[int], tokenizer(text, add_special_tokens=False)["input_ids"])


def _prepare_question(
    question: Question,
    label: Label,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Iterator[tuple[list[int], int]]:
    """
    Build classifier examples for one annotated question.

    Args:
        question: Question containing the problem statement.
        label: Annotation containing solution steps and candidate ratings.
        tokenizer: Tokenizer for the model.
        max_length: Maximum number of tokens in a complete example.

    Returns:
        An iterator of token IDs and class IDs for eligible completions,
        using the chosen or human-written earlier steps as context.
    """
    prefix = _token_ids(tokenizer, f"Problem:\n{question['problem']}\n\nSolution:\n")

    for step in label["steps"]:
        completions = step["completions"]
        for completion in completions:
            rating = completion["rating"]
            if rating is None or completion["flagged"]:
                continue

            input_ids = prefix + _token_ids(tokenizer, completion["text"] + "\n\n")
            if input_ids and len(input_ids) <= max_length:
                yield input_ids, Rating(rating).label_id

        chosen = step["chosen_completion"]
        if chosen is None:
            text = step["human_completion"]
        elif 0 <= chosen < len(completions):
            text = completions[chosen]["text"]
        else:
            raise ValueError(f"Invalid chosen completion index: {chosen}")
        if text is None:
            break

        prefix += _token_ids(tokenizer, text + "\n\n")
        if len(prefix) >= max_length:
            break


def prepare_batch(
    batch: RawBatch, tokenizer: PreTrainedTokenizerBase, max_length: int
) -> PreparedBatch:
    """
    Tokenize rated, unflagged completions within the sequence length limit.

    Args:
        batch: Aligned columns of questions and step annotations.
        tokenizer: Tokenizer for the model.
        max_length: Maximum number of tokens in a complete example.

    Returns:
        Token IDs, attention masks, and class IDs for the prepared examples.
    """
    if max_length < 1:
        raise ValueError("max_length must be positive.")

    examples: PreparedBatch = {"input_ids": [], "attention_mask": [], "labels": []}
    for question, label in zip(batch["question"], batch["label"], strict=True):
        for input_ids, label_id in _prepare_question(
            question, label, tokenizer, max_length
        ):
            examples["input_ids"].append(input_ids)
            examples["attention_mask"].append([1] * len(input_ids))
            examples["labels"].append(label_id)
    return examples


def prepare_dataset(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    *,
    batch_size: int = DEFAULT_PREPARE_BATCH_SIZE,
) -> DatasetDict:
    """
    Tokenize every supplied dataset split.

    Args:
        dataset: Dataset splits containing raw questions and annotations.
        tokenizer: Tokenizer for the model.
        max_length: Maximum number of tokens in a complete example.
        batch_size: Number of raw rows to process in one batch.

    Returns:
        Prepared splits with token IDs, attention masks, and class IDs.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not dataset:
        raise ValueError("The dataset has no splits to prepare.")

    prepared = DatasetDict()
    for name, split in dataset.items():
        try:
            prepared[name] = split.map(
                prepare_batch,
                batched=True,
                batch_size=batch_size,
                fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
                remove_columns=split.column_names,
            )
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Invalid PRM800K annotation in the '{name}' split: {error}"
            ) from error
        if not prepared[name]:
            raise ValueError(
                f"The '{name}' split has no usable examples after tokenization."
            )
    return prepared
