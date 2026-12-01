"""Tokenization helpers for supervised fine-tuning with prompt masking.

This module has no torch/transformers import so it can be unit-tested with a
fake tokenizer.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

IGNORE_INDEX = -100


def encode_example(prompt: str, completion: str, tokenizer: Any, max_length: int) -> dict[str, list[int]]:
    """Encode one prompt/completion pair, masking prompt tokens out of the loss.

    If the pair is too long, the prompt is truncated from the left so the
    completion (the part the model learns from) is preserved as far as possible.
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive")

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    completion_ids = tokenizer.encode(completion + (tokenizer.eos_token or ""), add_special_tokens=False)

    completion_ids = completion_ids[:max_length]
    prompt_budget = max_length - len(completion_ids)
    prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []

    input_ids = prompt_ids + completion_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + completion_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def tokenize_batch(batch: Mapping[str, Sequence[str]], tokenizer: Any, max_length: int) -> dict[str, list[list[int]]]:
    """`datasets.map(batched=True)` adapter around :func:`encode_example`."""
    result: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for prompt, completion in zip(batch["prompt"], batch["output"]):
        encoded = encode_example(prompt, completion, tokenizer, max_length)
        for key in result:
            result[key].append(encoded[key])
    return result


def pad_labels(labels: Sequence[Sequence[int]], length: int) -> list[list[int]]:
    """Right-pad (or truncate) label rows to `length` with IGNORE_INDEX."""
    padded = []
    for row in labels:
        row = list(row[:length])
        padded.append(row + [IGNORE_INDEX] * (length - len(row)))
    return padded
