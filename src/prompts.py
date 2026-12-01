"""Prompt construction shared by data prep, training, evaluation and the CLI.

Keeping a single implementation guarantees the model sees exactly the same
prompt format at inference time as it did during fine-tuning.
"""
from __future__ import annotations

from .config import SYSTEM_PROMPT

SYSTEM_TAG = "<|system|>"
USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"

INSTRUCTION = "Convert the following software requirement into a user story."


def build_prompt(requirement: str) -> str:
    """Return the training/inference prompt for a single requirement."""
    requirement = " ".join(requirement.strip().split())
    if not requirement:
        raise ValueError("requirement must be a non-empty string")
    return (
        f"{SYSTEM_TAG}\n{SYSTEM_PROMPT}\n"
        f"{USER_TAG}\n{INSTRUCTION}\n"
        f"Requirement: {requirement}\n"
        f"{ASSISTANT_TAG}\n"
    )


def extract_completion(text: str, eos_token: str | None = None) -> str:
    """Strip the prompt (if echoed) and any trailing EOS token from model output."""
    if ASSISTANT_TAG in text:
        text = text.split(ASSISTANT_TAG, maxsplit=1)[-1]
    if eos_token:
        text = text.split(eos_token, maxsplit=1)[0]
    return text.strip()
