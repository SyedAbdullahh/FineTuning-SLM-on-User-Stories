"""Dependency-free text metrics used to score generated user stories."""
from __future__ import annotations

import re
from typing import Iterable

FORMAT_PATTERN = re.compile(r"^As an? .+?, I want to .+? so that .+?\.$", re.IGNORECASE)
_TOKEN_PATTERN = re.compile(r"[a-z0-9']+")


def normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with punctuation removed."""
    return _TOKEN_PATTERN.findall(text.lower())


def is_format_compliant(text: str) -> bool:
    """True if the text follows 'As a <role>, I want to <goal> so that <benefit>.'"""
    return bool(FORMAT_PATTERN.match(normalize_whitespace(text)))


def simple_overlap(reference: str, candidate: str) -> float:
    """Fraction of unique reference tokens that also appear in the candidate (recall)."""
    ref_tokens = set(tokenize(reference))
    if not ref_tokens:
        return 0.0
    cand_tokens = set(tokenize(candidate))
    return len(ref_tokens & cand_tokens) / len(ref_tokens)


def _lcs_length(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    if len(right) > len(left):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    return previous[-1]


def rouge_l_f1(reference: str, candidate: str) -> float:
    """ROUGE-L F1 based on the longest common token subsequence."""
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    lcs = _lcs_length(ref_tokens, cand_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(cand_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def score_pair(reference: str, generated: str) -> dict[str, float | bool]:
    return {
        "format_compliant": is_format_compliant(generated),
        "overlap": simple_overlap(reference, generated),
        "rouge_l": rouge_l_f1(reference, generated),
    }


def aggregate(scored: Iterable[dict], max_examples: int = 10) -> dict:
    """Summarise per-example scores into a report section."""
    rows = list(scored)
    total = len(rows)
    if total == 0:
        return {
            "format_compliance_rate": 0.0,
            "average_overlap": 0.0,
            "average_rouge_l": 0.0,
            "samples_evaluated": 0,
            "examples": [],
        }
    return {
        "format_compliance_rate": sum(1 for row in rows if row["format_compliant"]) / total,
        "average_overlap": sum(row["overlap"] for row in rows) / total,
        "average_rouge_l": sum(row["rouge_l"] for row in rows) / total,
        "samples_evaluated": total,
        "examples": rows[:max_examples],
    }
