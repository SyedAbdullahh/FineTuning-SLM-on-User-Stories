from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .config import CONFIG
from .prompts import build_prompt

REQUIRED_FIELDS = ("id", "domain", "input", "output")


def validate_samples(samples: list[dict[str, Any]]) -> None:
    """Fail fast on malformed or duplicated samples instead of mid-training."""
    if not samples:
        raise ValueError("Dataset contains no samples")
    seen_ids: set[Any] = set()
    for index, sample in enumerate(samples):
        missing = [field for field in REQUIRED_FIELDS if field not in sample]
        if missing:
            raise ValueError(f"Sample at index {index} is missing fields: {', '.join(missing)}")
        for field in ("input", "output"):
            if not isinstance(sample[field], str) or not sample[field].strip():
                raise ValueError(f"Sample {sample['id']!r} has an empty '{field}'")
        if sample["id"] in seen_ids:
            raise ValueError(f"Duplicate sample id: {sample['id']!r}")
        seen_ids.add(sample["id"])


def load_dataset(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload["samples"] if isinstance(payload, dict) else payload
    validate_samples(samples)
    return samples


def split_samples(
    samples: list[dict[str, Any]],
    train_ratio: float,
    validation_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if train_ratio <= 0 or validation_ratio < 0:
        raise ValueError("train_ratio must be positive and validation_ratio non-negative")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("train_ratio + validation_ratio must be less than 1.0")

    rng = random.Random(seed)
    shuffled = samples[:]
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * validation_ratio)

    return shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]


def enrich_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for sample in samples:
        prompt = build_prompt(sample["input"])
        enriched.append(
            {
                "id": sample["id"],
                "domain": sample["domain"],
                "input": sample["input"],
                "output": sample["output"],
                "prompt": prompt,
                "text": prompt + sample["output"],
            }
        )
    return enriched


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset splits for user story fine-tuning")
    parser.add_argument("--dataset", type=Path, default=CONFIG.dataset_path)
    parser.add_argument("--output-dir", type=Path, default=CONFIG.output_dir)
    parser.add_argument("--train-ratio", type=float, default=CONFIG.train_ratio)
    parser.add_argument("--validation-ratio", type=float, default=CONFIG.validation_ratio)
    parser.add_argument("--seed", type=int, default=CONFIG.split_seed)
    args = parser.parse_args()

    samples = load_dataset(args.dataset)
    train, validation, test = split_samples(samples, args.train_ratio, args.validation_ratio, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepared_train = enrich_samples(train)
    prepared_validation = enrich_samples(validation)
    prepared_test = enrich_samples(test)

    write_jsonl(args.output_dir / "train.jsonl", prepared_train)
    write_jsonl(args.output_dir / "validation.jsonl", prepared_validation)
    write_jsonl(args.output_dir / "test.jsonl", prepared_test)

    summary = {
        "source_dataset": str(args.dataset),
        "train_samples": len(prepared_train),
        "validation_samples": len(prepared_validation),
        "test_samples": len(prepared_test),
        "prompt_format": "<|system|> / <|user|> / <|assistant|>",
    }
    (args.output_dir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
