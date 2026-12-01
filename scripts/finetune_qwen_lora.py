from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path so `from src` imports work when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG  # noqa: E402
from src.data_prep import enrich_samples, load_dataset, split_samples, write_jsonl  # noqa: E402
from src.train_lora import main as train_main  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Qwen small language model with LoRA on the user story dataset"
    )
    parser.add_argument("--dataset", type=Path, default=CONFIG.dataset_path, help="Path to user_story_dataset.json")
    parser.add_argument("--data-dir", type=Path, default=CONFIG.output_dir, help="Directory for generated train/validation/test splits")
    parser.add_argument("--output-dir", type=Path, default=CONFIG.output_dir / "lora_model", help="Directory to save the adapter")
    parser.add_argument("--model-name", type=str, default=CONFIG.default_model_name, help="Base Qwen model name")
    parser.add_argument("--train-ratio", type=float, default=CONFIG.train_ratio, help="Train split ratio")
    parser.add_argument("--validation-ratio", type=float, default=CONFIG.validation_ratio, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=CONFIG.split_seed, help="Random seed for splitting")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max-length", type=int, default=CONFIG.max_length, help="Maximum token length")
    parser.add_argument("--dry-run", action="store_true", help="Prepare data and tokenize without training")
    return parser.parse_args()


def prepare_splits(args: argparse.Namespace) -> tuple[Path, Path]:
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    samples = load_dataset(args.dataset)
    train, validation, test = split_samples(samples, args.train_ratio, args.validation_ratio, args.seed)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "validation": validation, "test": test}
    for name, rows in splits.items():
        write_jsonl(args.data_dir / f"{name}.jsonl", enrich_samples(rows))
    print(", ".join(f"{name}: {len(rows)}" for name, rows in splits.items()))
    return args.data_dir / "train.jsonl", args.data_dir / "validation.jsonl"


def main() -> None:
    args = parse_args()
    train_file, validation_file = prepare_splits(args)

    train_argv = [
        "--model-name", args.model_name,
        "--train-file", str(train_file),
        "--validation-file", str(validation_file),
        "--output-dir", str(args.output_dir),
        "--max-length", str(args.max_length),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
    ]
    if args.dry_run:
        train_argv.append("--dry-run")
    train_main(train_argv)


if __name__ == "__main__":
    main()
