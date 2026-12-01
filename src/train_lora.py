from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .config import CONFIG
from .tokenization import pad_labels, tokenize_batch

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class CausalLMCollator:
    """Pads inputs with the tokenizer and labels with -100 to the same length."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        import torch

        input_features = [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features]
        batch = self.tokenizer.pad(input_features, return_tensors="pt")
        max_len = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor(pad_labels([f["labels"] for f in features], max_len), dtype=torch.long)
        return batch


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(model_name: str):
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("Training requires torch and transformers. Run `pip install -r requirements.txt`.") from exc

    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map="auto" if use_cuda else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return model


def build_lora_model(model):
    from peft import LoraConfig, TaskType, get_peft_model

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=CONFIG.lora_rank,
        lora_alpha=CONFIG.lora_alpha,
        lora_dropout=CONFIG.lora_dropout,
        bias="none",
        target_modules=LORA_TARGET_MODULES,
    )
    peft_model = get_peft_model(model, config)
    peft_model.print_trainable_parameters()
    return peft_model


def tokenize_splits(raw_datasets, tokenizer, max_length: int):
    return raw_datasets.map(
        lambda batch: tokenize_batch(batch, tokenizer, max_length),
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen with LoRA for user story generation")
    parser.add_argument("--model-name", type=str, default=CONFIG.default_model_name)
    parser.add_argument("--train-file", type=Path, default=CONFIG.output_dir / "train.jsonl")
    parser.add_argument("--validation-file", type=Path, default=CONFIG.output_dir / "validation.jsonl")
    parser.add_argument("--output-dir", type=Path, default=CONFIG.output_dir / "lora_model")
    parser.add_argument("--max-length", type=int, default=CONFIG.max_length)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--dry-run", action="store_true", help="Tokenize the data and report stats without loading the model")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for path in (args.train_file, args.validation_file):
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}. Run `python -m src.data_prep` first.")

    from datasets import load_dataset

    raw_datasets = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.validation_file)},
    )
    tokenizer = load_tokenizer(args.model_name)
    tokenized = tokenize_splits(raw_datasets, tokenizer, args.max_length)

    if args.dry_run:
        for split in ("train", "validation"):
            lengths = [len(ids) for ids in tokenized[split]["input_ids"]]
            truncated = sum(1 for length in lengths if length >= args.max_length)
            print(f"{split}: {len(lengths)} examples, max length {max(lengths, default=0)}, {truncated} hit max_length")
        print("Dry run complete. Remove --dry-run to train.")
        return

    import torch
    from transformers import Trainer, TrainingArguments

    model = build_lora_model(load_model(args.model_name))

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        bf16=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=CausalLMCollator(tokenizer),
    )

    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
