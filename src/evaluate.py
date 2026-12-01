from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Callable, Sequence

from .config import CONFIG
from .metrics import aggregate, score_pair
from .prompts import extract_completion


def load_models(model_name: str, adapter_path: Path | None):
    """Load the base model once; wrap it with the LoRA adapter when available.

    The baseline is evaluated with the adapter disabled, so the weights are only
    loaded into memory a single time.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map="auto" if use_cuda else None,
        trust_remote_code=True,
    )
    if adapter_path is not None:
        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_path}. Train first or pass --baseline-only.")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 96) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return extract_completion(tokenizer.decode(new_tokens, skip_special_tokens=True), tokenizer.eos_token)


def evaluate_records(records: Sequence[dict], generate_fn: Callable[[str], str]) -> dict:
    scored = []
    for record in records:
        generated = generate_fn(record["prompt"])
        scored.append(
            {
                "id": record["id"],
                "reference": record["output"],
                "generated": generated,
                **score_pair(record["output"], generated),
            }
        )
    return aggregate(scored)


def build_report(baseline: dict, fine_tuned: dict | None) -> dict:
    report: dict = {"baseline": baseline}
    if fine_tuned is not None:
        report["fine_tuned"] = fine_tuned
        report["delta"] = {
            key: fine_tuned[key] - baseline[key]
            for key in ("format_compliance_rate", "average_overlap", "average_rouge_l")
        }
    return report


def load_records(path: Path, limit: int | None) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Test file not found: {path}. Run `python -m src.data_prep` first.")
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records if limit is None else records[:limit]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline and fine-tuned user story models")
    parser.add_argument("--model-name", type=str, default=CONFIG.default_model_name)
    parser.add_argument("--adapter-path", type=Path, default=CONFIG.output_dir / "lora_model")
    parser.add_argument("--test-file", type=Path, default=CONFIG.output_dir / "test.jsonl")
    parser.add_argument("--output-file", type=Path, default=CONFIG.output_dir / "evaluation_report.json")
    parser.add_argument("--limit", type=int, default=20, help="Number of test examples (use 0 for all)")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--baseline-only", action="store_true", help="Skip the fine-tuned adapter")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip model loading; score the references against themselves to sanity-check the metrics",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    records = load_records(args.test_file, args.limit or None)
    reference_by_prompt = {record["prompt"]: record["output"] for record in records}

    if args.dry_run:
        print("Dry run evaluation: using reference outputs as generated outputs")
        baseline = evaluate_records(records, reference_by_prompt.__getitem__)
        report = build_report(baseline, baseline)
    else:
        adapter = None if args.baseline_only else args.adapter_path
        model, tokenizer = load_models(args.model_name, adapter)

        def run(prompt: str) -> str:
            return generate(model, tokenizer, prompt, args.max_new_tokens)

        disable = getattr(model, "disable_adapter", None)
        with disable() if adapter is not None and disable else contextlib.nullcontext():
            baseline = evaluate_records(records, run)
        fine_tuned = None if adapter is None else evaluate_records(records, run)
        report = build_report(baseline, fine_tuned)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        section: {key: value for key, value in values.items() if key != "examples"}
        for section, values in report.items()
    }
    print(json.dumps(summary, indent=2))
    print(f"Full report with examples written to {args.output_file}")


if __name__ == "__main__":
    main()
