from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path so `from src` imports work when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG  # noqa: E402
from src.metrics import is_format_compliant  # noqa: E402
from src.prompts import build_prompt  # noqa: E402

EXIT_COMMANDS = {"exit", "quit", ":q"}


def load(model_name: str, adapter_path: Path | None):
    try:
        from src.evaluate import load_models
    except ImportError as exc:
        raise RuntimeError("This script requires torch, transformers, and peft. Install requirements.txt first.") from exc
    return load_models(model_name, adapter_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interact with the fine-tuned Qwen user-story model in CLI")
    parser.add_argument("--model-name", type=str, default=CONFIG.default_model_name, help="Base model name")
    parser.add_argument("--adapter-path", type=Path, default=CONFIG.output_dir / "lora_model", help="LoRA adapter directory")
    parser.add_argument("--max-new-tokens", type=int, default=96, help="Maximum generated tokens")
    args = parser.parse_args()

    adapter_path: Path | None = args.adapter_path
    if not adapter_path.exists():
        print(f"Warning: adapter path not found: {adapter_path}. Base model will be used.")
        adapter_path = None

    model, tokenizer = load(args.model_name, adapter_path)
    from src.evaluate import generate

    print("User story CLI ready. Type a software requirement, or 'exit' to quit.")
    while True:
        try:
            user_input = input("requirement> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if user_input.lower() in EXIT_COMMANDS:
            print("bye")
            break
        if not user_input:
            continue

        response = generate(model, tokenizer, build_prompt(user_input), args.max_new_tokens)
        marker = "" if is_format_compliant(response) else "  (warning: not in 'As a ..., I want to ... so that ...' format)"
        print(f"story> {response}{marker}\n")


if __name__ == "__main__":
    main()
