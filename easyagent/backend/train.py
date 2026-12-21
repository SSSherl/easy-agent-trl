"""SFT training loop wrapper (TRL SFTTrainer + LoRA).

Kept deliberately thin: TRL moves fast, so we pin versions in pyproject and
wrap only what we need. The heavy lifting (dataset with pre-computed labels)
is done by easyagent.backend.to_sft - we pass pre-tokenized samples straight
through with a passthrough collator.

Server usage (single GPU, LoRA):

    python -m easyagent.backend.train \
        --trajectories traj.jsonl --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --output ./checkpoints --epochs 2 --lora-r 16
"""

from typing import Any

from easyagent.backend.filter import filter_trajectories
from easyagent.backend.to_sft import encode_trajectories
from easyagent.storage import load_trajectories


def build_dataset(
    trajectory_path: str,
    tokenizer: Any,
    threshold: float = 1.0,
    max_per_task: int | None = None,
    max_length: int = 4096,
) -> tuple[list[dict[str, list[int]]], dict]:
    """trajectories JSONL -> filtered -> tokenized dataset + stats."""
    trajectories = load_trajectories(trajectory_path)
    kept, filter_stats = filter_trajectories(
        trajectories, threshold=threshold, max_per_task=max_per_task
    )
    samples = encode_trajectories(kept, tokenizer, max_length=max_length)
    stats = {**filter_stats, "encoded": len(samples)}
    return samples, stats


def train_sft(
    trajectory_path: str,
    model_name_or_path: str,
    output_dir: str = "./checkpoints",
    epochs: float = 2.0,
    learning_rate: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    use_lora: bool = True,
    per_device_batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    max_length: int = 4096,
    threshold: float = 1.0,
    seed: int = 42,
) -> Any:
    """Run SFT on scored trajectories. Returns the HF trainer for inspection."""
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    samples, stats = build_dataset(
        trajectory_path,
        tokenizer,
        threshold=threshold,
        max_length=max_length,
    )
    if not samples:
        raise RuntimeError(f"no trainable samples after filtering: {stats}")

    def collator(features: list[dict]) -> dict[str, Any]:
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]
        max_len = max(len(ids) for ids in input_ids)
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        batch_input = [ids + [pad_id] * (max_len - len(ids)) for ids in input_ids]
        batch_labels = [lb + [-100] * (max_len - len(lb)) for lb in labels]
        return {
            "input_ids": torch.tensor(batch_input, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(
                [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in input_ids],
                dtype=torch.long,
            ),
        }

    model_kwargs: dict[str, Any] = {}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["torch_dtype"] = torch.float32  # CPU smoke runs
    if use_lora:
        from peft import LoraConfig

        model_kwargs["peft_config"] = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)

    config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        bf16=torch.cuda.is_available(),
        logging_steps=1,
        save_strategy="no" if not torch.cuda.is_available() else "epoch",
        report_to=[],
        seed=seed,
        # TRL <0.20 uses max_seq_length; newer versions renamed it max_length
        max_seq_length=max_length,
    )

    dataset = Dataset.from_list(samples)
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return trainer


def main() -> None:  # pragma: no cover - CLI entry
    import argparse

    parser = argparse.ArgumentParser(description="easy-agent-trl SFT trainer")
    parser.add_argument("--trajectories", required=True, help="scored trajectories JSONL")
    parser.add_argument("--model", required=True, help="base model name or path")
    parser.add_argument("--output", default="./checkpoints")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()

    trainer = train_sft(
        trajectory_path=args.trajectories,
        model_name_or_path=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        use_lora=not args.no_lora,
        threshold=args.threshold,
        max_length=args.max_length,
    )
    print(f"done. checkpoints in {trainer.args.output_dir}")


if __name__ == "__main__":  # pragma: no cover
    main()
