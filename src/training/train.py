"""Fine-tune a base model to generate LaTeX from natural-language prompts.

Approach: supervised fine-tuning (SFT) with LoRA/QLoRA on the dataset built
by ``src/dataset/build_dataset.py``. Loss is masked so the model only learns
from the LaTeX response, not from the prompt.

Usage:
    # Full training (GPU recommended)
    python src/training/train.py --config configs/training_config.yaml

    # CPU smoke test with a tiny model (verifies the pipeline end-to-end)
    python src/training/train.py --smoke-test

Outputs the LoRA adapter to ``outputs/latex-lora/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SYSTEM_PROMPT = (
    "You are an expert LaTeX typesetting assistant. Given a description of a "
    "document, output a complete, compilable LaTeX document. Output only the "
    "LaTeX code, with no explanations or markdown fences."
)


def load_config(path: str) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path: str) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_examples(records: list[dict], tokenizer, max_seq_length: int):
    """Tokenize records into (input_ids, labels) with loss on response only."""
    examples = []
    for rec in records:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rec["prompt"]},
            {"role": "assistant", "content": rec["latex_code"]},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt_text = tokenizer.apply_chat_template(
                messages[:2], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False
            )
        else:
            # Base models (e.g. gpt2 smoke test): plain text format.
            prompt_text = f"Prompt: {rec['prompt']}\nLaTeX:\n"
            full_text = prompt_text + rec["latex_code"] + tokenizer.eos_token

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        full_ids = full_ids[:max_seq_length]
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        labels = labels[:max_seq_length]
        examples.append({"input_ids": full_ids, "labels": labels})
    return examples


class LatexDataset:
    """Minimal torch Dataset wrapper (avoids a hard datasets dependency)."""

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class Collator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attn = [], [], []
        for f in features:
            ids = f["input_ids"]
            lab = f["labels"]
            pad = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)
            labels.append(lab + [-100] * pad)
            attn.append([1] * len(ids) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--smoke-test", action="store_true",
                        help="tiny CPU run with gpt2 to verify the pipeline")
    args = parser.parse_args()

    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        print(f"missing dependency: {exc.name}. "
              "Install with: pip install -r requirements.txt")
        return 1

    cfg = load_config(args.config)
    model_cfg = load_config(cfg.get("model_config", "configs/model_config.yaml"))

    if args.smoke_test:
        smoke = cfg.get("smoke_test", {})
        model_cfg["base_model"] = smoke.get("base_model", "gpt2")
        model_cfg["load_in_4bit"] = False
        model_cfg["torch_dtype"] = "float32"
        cfg["max_seq_length"] = smoke.get("max_seq_length", 512)
        cfg["num_train_epochs"] = smoke.get("num_train_epochs", 1)
        cfg["per_device_train_batch_size"] = smoke.get(
            "per_device_train_batch_size", 1)
        cfg["gradient_accumulation_steps"] = smoke.get(
            "gradient_accumulation_steps", 1)
        cfg["bf16"] = False
        cfg["gradient_checkpointing"] = False
        cfg["output_dir"] = "outputs/smoke-test"
        cfg["save_steps"] = 10**9  # don't save mid-run in smoke test
        cfg["eval_steps"] = 10**9
        cfg["logging_steps"] = 1
        max_steps = smoke.get("max_steps", 20)
    else:
        max_steps = -1

    # T4 GPUs lack native BF16 support; use FP16 for QLoRA instead.
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        if cfg.get("bf16") or model_cfg.get("torch_dtype") == "bfloat16":
            cfg["bf16"] = False
            cfg["fp16"] = True
            model_cfg["torch_dtype"] = "float16"
            print("GPU does not support BF16; using FP16.")

    train_records = load_jsonl(cfg["train_file"])
    val_records = load_jsonl(cfg["val_file"]) if Path(cfg["val_file"]).exists() else []
    print(f"train records: {len(train_records)}, val records: {len(val_records)}")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_seq = cfg["max_seq_length"]
    train_examples = build_examples(train_records, tokenizer, max_seq)
    val_examples = build_examples(val_records, tokenizer, max_seq)
    print(f"tokenized: {len(train_examples)} train / {len(val_examples)} val examples")

    # ---- model ----
    load_kwargs = {"torch_dtype": getattr(torch, model_cfg.get("torch_dtype", "bfloat16"), torch.float32)}
    if model_cfg.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=load_kwargs["torch_dtype"],
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"], **load_kwargs
    )
    model.config.use_cache = False

    # ---- LoRA ----
    if cfg.get("use_lora", True):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if model_cfg.get("load_in_4bit"):
            model = prepare_model_for_kbit_training(model)
        # Match configured target modules against the actual model. Different
        # architectures use different names (Qwen/LLaMA: q_proj..., GPT-2:
        # c_attn/c_proj), so fall back gracefully for e.g. the smoke test.
        available = {name.split(".")[-1] for name, _ in model.named_modules()}
        target_modules = [t for t in cfg["lora_target_modules"] if t in available]
        if not target_modules:
            target_modules = [t for t in ("c_attn", "c_proj") if t in available]
        if not target_modules:
            target_modules = cfg["lora_target_modules"]  # peft will error clearly
        print(f"LoRA target modules: {target_modules}")
        lora_cfg = LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    # transformers>=5 removed warmup_ratio; derive warmup_steps from it
    # (warmup_steps exists in both 4.x and 5.x).
    import math

    steps_per_epoch = max(
        1,
        math.ceil(
            len(train_examples)
            / (cfg["per_device_train_batch_size"]
               * cfg["gradient_accumulation_steps"])
        ),
    )
    total_steps = max_steps if max_steps > 0 else steps_per_epoch * cfg["num_train_epochs"]
    warmup_steps = max(0, int(cfg.get("warmup_ratio", 0.03) * total_steps))

    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=max_steps,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=warmup_steps,
        weight_decay=cfg.get("weight_decay", 0.01),
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 100),
        eval_strategy="steps" if val_examples else "no",
        eval_steps=cfg.get("eval_steps", 100) if val_examples else 10**9,
        bf16=cfg.get("bf16", False),
        fp16=cfg.get("fp16", False),
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        report_to=cfg.get("report_to", "none"),
        seed=cfg.get("seed", 42),
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=LatexDataset(train_examples),
        eval_dataset=LatexDataset(val_examples) if val_examples else None,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    trainer.train()

    out = Path(cfg["output_dir"])
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    print(f"saved to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
