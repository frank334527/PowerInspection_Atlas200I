from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_DATA_PATH = ROOT / "datasets" / "repair_llm_sft.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "qwen_repair_lora"
LOCAL_MODEL_CANDIDATES = [
    ROOT / "models" / "Qwen" / "Qwen2___5-1___5B-Instruct",
    ROOT / "models" / "Qwen2.5-1.5B-Instruct",
    ROOT / "models" / "Qwen2___5-1___5B-Instruct",
]


def require_package(package: str, install_hint: str) -> None:
    if importlib.util.find_spec(package) is None:
        raise RuntimeError(f"缺少依赖 {package}。请先安装训练依赖，例如：{install_hint}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA/LoRA fine-tuning for Qwen repair advice generation.")
    parser.add_argument(
        "--model_name_or_path",
        default=None,
        help="Local model path or Hugging Face id. Defaults to local Qwen2.5 path when found.",
    )
    parser.add_argument("--train_file", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_train_epochs", type=float, default=3)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit QLoRA and use standard LoRA.")
    parser.add_argument("--resume_from_checkpoint", default=None, help="Checkpoint path or 'auto'.")
    return parser.parse_args()


def resolve_model_name_or_path(model_name_or_path: str | None) -> str:
    if model_name_or_path:
        return model_name_or_path
    for candidate in LOCAL_MODEL_CANDIDATES:
        if (candidate / "config.json").exists():
            return str(candidate)
    return DEFAULT_MODEL_NAME


def check_runtime() -> None:
    require_package("torch", "pip install torch")
    require_package("transformers", "pip install transformers accelerate")
    require_package("peft", "pip install peft")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，已停止训练。请在具备 NVIDIA GPU 和 CUDA 的环境中运行，不建议强行 CPU 训练。")


def pick_optim(use_4bit: bool) -> str:
    if use_4bit and importlib.util.find_spec("bitsandbytes") is not None:
        return "paged_adamw_8bit"
    return "adamw_torch"


def find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    checkpoints = [path for path in output_dir.glob("checkpoint-*") if path.is_dir()]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda path: int(path.name.rsplit("-", 1)[-1]) if path.name.rsplit("-", 1)[-1].isdigit() else -1)
    return str(checkpoints[-1])


def load_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"训练数据不存在: {path}")

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            item = json.loads(line)
            for key in ("instruction", "input", "output"):
                if key not in item:
                    raise ValueError(f"{path}:{line_no} 缺少字段 {key}")
            rows.append(item)

    if not rows:
        raise ValueError(f"训练数据为空: {path}")
    return rows


def build_prompt(sample: dict[str, str]) -> str:
    return f"{sample['instruction']}\n\n巡检结果：\n{sample['input']}"


def to_token_id_list(value: Any) -> list[int]:
    if hasattr(value, "keys") and "input_ids" in value:
        value = value["input_ids"]
    if hasattr(value, "ids"):
        return [int(token_id) for token_id in value.ids]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    return [int(token_id) for token_id in value]


def tokenize_sample(tokenizer: Any, sample: dict[str, str], max_seq_length: int) -> dict[str, list[int]]:
    prompt_messages = [{"role": "user", "content": build_prompt(sample)}]
    full_messages = prompt_messages + [{"role": "assistant", "content": sample["output"]}]

    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    full_ids = tokenizer.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    prompt_ids = to_token_id_list(prompt_ids)
    full_ids = to_token_id_list(full_ids)

    input_ids = full_ids[:max_seq_length]
    attention_mask = [1] * len(input_ids)
    labels = input_ids.copy()
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class RepairAdviceDataset:
    def __init__(self, tokenizer: Any, rows: list[dict[str, str]], max_seq_length: int) -> None:
        self.features = [tokenize_sample(tokenizer, row, max_seq_length) for row in rows]

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.features[index]


@dataclass
class CausalDataCollator:
    tokenizer: Any

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)
        pad_id = self.tokenizer.pad_token_id
        batch = {"input_ids": [], "attention_mask": [], "labels": []}

        for feature in features:
            pad_length = max_length - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + [pad_id] * pad_length)
            batch["attention_mask"].append(feature["attention_mask"] + [0] * pad_length)
            batch["labels"].append(feature["labels"] + [-100] * pad_length)

        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def build_model_and_tokenizer(args: argparse.Namespace, use_4bit: bool) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16,
        "device_map": "auto",
    }

    if use_4bit:
        if importlib.util.find_spec("bitsandbytes") is None:
            print("未检测到 bitsandbytes，自动退回标准 LoRA；如需 QLoRA 请安装 bitsandbytes。")
            use_4bit = False
        else:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def train(args: argparse.Namespace) -> None:
    check_runtime()

    import torch
    from transformers import Trainer, TrainingArguments

    args.model_name_or_path = resolve_model_name_or_path(args.model_name_or_path)
    requested_4bit = not args.no_4bit
    use_4bit = requested_4bit and importlib.util.find_spec("bitsandbytes") is not None
    optim = pick_optim(use_4bit)

    print(f"训练数据: {args.train_file}")
    print(f"基础模型: {args.model_name_or_path}")
    print(f"输出目录: {args.output_dir}")
    print(f"训练方式: {'QLoRA 4-bit' if use_4bit else 'LoRA'}")
    print(f"优化器: {optim}")

    rows = load_jsonl(args.train_file)
    model, tokenizer = build_model_and_tokenizer(args, use_4bit)
    dataset = RepairAdviceDataset(tokenizer, rows, args.max_seq_length)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        fp16=True,
        optim=optim,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        warmup_steps=5,
        lr_scheduler_type="cosine",
    )

    resume_from_checkpoint = None
    if args.resume_from_checkpoint == "auto":
        resume_from_checkpoint = find_latest_checkpoint(args.output_dir)
    elif args.resume_from_checkpoint:
        resume_from_checkpoint = args.resume_from_checkpoint

    try:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=CausalDataCollator(tokenizer),
        )
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"LoRA adapter 已保存到: {args.output_dir}")
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA 显存不足，训练已停止。请降低 --max_seq_length、保持 batch_size=1、"
            "增加 gradient_accumulation_steps，或使用更小模型。"
        ) from exc


def main() -> None:
    args = parse_args()
    try:
        train(args)
    except RuntimeError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
