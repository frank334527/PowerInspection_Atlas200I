from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_LORA_PATH = ROOT / "models" / "qwen_repair_lora"
LOCAL_MODEL_CANDIDATES = [
    ROOT / "models" / "Qwen" / "Qwen2___5-1___5B-Instruct",
    ROOT / "models" / "Qwen2.5-1.5B-Instruct",
    ROOT / "models" / "Qwen2___5-1___5B-Instruct",
]
MODEL_LABEL = "Qwen2.5-1.5B-Instruct-LoRA"
INSTRUCTION = "根据电力巡检结果生成维修建议"
REQUIRED_SECTIONS = ["故障结论", "原因分析", "影响分析", "维修建议", "安全注意事项", "工单优先级"]
_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen LoRA inference for power inspection repair advice.")
    parser.add_argument("--device_name", required=True, help="设备类型，例如：线夹")
    parser.add_argument("--fault_name", required=True, help="故障状态，例如：鸟巢")
    parser.add_argument("--risk_level", required=True, help="风险等级，例如：高风险")
    parser.add_argument("--confidence", default="", help="检测置信度，例如：0.850")
    parser.add_argument("--processing_status", default="", help="处理状态，例如：待处理")
    parser.add_argument("--line_name", default="示范线路", help="线路名称，例如：10kV示范线路")
    parser.add_argument("--tower_no", default="T001", help="杆塔编号，例如：T032")
    parser.add_argument("--image_source", default="摄像头巡检", help="图像来源，例如：开发板摄像头")
    parser.add_argument("--json", action="store_true", help="Output JSON.")
    parser.add_argument(
        "--model_name_or_path",
        default=None,
        help="Local model path or Hugging Face id. Defaults to local Qwen2.5 path when found.",
    )
    parser.add_argument("--lora_path", type=Path, default=DEFAULT_LORA_PATH)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--sampling_temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    return parser.parse_args()


def resolve_model_name_or_path(model_name_or_path: str | None) -> str:
    if model_name_or_path:
        return model_name_or_path
    for candidate in LOCAL_MODEL_CANDIDATES:
        if (candidate / "config.json").exists():
            return str(candidate)
    return DEFAULT_MODEL_NAME


def build_result(args: argparse.Namespace, advice: str, error: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "device_name": args.device_name,
        "fault_name": args.fault_name,
        "risk_level": args.risk_level,
        "llm_advice": advice,
        "model": MODEL_LABEL,
        "simulated": False,
    }
    if error:
        result["error"] = error
    return result


def print_result(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if "error" in result:
        print(f"错误: {result['error']}")
    print(result["llm_advice"])


def check_adapter(lora_path: Path) -> str | None:
    adapter_config = lora_path / "adapter_config.json"
    if not lora_path.exists():
        return f"LoRA adapter 目录不存在: {lora_path}"
    if not adapter_config.exists():
        return f"LoRA adapter 配置不存在: {adapter_config}。请先完成训练并确认 adapter 已保存。"
    return None


def require_package(package: str, install_hint: str) -> None:
    if importlib.util.find_spec(package) is None:
        raise RuntimeError(f"缺少依赖 {package}。请先安装推理依赖，例如：{install_hint}")


def build_input(args: argparse.Namespace) -> str:
    return "\n".join(
        [
            f"设备类型：{args.device_name}",
            f"故障状态：{args.fault_name}",
            f"风险等级：{args.risk_level}",
            f"置信度：{args.confidence or '未知'}",
            f"处理状态：{args.processing_status or '待处理'}",
        ]
    )


def build_prompt(args: argparse.Namespace) -> str:
    return (
        f"{INSTRUCTION}\n\n"
        f"巡检结果：\n{build_input(args)}\n\n"
        "当前开发板仅接入摄像头，未接入温湿度、风速、烟雾等环境传感器，"
        "请不要编造环境监测数据。"
        "请输出完整中文维修建议，必须包含以下小节："
        "故障结论、原因分析、影响分析、维修建议、安全注意事项、工单优先级。"
    )


def ensure_required_sections(text: str) -> str:
    advice = text.strip()
    missing_sections = [section for section in REQUIRED_SECTIONS if section not in advice]
    if not missing_sections:
        return advice

    appended = ["", "补充完整性检查："]
    for section in missing_sections:
        appended.append(f"{section}：模型未完整生成该项，建议由运维人员结合现场情况人工复核。")
    return advice + "\n".join(appended)


def load_model_and_tokenizer(model_name_or_path: str, lora_path: Path) -> tuple[Any, Any]:
    cache_key = (str(model_name_or_path), str(lora_path))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    require_package("torch", "pip install torch")
    require_package("transformers", "pip install transformers accelerate")
    require_package("peft", "pip install peft")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_files_only = Path(model_name_or_path).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        local_files_only=local_files_only,
    )
    model = PeftModel.from_pretrained(model, str(lora_path))
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    _MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


def generate_advice(args: argparse.Namespace) -> str:
    import torch

    args.model_name_or_path = resolve_model_name_or_path(args.model_name_or_path)
    model, tokenizer = load_model_and_tokenizer(args.model_name_or_path, args.lora_path)
    messages = [{"role": "user", "content": build_prompt(args)}]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"] if hasattr(encoded, "keys") and "input_ids" in encoded else encoded

    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids, device=device)

    max_new_tokens = max(32, min(int(args.max_new_tokens), 160))

    do_sample = args.sampling_temperature > 0
    generate_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": 1.05,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        generate_kwargs.update({"temperature": args.sampling_temperature, "top_p": args.top_p})

    with torch.inference_mode():
        generated_ids = model.generate(
            **generate_kwargs,
        )

    output_ids = generated_ids[0][input_ids.shape[-1] :]
    advice = tokenizer.decode(output_ids, skip_special_tokens=True)
    return ensure_required_sections(advice)


def main() -> None:
    args = parse_args()
    adapter_error = check_adapter(args.lora_path)
    if adapter_error:
        result = build_result(args, adapter_error, error=adapter_error)
        print_result(result, args.json)
        raise SystemExit(1)

    try:
        advice = generate_advice(args)
        result = build_result(args, advice)
        print_result(result, args.json)
    except Exception as exc:
        message = f"Qwen LoRA 推理失败: {exc}"
        result = build_result(args, message, error=message)
        print_result(result, args.json)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
