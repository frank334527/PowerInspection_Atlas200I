from __future__ import annotations

import os
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from fastapi import FastAPI
    from pydantic import BaseModel

    SERVICE_BACKEND = "fastapi"
except Exception:
    from flask import Flask, jsonify, request

    FastAPI = None
    BaseModel = object
    SERVICE_BACKEND = "flask"


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LOCAL_MODEL_CANDIDATES = [
    ROOT / "models" / "Qwen" / "Qwen2___5-0___5B-Instruct",
    ROOT / "models" / "Qwen2.5-0.5B-Instruct",
    ROOT / "models" / "Qwen2___5-0___5B-Instruct",
    ROOT / "models" / "Qwen" / "Qwen2___5-1___5B-Instruct",
    ROOT / "models" / "Qwen2.5-1.5B-Instruct",
    ROOT / "models" / "Qwen2___5-1___5B-Instruct",
]
DEFAULT_LORA_PATH = Path(os.environ.get("QWEN_LORA_PATH", str(ROOT / "models" / "qwen_repair_lora")))
MODEL_LABEL = "Qwen2.5-0.5B-Instruct-LoRA"
LOW_MEMORY = os.environ.get("QWEN_LOW_MEMORY", "0").strip().lower() in {"1", "true", "yes", "on"}
DISABLE_LORA = os.environ.get("QWEN_DISABLE_LORA", "0").strip().lower() in {"1", "true", "yes", "on"}
DEFAULT_MAX_NEW_TOKENS = 60 if LOW_MEMORY else 80
DEFAULT_MAX_INPUT_TOKENS = 384 if LOW_MEMORY else 512
CPU_TIMEOUT_SECONDS = float(os.environ.get("QWEN_CPU_TIMEOUT", "15"))
QWEN_LOCAL_ONLY = os.environ.get("QWEN_LOCAL_ONLY", "1").strip().lower() not in {"0", "false", "no", "off"}
QWEN_BACKEND = os.environ.get("QWEN_BACKEND", "transformers").strip().lower()
QWEN_MINDIE_URL = os.environ.get("QWEN_MINDIE_URL", "http://127.0.0.1:1025/v1/chat/completions")
QWEN_MINDIE_MODEL = os.environ.get("QWEN_MINDIE_MODEL", "Qwen2.5-0.5B-Instruct")
QWEN_MINDIE_TIMEOUT = float(os.environ.get("QWEN_MINDIE_TIMEOUT", "120"))


if SERVICE_BACKEND == "fastapi":

    class RepairRequest(BaseModel):
        device_name: str = "未知设备"
        fault_name: str = "未知故障"
        risk_level: str = "未知"
        confidence: str = ""
        processing_status: str = "待处理"
        confidence_note: str = ""
        max_new_tokens: int | None = None

else:

    class RepairRequest:
        def __init__(
            self,
            device_name: str = "未知设备",
            fault_name: str = "未知故障",
            risk_level: str = "未知",
            confidence: str = "",
            processing_status: str = "待处理",
            confidence_note: str = "",
            max_new_tokens: int | None = None,
        ) -> None:
            self.device_name = device_name
            self.fault_name = fault_name
            self.risk_level = risk_level
            self.confidence = confidence
            self.processing_status = processing_status
            self.confidence_note = confidence_note
            self.max_new_tokens = max_new_tokens

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> "RepairRequest":
            return cls(
                device_name=str(data.get("device_name") or "未知设备"),
                fault_name=str(data.get("fault_name") or "未知故障"),
                risk_level=str(data.get("risk_level") or "未知"),
                confidence=str(data.get("confidence") or ""),
                processing_status=str(data.get("processing_status") or "待处理"),
                confidence_note=str(data.get("confidence_note") or ""),
                max_new_tokens=data.get("max_new_tokens"),
            )


app = FastAPI(title="Power Inspection Qwen Repair Service") if SERVICE_BACKEND == "fastapi" else Flask(__name__)
model_lock = threading.Lock()
model: Any | None = None
tokenizer: Any | None = None
model_name_or_path = ""
active_device = "cpu"
load_cost = 0.0
load_error = ""


def resolve_model_name_or_path() -> str:
    env_model = os.environ.get("QWEN_MODEL_NAME_OR_PATH", "").strip()
    if env_model:
        return env_model
    for candidate in LOCAL_MODEL_CANDIDATES:
        if (candidate / "config.json").exists():
            return str(candidate)
    return DEFAULT_MODEL_NAME


def select_device() -> str:
    try:
        import torch_npu  # noqa: F401
        import torch

        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu"
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def load_model() -> None:
    global model, tokenizer, model_name_or_path, active_device, load_cost, load_error
    start = time.perf_counter()
    if QWEN_BACKEND == "mindie":
        model_name_or_path = QWEN_MINDIE_MODEL
        active_device = "mindie"
        load_error = ""
        load_cost = time.perf_counter() - start
        print(f"[qwen-service] backend: mindie endpoint={QWEN_MINDIE_URL}", flush=True)
        return

    active_device = select_device()
    model_name_or_path = resolve_model_name_or_path()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path_exists = Path(model_name_or_path).exists()
        if QWEN_LOCAL_ONLY and not model_path_exists:
            raise RuntimeError(
                f"Qwen local model not found: {model_name_or_path}. "
                "Place the base model under models/Qwen2.5-1.5B-Instruct or set QWEN_MODEL_NAME_OR_PATH."
            )
        local_files_only = QWEN_LOCAL_ONLY or model_path_exists
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype = torch.float16 if active_device in {"cuda", "npu"} else torch.float32
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": dtype,
            "local_files_only": local_files_only,
            "low_cpu_mem_usage": True,
        }
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)

        if not DISABLE_LORA and DEFAULT_LORA_PATH.exists() and (DEFAULT_LORA_PATH / "adapter_config.json").exists():
            from peft import PeftModel

            try:
                model = PeftModel.from_pretrained(model, str(DEFAULT_LORA_PATH))
            except Exception as exc:
                print(f"[qwen-service] LoRA adapter load failed, using base model only: {exc}", flush=True)

        if active_device == "cuda":
            model = model.cuda()
        elif active_device == "npu":
            model = model.to("npu")
        else:
            model = model.cpu()
        model.eval()
        load_error = ""
    except Exception as exc:
        model = None
        tokenizer = None
        load_error = str(exc)
    load_cost = time.perf_counter() - start
    print(f"[qwen-service] model load cost: {load_cost:.2f}s", flush=True)
    print(f"[qwen-service] device: {active_device}", flush=True)
    if load_error:
        print(f"[qwen-service] load error: {load_error}", flush=True)


def startup() -> None:
    load_model()


if SERVICE_BACKEND == "fastapi":
    app.on_event("startup")(startup)


def build_prompt(payload: RepairRequest) -> str:
    confidence_note = f" 特别提示:{payload.confidence_note}" if payload.confidence_note else ""
    if LOW_MEMORY:
        return (
            "请基于电力巡检结果，用一段简短中文给出维修建议，"
            "包含复核、处理、安全注意事项，不要编造环境数据。\n"
            f"设备:{payload.device_name}; 故障:{payload.fault_name}; "
            f"风险:{payload.risk_level}; 置信度:{payload.confidence or '未知'}; "
            f"状态:{payload.processing_status or '待处理'}。{confidence_note}"
        )
    return (
        "你是电力巡检维修助手。请只输出一段简短中文维修建议，不要分小节，"
        "不要编造温湿度、风速、烟雾等未提供的环境数据。\n"
        f"设备类型：{payload.device_name}\n"
        f"故障状态：{payload.fault_name}\n"
        f"风险等级：{payload.risk_level}\n"
        f"置信度：{payload.confidence or '未知'}\n"
        f"处理状态：{payload.processing_status or '待处理'}\n"
        f"{payload.confidence_note}\n"
        "建议应包含现场复核、维修处理、安全注意事项和工单优先级。"
    )


def generate_text(payload: RepairRequest) -> tuple[str, float, int]:
    if QWEN_BACKEND == "mindie":
        return generate_text_mindie(payload)

    import torch

    assert model is not None
    assert tokenizer is not None
    start = time.perf_counter()
    requested_tokens = payload.max_new_tokens or int(os.environ.get("QWEN_MAX_NEW_TOKENS", DEFAULT_MAX_NEW_TOKENS))
    min_new_tokens = 1 if LOW_MEMORY else 16
    max_new_tokens = max(min_new_tokens, min(int(requested_tokens), DEFAULT_MAX_NEW_TOKENS))
    max_input_tokens = int(os.environ.get("QWEN_MAX_INPUT_TOKENS", DEFAULT_MAX_INPUT_TOKENS))
    prompt = build_prompt(payload)
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"] if hasattr(encoded, "keys") and "input_ids" in encoded else encoded
    if input_ids.shape[-1] > max_input_tokens:
        input_ids = input_ids[:, -max_input_tokens:]

    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids, device=device)
    print(f"[qwen-service] max_new_tokens: {max_new_tokens}", flush=True)

    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    output_ids = generated_ids[0][input_ids.shape[-1] :]
    text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    generation_cost = time.perf_counter() - start
    return text, generation_cost, max_new_tokens


def generate_text_mindie(payload: RepairRequest) -> tuple[str, float, int]:
    start = time.perf_counter()
    requested_tokens = payload.max_new_tokens or int(os.environ.get("QWEN_MAX_NEW_TOKENS", DEFAULT_MAX_NEW_TOKENS))
    min_new_tokens = 1 if LOW_MEMORY else 16
    max_new_tokens = max(min_new_tokens, min(int(requested_tokens), DEFAULT_MAX_NEW_TOKENS))
    request_body = {
        "model": QWEN_MINDIE_MODEL,
        "messages": [{"role": "user", "content": build_prompt(payload)}],
        "max_tokens": max_new_tokens,
        "temperature": 0,
        "stream": False,
    }
    request_data = json.dumps(request_body, ensure_ascii=False).encode("utf-8")
    request_obj = urllib.request.Request(
        QWEN_MINDIE_URL,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request_obj, timeout=QWEN_MINDIE_TIMEOUT) as response:
        response_data = json.loads(response.read().decode("utf-8"))
    choices = response_data.get("choices") or []
    if not choices:
        raise RuntimeError(f"MindIE response has no choices: {response_data}")
    message = choices[0].get("message") or {}
    text = str(message.get("content") or choices[0].get("text") or "").strip()
    generation_cost = time.perf_counter() - start
    return text, generation_cost, max_new_tokens


def health_data() -> dict[str, Any]:
    if QWEN_BACKEND == "mindie":
        return {
            "ok": True,
            "llm_available": True,
            "qwen_status": "external",
            "backend": QWEN_BACKEND,
            "model": MODEL_LABEL,
            "model_name_or_path": QWEN_MINDIE_MODEL,
            "mindie_url": QWEN_MINDIE_URL,
            "load_cost": round(load_cost, 3),
            "device": active_device,
            "low_memory": LOW_MEMORY,
            "error": load_error,
        }

    return {
        "ok": model is not None and tokenizer is not None,
        "llm_available": model is not None and tokenizer is not None,
        "qwen_status": "ready" if model is not None and tokenizer is not None else "unavailable",
        "backend": QWEN_BACKEND,
        "model": MODEL_LABEL,
        "model_name_or_path": model_name_or_path,
        "load_cost": round(load_cost, 3),
        "device": active_device,
        "low_memory": LOW_MEMORY,
        "error": load_error,
    }


def generate_repair_data(payload: RepairRequest) -> dict[str, Any]:
    total_start = time.perf_counter()
    if QWEN_BACKEND != "mindie" and (model is None or tokenizer is None):
        return {
            "ok": False,
            "llm_available": False,
            "llm_advice": "",
            "llm_model": MODEL_LABEL,
            "qwen_status": "unavailable",
            "backend": QWEN_BACKEND,
            "load_cost": round(load_cost, 3),
            "generation_cost": 0.0,
            "device": active_device,
            "error": load_error or "model not loaded",
        }

    with model_lock:
        try:
            advice, generation_cost, _ = generate_text(payload)
            total_cost = time.perf_counter() - total_start
            print(f"[qwen-service] generation cost: {generation_cost:.2f}s", flush=True)
            print(f"[qwen-service] total cost: {total_cost:.2f}s", flush=True)
            print(f"[qwen-service] device: {active_device}", flush=True)
            if active_device == "cpu" and generation_cost > CPU_TIMEOUT_SECONDS:
                return {
                    "ok": False,
                    "llm_available": False,
                    "llm_advice": "",
                    "llm_model": MODEL_LABEL,
                    "qwen_status": "timeout",
                    "load_cost": round(load_cost, 3),
                    "generation_cost": round(generation_cost, 3),
                    "device": active_device,
                    "error": "CPU generation exceeded timeout budget",
                }
            return {
                "ok": True,
                "llm_available": True,
                "llm_advice": advice,
                "llm_model": MODEL_LABEL,
                "qwen_status": "ready",
                "backend": QWEN_BACKEND,
                "load_cost": round(load_cost, 3),
                "generation_cost": round(generation_cost, 3),
                "device": active_device,
            }
        except (urllib.error.URLError, TimeoutError) as exc:
            total_cost = time.perf_counter() - total_start
            print(f"[qwen-service] total cost: {total_cost:.2f}s", flush=True)
            print(f"[qwen-service] device: {active_device}", flush=True)
            return {
                "ok": False,
                "llm_available": False,
                "llm_advice": "",
                "llm_model": MODEL_LABEL,
                "qwen_status": "failed",
                "backend": QWEN_BACKEND,
                "load_cost": round(load_cost, 3),
                "generation_cost": 0.0,
                "device": active_device,
                "error": f"MindIE request failed: {exc}",
            }
        except Exception as exc:
            total_cost = time.perf_counter() - total_start
            print(f"[qwen-service] total cost: {total_cost:.2f}s", flush=True)
            print(f"[qwen-service] device: {active_device}", flush=True)
            return {
                "ok": False,
                "llm_available": False,
                "llm_advice": "",
                "llm_model": MODEL_LABEL,
                "qwen_status": "failed",
                "backend": QWEN_BACKEND,
                "load_cost": round(load_cost, 3),
                "generation_cost": 0.0,
                "device": active_device,
                "error": str(exc),
            }


if SERVICE_BACKEND == "fastapi":

    @app.get("/health")
    def health() -> dict[str, Any]:
        return health_data()

    @app.post("/generate_repair")
    def generate_repair(payload: RepairRequest) -> dict[str, Any]:
        return generate_repair_data(payload)

else:

    @app.get("/health")
    def health() -> Any:
        return jsonify(health_data())

    @app.post("/generate_repair")
    def generate_repair() -> Any:
        payload = RepairRequest.from_dict(request.get_json(silent=True) or {})
        return jsonify(generate_repair_data(payload))


if __name__ == "__main__":
    host = os.environ.get("QWEN_SERVICE_HOST", "127.0.0.1")
    port = int(os.environ.get("QWEN_SERVICE_PORT", "8001"))
    if SERVICE_BACKEND == "fastapi":
        import uvicorn

        uvicorn.run(app, host=host, port=port)
    else:
        startup()
        app.run(host=host, port=port, debug=False)
