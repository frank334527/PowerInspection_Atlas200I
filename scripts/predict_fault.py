from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "模型"
CONFIG_DIR = ROOT / "configs"
ANOMALY_MODEL = ROOT / "模型" / "故障" / "models" / "anomaly" / "best_model.pth"
ANOMALY_THRESHOLD_FILE = ROOT / "模型" / "故障" / "models" / "anomaly" / "threshold.txt"
CLASSIFIER_MODEL = ROOT / "模型" / "故障" / "models" / "classifier" / "best_model.pth"
BOARD_MODEL_ROOT = Path("/root/PowerInspection_Atlas200I/models")
OM_ANOMALY_MODEL = ROOT / "models" / "anomaly.om"
OM_CLASSIFIER_MODEL = ROOT / "models" / "classifier.om"
BOARD_OM_ANOMALY_MODEL = BOARD_MODEL_ROOT / "anomaly.om"
BOARD_OM_CLASSIFIER_MODEL = BOARD_MODEL_ROOT / "classifier.om"
ANOMALY_CONF_THRESHOLD = 0.60
CLASSIFIER_CONF_THRESHOLD = 0.60
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=UserWarning)
DEFAULT_LABELS = {
    0: "good",
    1: "missing_cap",
    2: "rust",
    3: "corrosion",
    4: "bird_nest",
    5: "peeling_paint",
}
FAULT_ALIASES = {
    "正常": "good",
    "normal": "good",
    "good": "good",
    "缺帽": "missing_cap",
    "missing_cap": "missing_cap",
    "missing-cap": "missing_cap",
    "missingcap": "missing_cap",
    "cap_missing": "missing_cap",
    "cap-missing": "missing_cap",
    "broken_insulator": "missing_cap",
    "锈蚀": "rust",
    "生锈": "rust",
    "rust": "rust",
    "rusty": "rust",
    "corrosion": "corrosion",
    "corrosao": "corrosion",
    "corrosão": "corrosion",
    "corros?o": "corrosion",
    "腐蚀": "corrosion",
    "peeling_paint": "peeling_paint",
    "peeling-paint": "peeling_paint",
    "掉漆": "peeling_paint",
    "鸟巢": "bird_nest",
    "bird_nest": "bird_nest",
    "bird-nest": "bird_nest",
    "nest": "bird_nest",
    "unknown": "pending_review",
    "failed": "pending_review",
    "uncertain": "pending_review",
    "低置信度": "pending_review",
    "pending_review": "pending_review",
}
ACCEPTED_FAULTS = {"good", "missing_cap", "rust", "corrosion", "bird_nest", "peeling_paint", "pending_review"}
FAULT_NAMES_CN = {
    "good": "正常",
    "missing_cap": "缺帽",
    "rust": "锈蚀",
    "corrosion": "腐蚀",
    "bird_nest": "鸟巢",
    "peeling_paint": "掉漆",
    "pending_review": "待模型确认",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict power equipment fault type.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--device", default="", help="Device raw label, e.g. clamp.")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="Output JSON. Kept for CLI compatibility.")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def find_default_model() -> Path | None:
    for path in (OM_CLASSIFIER_MODEL, BOARD_OM_CLASSIFIER_MODEL):
        if path.exists():
            return path
    return CLASSIFIER_MODEL if CLASSIFIER_MODEL.exists() else None


def load_labels(model_path: Path) -> dict[int, str]:
    candidates = [
        model_path.parent / "classes.json",
        model_path.parent / "classes.txt",
    ]
    for path in candidates:
        if not path.exists():
            continue
        if path.suffix.lower() == ".json":
            data = load_json(path)
            if all(str(key).isdigit() for key in data):
                return {int(key): normalize_fault_label(value) for key, value in data.items()}
            if all(isinstance(value, int) for value in data.values()):
                return {int(value): normalize_fault_label(key) for key, value in data.items()}
        if path.suffix.lower() in {".txt", ".names"}:
            labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if labels:
                return {index: normalize_fault_label(label) for index, label in enumerate(labels)}
        if path.suffix.lower() in {".yaml", ".yml"}:
            data = load_yaml(path)
            mapping = data.get("class_mapping", {})
            if mapping:
                return {int(index): normalize_fault_label(label) for label, index in mapping.items()}
    return DEFAULT_LABELS.copy()


def fault_name_cn(fault_type: str) -> str:
    return FAULT_NAMES_CN.get(fault_type, "待模型确认")


def normalize_fault_label(label: Any) -> str:
    key = str(label or "").strip().lower().replace(" ", "_")
    return FAULT_ALIASES.get(key, key if key in ACCEPTED_FAULTS else "pending_review")


def is_rust_like_fault(fault_type: str) -> bool:
    return fault_type in {"rust", "corrosion", "peeling_paint"}


def apply_device_constraint(fault_type: str, device: str) -> tuple[str, bool]:
    if not device:
        return fault_type, False
    mapping_path = CONFIG_DIR / "device_fault_map.json"
    if not mapping_path.exists():
        return fault_type, False
    allowed = load_json(mapping_path).get(device)
    if fault_type == "pending_review":
        return fault_type, False
    if fault_type in ACCEPTED_FAULTS:
        return fault_type, False
    return "pending_review", True


def softmax(values: list[float]) -> list[float]:
    import math

    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def preprocess_pil(image_path: Path, size: int = 224) -> Any:
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


def predict_pth(model_path: Path, image_path: Path, labels: dict[int, str]) -> tuple[str, float, str]:
    import torch
    import torch.nn as nn
    from torchvision import models

    try:
        state = torch.load(model_path, map_location="cpu")
    except Exception:
        state = torch.load(model_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "fc.weight" not in state:
        raise RuntimeError("PTH 文件不是可识别的 ResNet state_dict，缺少 fc.weight。")

    num_classes = int(state["fc.weight"].shape[0])
    if len(labels) != num_classes:
        print(f"[fault-warning] classifier output classes={num_classes} but labels count={len(labels)}", flush=True)
        print("[fault-warning] classifier label mapping mismatch", flush=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(state)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    image_tensor = preprocess_pil(image_path).to(device)

    with torch.no_grad():
        logits = model(image_tensor)[0]
        probs = torch.softmax(logits, dim=0)
        confidence, index = torch.max(probs, dim=0)

    raw_label = labels.get(int(index.item()), DEFAULT_LABELS.get(int(index.item()), "pending_review"))
    probs_list = [round(float(value), 6) for value in probs.detach().cpu().tolist()]
    message = (
        f"resnet18 pth inference success; [fault] classifier classes: {labels}; "
        f"[fault] classifier softmax={probs_list}; "
        f"[fault] classifier pred index={int(index.item())}, class={normalize_fault_label(raw_label)}, confidence={float(confidence.item()):.6f}"
    )
    return normalize_fault_label(raw_label), float(confidence.item()), message


def predict_onnx(model_path: Path, image_path: Path, labels: dict[int, str]) -> tuple[str, float, str]:
    import numpy as np
    import onnxruntime as ort

    tensor = preprocess_pil(image_path).numpy().astype(np.float32)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})
    logits = outputs[0][0].astype(float).tolist()
    probs = softmax(logits)
    index = int(max(range(len(probs)), key=lambda item: probs[item]))
    raw_label = labels.get(index, "pending_review")
    message = (
        f"onnx inference success; [fault] classifier classes: {labels}; "
        f"[fault] classifier softmax={[round(float(value), 6) for value in probs]}; "
        f"[fault] classifier pred index={index}, class={normalize_fault_label(raw_label)}, confidence={float(probs[index]):.6f}"
    )
    return normalize_fault_label(raw_label), float(probs[index]), message


def predict_pt(model_path: Path, image_path: Path, labels: dict[int, str]) -> tuple[str, float, str]:
    try:
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        results = model.predict(source=str(image_path), verbose=False)
        result = results[0]
        probs = getattr(result, "probs", None)
        if probs is not None:
            index = int(probs.top1)
            confidence = float(probs.top1conf)
            names = getattr(result, "names", {}) or getattr(model, "names", {})
            label = names.get(index, labels.get(index, "pending_review")) if isinstance(names, dict) else labels.get(index, "pending_review")
            message = (
                f"ultralytics yolo classification inference success; [fault] classifier classes: {labels}; "
                f"[fault] classifier pred index={index}, class={normalize_fault_label(label)}, confidence={confidence:.6f}"
            )
            return normalize_fault_label(label), confidence, message
    except Exception:
        pass

    import torch

    try:
        model = torch.jit.load(str(model_path), map_location="cpu")
    except Exception as exc:
        raise RuntimeError(f"PT 文件无法按 YOLO 分类或 TorchScript 加载: {exc}") from exc
    model.eval()
    tensor = preprocess_pil(image_path)
    with torch.no_grad():
        output = model(tensor)
        if isinstance(output, (list, tuple)):
            output = output[0]
        probs = torch.softmax(output[0], dim=0)
        confidence, index = torch.max(probs, dim=0)
    raw_label = labels.get(int(index.item()), "pending_review")
    probs_list = [round(float(value), 6) for value in probs.detach().cpu().tolist()]
    message = (
        f"torchscript inference success; [fault] classifier classes: {labels}; "
        f"[fault] classifier softmax={probs_list}; "
        f"[fault] classifier pred index={int(index.item())}, class={normalize_fault_label(raw_label)}, confidence={float(confidence.item()):.6f}"
    )
    return normalize_fault_label(raw_label), float(confidence.item()), message


def preprocess_om_image(image_path: Path, size: int = 224) -> Any:
    import numpy as np
    from PIL import Image

    image = Image.open(image_path).convert("RGB").resize((size, size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    array = (array - mean) / std
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)


def predict_om_classifier(model_path: Path, image_path: Path, labels: dict[int, str]) -> tuple[str, float, str]:
    import numpy as np
    from acl_om_runtime import OmModel

    tensor = preprocess_om_image(image_path)
    with OmModel(model_path) as model:
        logits = model.run(tensor)[0].reshape(-1).astype(float).tolist()
    probs = softmax(logits)
    index = int(max(range(len(probs)), key=lambda item: probs[item]))
    raw_label = labels.get(index, DEFAULT_LABELS.get(index, "pending_review"))
    message = (
        f"om classifier inference success; [fault] classifier classes: {labels}; "
        f"[fault] classifier softmax={[round(float(value), 6) for value in probs]}; "
        f"[fault] classifier pred index={index}, class={normalize_fault_label(raw_label)}, confidence={float(probs[index]):.6f}"
    )
    return normalize_fault_label(raw_label), float(probs[index]), message


def predict_fault(model_path: Path, image_path: Path) -> tuple[str, float, str]:
    labels = load_labels(model_path)
    suffix = model_path.suffix.lower()
    if suffix == ".om":
        return predict_om_classifier(model_path, image_path, labels)
    if suffix == ".pth":
        return predict_pth(model_path, image_path, labels)
    if suffix == ".onnx":
        return predict_onnx(model_path, image_path, labels)
    if suffix == ".pt":
        return predict_pt(model_path, image_path, labels)
    raise RuntimeError(f"不支持的模型格式: {suffix}")


def load_anomaly_checkpoint(model_path: Path) -> dict[str, Any]:
    try:
        import joblib

        data = joblib.load(model_path)
    except Exception:
        import pickle

        with model_path.open("rb") as f:
            data = pickle.load(f)
    if not isinstance(data, dict) or "memory_bank" not in data or "random_projection" not in data:
        raise RuntimeError("anomaly model checkpoint is missing memory_bank/random_projection")
    return data


def anomaly_threshold() -> float:
    if ANOMALY_THRESHOLD_FILE.exists():
        return float(ANOMALY_THRESHOLD_FILE.read_text(encoding="utf-8").strip())
    return 0.0


def extract_anomaly_features(image_path: Path, input_size: int) -> Any:
    import numpy as np
    import torch
    from torchvision import models, transforms
    from PIL import Image

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Identity()
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        features = model(tensor).cpu().numpy().astype(np.float32)
    return features


def anomaly_confidence(score: float, threshold: float, result: str) -> float:
    if threshold <= 0:
        return 0.0
    if result == "normal":
        return max(0.0, min(0.99, 1.0 - min(score / threshold, 1.0) * 0.4))
    return max(0.0, min(0.99, 0.6 + min(max(score - threshold, 0.0) / threshold, 1.0) * 0.39))


def predict_anomaly(image_path: Path) -> tuple[str, float, float, str]:
    import numpy as np

    checkpoint = load_anomaly_checkpoint(ANOMALY_MODEL)
    memory_bank = checkpoint["memory_bank"].astype(np.float32)
    projection = checkpoint["random_projection"]
    input_size = int(checkpoint.get("input_size") or 224)
    threshold = anomaly_threshold()
    if threshold <= 0:
        raise RuntimeError("anomaly threshold is missing or invalid")

    features = extract_anomaly_features(image_path, input_size)
    projected = projection.transform(features).astype(np.float32)
    distances = np.linalg.norm(memory_bank - projected[0], axis=1)
    score = float(distances.min())
    result = "abnormal" if score > threshold else "normal"
    confidence = anomaly_confidence(score, threshold, result)
    pred_index = 1 if result == "abnormal" else 0
    message = (
        "[fault] anomaly classes: {0: 'normal', 1: 'abnormal'}; "
        f"[fault] anomaly pred index={pred_index}, class={result}, confidence={confidence:.6f}; "
        f"anomaly score={score:.6f}, threshold={threshold:.6f}"
    )
    return result, confidence, score, message


def build_two_stage_failure(message: str, classifier_used: bool = False) -> dict[str, Any]:
    return {
        "ok": False,
        "fault_type": "pending_review",
        "fault_name_cn": fault_name_cn("pending_review"),
        "confidence": 0.0,
        "anomaly_result": "failed",
        "anomaly_confidence": 0.0,
        "classifier_used": classifier_used,
        "classifier_result": "",
        "classifier_confidence": 0.0,
        "simulated": True,
        "anomaly_model_path": str(ANOMALY_MODEL),
        "classifier_model_path": str(CLASSIFIER_MODEL),
        "model_path": str(CLASSIFIER_MODEL),
        "message": message,
    }


def predict_fault_two_stage(image_path: Path, device: str) -> dict[str, Any]:
    om_classifier = find_default_model()
    if om_classifier and om_classifier.suffix.lower() == ".om":
        checks = [
            f"[fault-model-check] anomaly om model path: {OM_ANOMALY_MODEL if OM_ANOMALY_MODEL.exists() else BOARD_OM_ANOMALY_MODEL}",
            f"[fault-model-check] anomaly om model exists: {OM_ANOMALY_MODEL.exists() or BOARD_OM_ANOMALY_MODEL.exists()}",
            f"[fault-model-check] classifier om model path: {om_classifier}",
            f"[fault-model-check] classifier om model exists: {om_classifier.exists()}",
            "[fault] classifier om start",
        ]
        try:
            classifier_fault, classifier_conf, classifier_msg = predict_fault(om_classifier, image_path)
        except Exception as exc:
            return build_two_stage_failure("; ".join(checks + [f"classifier om failed: {exc}; pending review"]), classifier_used=True)
        classifier_fault = normalize_fault_label(classifier_fault)
        if classifier_conf < CLASSIFIER_CONF_THRESHOLD and classifier_fault != "pending_review":
            checks.append("[fault-map] low confidence but keep model label")
        classifier_fault, corrected = apply_device_constraint(classifier_fault, device)
        final_conf = classifier_conf if classifier_fault != "pending_review" else 0.0
        anomaly_result = "normal" if classifier_fault == "good" else "abnormal"
        checks.append(f"[fault] classifier result: {classifier_fault}, confidence={classifier_conf:.6f}, {classifier_msg}")
        checks.append("[fault] anomaly om exports feature map only; classifier good/non-good is used as board normal/abnormal decision")
        if corrected:
            checks.append("[fault] classifier result adjusted by device fault map")
        checks.append(f"[fault] final fault_type={classifier_fault}")
        return {
            "ok": classifier_fault != "pending_review",
            "fault_type": classifier_fault,
            "fault_name_cn": fault_name_cn(classifier_fault),
            "confidence": round(float(final_conf), 6),
            "anomaly_result": anomaly_result,
            "anomaly_confidence": round(float(final_conf), 6) if classifier_fault == "good" else 0.0,
            "classifier_used": True,
            "classifier_result": classifier_fault,
            "classifier_confidence": round(float(classifier_conf), 6),
            "simulated": classifier_fault == "pending_review",
            "anomaly_model_path": str(OM_ANOMALY_MODEL if OM_ANOMALY_MODEL.exists() else BOARD_OM_ANOMALY_MODEL),
            "classifier_model_path": str(om_classifier),
            "model_path": str(om_classifier),
            "message": "; ".join(checks),
        }

    checks = [
        f"[fault-model-check] anomaly model path: {ANOMALY_MODEL}",
        f"[fault-model-check] anomaly model exists: {ANOMALY_MODEL.exists()}",
        f"[fault-model-check] classifier model path: {CLASSIFIER_MODEL}",
        f"[fault-model-check] classifier model exists: {CLASSIFIER_MODEL.exists()}",
        "[fault] anomaly start",
    ]
    if not ANOMALY_MODEL.exists():
        return build_two_stage_failure("; ".join(checks + ["anomaly model failed; pending review"]))
    if not image_path.exists():
        return build_two_stage_failure("; ".join(checks + [f"input image not found: {image_path}"]))

    try:
        anomaly_result, anomaly_conf, anomaly_score, anomaly_msg = predict_anomaly(image_path)
    except Exception as exc:
        return build_two_stage_failure("; ".join(checks + [f"anomaly model failed: {exc}; pending review"]))

    checks.append(f"[fault] anomaly result: {anomaly_result}, confidence={anomaly_conf:.6f}, {anomaly_msg}")
    if anomaly_result == "normal":
        if anomaly_conf < ANOMALY_CONF_THRESHOLD:
            checks.append("[fault-map] low confidence but keep model label")
        return {
            "ok": True,
            "fault_type": "good",
            "fault_name_cn": fault_name_cn("good"),
            "confidence": round(anomaly_conf, 6),
            "anomaly_result": "normal",
            "anomaly_confidence": round(anomaly_conf, 6),
            "anomaly_score": round(anomaly_score, 6),
            "classifier_used": False,
            "classifier_result": "",
            "classifier_confidence": 0.0,
            "simulated": False,
            "anomaly_model_path": str(ANOMALY_MODEL),
            "classifier_model_path": str(CLASSIFIER_MODEL),
            "model_path": str(CLASSIFIER_MODEL),
            "message": "; ".join(checks + ["[fault] classifier skipped because anomaly is normal", "[fault] final fault_type=good"]),
        }

    checks.append("[fault] classifier start")
    if not CLASSIFIER_MODEL.exists():
        return build_two_stage_failure("; ".join(checks + ["classifier model failed: file not found; pending review"]), classifier_used=True)
    try:
        classifier_fault, classifier_conf, classifier_msg = predict_fault(CLASSIFIER_MODEL, image_path)
    except Exception as exc:
        return build_two_stage_failure("; ".join(checks + [f"classifier model failed: {exc}; pending review"]), classifier_used=True)

    classifier_fault = normalize_fault_label(classifier_fault)
    if classifier_conf < CLASSIFIER_CONF_THRESHOLD and classifier_fault != "pending_review":
        checks.append("[fault-map] low confidence but keep model label")
    classifier_fault, corrected = apply_device_constraint(classifier_fault, device)
    final_conf = classifier_conf if classifier_fault != "pending_review" else 0.0
    ok = classifier_fault != "pending_review"
    checks.append(f"[fault] classifier result: {classifier_fault}, confidence={classifier_conf:.6f}, {classifier_msg}")
    if corrected:
        checks.append("[fault] classifier result adjusted by device fault map")
    checks.append(f"[fault] final fault_type={classifier_fault}")
    return {
        "ok": ok,
        "fault_type": classifier_fault,
        "fault_name_cn": fault_name_cn(classifier_fault),
        "confidence": round(float(final_conf), 6),
        "anomaly_result": "abnormal",
        "anomaly_confidence": round(anomaly_conf, 6),
        "anomaly_score": round(anomaly_score, 6),
        "classifier_used": True,
        "classifier_result": classifier_fault,
        "classifier_confidence": round(float(classifier_conf), 6),
        "simulated": not ok,
        "anomaly_model_path": str(ANOMALY_MODEL),
        "classifier_model_path": str(CLASSIFIER_MODEL),
        "model_path": str(CLASSIFIER_MODEL),
        "message": "; ".join(checks),
    }


def build_success(fault_type: str, confidence: float, model_path: Path, message: str, device: str) -> dict[str, Any]:
    raw_fault_type = fault_type
    fault_type, corrected = apply_device_constraint(fault_type, device)
    result: dict[str, Any] = {
        "fault_type": fault_type,
        "fault_name_cn": fault_name_cn(fault_type),
        "confidence": round(float(confidence), 6),
        "simulated": False,
        "model_path": str(model_path),
        "message": f"fault model inference success: {message}",
    }
    if corrected:
        result["corrected"] = True
        result["raw_fault_type"] = raw_fault_type
    return result


def build_failure(error: str, model_path: Path | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "fault_type": "pending_review",
        "fault_name_cn": fault_name_cn("pending_review"),
        "confidence": 0.0,
        "simulated": True,
        "error": error,
        "message": "fault model inference failed, fault status pending review",
    }
    if model_path:
        result["model_path"] = str(model_path)
    return result


def main() -> None:
    args = parse_args()
    if args.model:
        model_path = args.model
        try:
            fault_type, confidence, message = predict_fault(model_path, args.image)
            result = build_success(fault_type, confidence, model_path, message, args.device)
        except Exception as exc:
            result = build_failure(str(exc), model_path)
    else:
        result = predict_fault_two_stage(args.image, args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
