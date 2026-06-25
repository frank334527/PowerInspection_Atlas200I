from __future__ import annotations

import base64
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, url_for
from database import (
    create_work_order_from_defect,
    default_processing_status,
    delete_inspection_record,
    delete_inspection_records,
    get_dashboard_stats,
    init_db,
    list_assets,
    list_inspection_records,
    list_work_orders,
    save_inspection_result,
    update_inspection_record_status,
    VALID_PROCESSING_STATUSES,
)

try:
    import cv2
except Exception:
    cv2 = None


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = WEB_DIR / "static" / "uploads"
RESULT_DIR = WEB_DIR / "static" / "results"
CROP_DIR = RESULT_DIR / "crops"
RECORDS_CSV = ROOT / "results" / "inspection_records.csv"
DETECT_MODEL = ROOT / "模型" / "设备类别" / "train" / "5class_scratch" / "weights" / "best.pt"
OM_DETECT_MODEL = ROOT / "models" / "yolo.om"
BOARD_MODEL_ROOT = Path("/root/PowerInspection_Atlas200I/models")
BOARD_OM_DETECT_MODEL = BOARD_MODEL_ROOT / "yolo.om"
OM_FAULT_ANOMALY_MODEL = ROOT / "models" / "anomaly.om"
OM_FAULT_CLASSIFIER_MODEL = ROOT / "models" / "classifier.om"
BOARD_OM_FAULT_ANOMALY_MODEL = BOARD_MODEL_ROOT / "anomaly.om"
BOARD_OM_FAULT_CLASSIFIER_MODEL = BOARD_MODEL_ROOT / "classifier.om"
FALLBACK_DETECT_MODEL = ROOT / "runs" / "detect" / "insplad_detector_1epoch_test" / "weights" / "best.pt"
PREDICT_DETECTOR = ROOT / "scripts" / "predict_detector.py"
PREDICT_FAULT = ROOT / "scripts" / "predict_fault.py"
REPAIR_ADVICE = ROOT / "scripts" / "repair_advice.py"
QWEN_LORA_PATH = ROOT / "models" / "qwen_repair_lora"
QWEN_BASE_CANDIDATES = [
    ROOT / "models" / "Qwen" / "Qwen2___5-1___5B-Instruct",
    ROOT / "models" / "Qwen2.5-1.5B-Instruct",
    ROOT / "models" / "Qwen2___5-1___5B-Instruct",
]
CONFIG_DIR = ROOT / "configs"
LLM_UNAVAILABLE_MESSAGE = "大模型维修建议暂不可用，当前显示规则知识库建议。"
# Atlas 200I DK deployment policy:
# keep camera capture, YOLO detection, rule repair advice, database writes, and
# frontend display on the main path. Qwen2.5-1.5B LoRA is an optional async PC
# enhancement; use USE_QWEN_REPAIR=0 on-board unless a separate quantized/CANN
# adaptation or smaller model is prepared.
USE_QWEN_REPAIR = os.environ.get("USE_QWEN_REPAIR", "1").strip().lower() in {"1", "true", "yes", "on"}
QWEN_SERVICE_URL = os.environ.get("QWEN_SERVICE_URL", "http://127.0.0.1:8001/generate_repair")
QWEN_SERVICE_TIMEOUT = float(os.environ.get("QWEN_SERVICE_TIMEOUT", "60"))
QWEN_MAX_NEW_TOKENS = int(os.environ.get("QWEN_MAX_NEW_TOKENS", "80"))
QWEN_LOW_CONFIDENCE_THRESHOLD = float(os.environ.get("QWEN_LOW_CONFIDENCE_THRESHOLD", "0.60"))
USE_FAULT_CROP = os.environ.get("USE_FAULT_CROP", "0").strip().lower() in {"1", "true", "yes", "on"}
FAULT_GOOD_CONFIDENCE_THRESHOLD = 0.60
PENDING_FAULT_LABEL = "pending_review"
PENDING_DEVICE_LABEL = "pending_device"
VALID_FAULT_LABELS = {"good", "missing_cap", "rust", "corrosion", "bird_nest", "peeling_paint"}
EXPECTED_YOLO_NAMES = [
    "glass_insulator",
    "lightning_rod_suspension",
    "polymer_insulator_upper_shackle",
    "line_clamp",
    "suspension_plate",
]
UNRELIABLE_YOLO_CLASSES = {
    "tower",
    "damaged-tower",
    "pole",
    "damaged-pole",
    "crossarm",
    "damaged-crossarm",
    "cable",
    "damaged-cable",
    "spacer",
    "damaged-spacer",
    "vibration-damper",
    "damaged-vibration-damper",
    "other",
}
PENDING_DEVICE_INFO = {
    "name_cn": "设备待确认",
    "category": "",
}
PENDING_FAULT_INFO = {
    "name_cn": "待模型确认",
    "risk_level": "中风险",
    "risk_color": "orange",
}

app = Flask(__name__)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(parents=True, exist_ok=True)
init_db()
server_camera = None
qwen_advice_cache: dict[tuple[str, str, str], dict] = {}


def select_yolo_model() -> Path | None:
    if OM_DETECT_MODEL.exists():
        return OM_DETECT_MODEL
    if BOARD_OM_DETECT_MODEL.exists():
        return BOARD_OM_DETECT_MODEL
    if DETECT_MODEL.exists():
        return DETECT_MODEL
    return None


def yolo_model_source(model: Path | None) -> str:
    if model in {OM_DETECT_MODEL, BOARD_OM_DETECT_MODEL}:
        return "models/yolo.om"
    if model == DETECT_MODEL:
        return "模型/设备类别/train/5class_scratch"
    return "missing"


def yolo_model_summary_source(model: Path | None) -> str:
    if model in {OM_DETECT_MODEL, BOARD_OM_DETECT_MODEL}:
        return "models/yolo.om"
    if model == DETECT_MODEL:
        return "模型/设备类别/train/5class_scratch"
    return "missing"


def find_fault_classifier_weight() -> Path | None:
    for path in (OM_FAULT_CLASSIFIER_MODEL, BOARD_OM_FAULT_CLASSIFIER_MODEL):
        if path.exists():
            return path
    path = ROOT / "模型" / "故障" / "models" / "classifier" / "best_model.pth"
    return path if path.exists() else None


def find_fault_anomaly_weight() -> Path | None:
    for path in (OM_FAULT_ANOMALY_MODEL, BOARD_OM_FAULT_ANOMALY_MODEL):
        if path.exists():
            return path
    path = ROOT / "模型" / "故障" / "models" / "anomaly" / "best_model.pth"
    return path if path.exists() else None


def resolve_qwen_base_model() -> str:
    for candidate in QWEN_BASE_CANDIDATES:
        if (candidate / "config.json").exists():
            return str(candidate)
    return "Qwen/Qwen2.5-1.5B-Instruct"


def inspect_yolo_names(model_path: Path | None) -> tuple[list[str], int, bool]:
    if not model_path or not model_path.exists():
        return [], 0, False
    if model_path.suffix.lower() == ".om":
        return EXPECTED_YOLO_NAMES.copy(), len(EXPECTED_YOLO_NAMES), True
    try:
        from ultralytics import YOLO

        names = getattr(YOLO(str(model_path)), "names", {}) or {}
        names_list = [str(names[index]) for index in sorted(names)] if isinstance(names, dict) else [str(item) for item in names]
        matched = [name for name in names_list if name in EXPECTED_YOLO_NAMES]
        compatible = names_list == EXPECTED_YOLO_NAMES
        return names_list, len(matched), compatible
    except Exception as exc:
        print(f"[model-warning] failed to inspect device detector names: {exc}", flush=True)
        return [], 0, False


def print_model_summary() -> None:
    active_yolo = select_yolo_model()
    fault_weight = find_fault_classifier_weight()
    anomaly_weight = find_fault_anomaly_weight()
    print(f"[model-check] active YOLO path: {active_yolo or DETECT_MODEL}", flush=True)
    print(f"[model-check] device detector active exists: {bool(active_yolo and active_yolo.exists())}", flush=True)
    print(f"[model-check] device detector active source: {yolo_model_summary_source(active_yolo)}", flush=True)
    names_list, matched_count, compatible = inspect_yolo_names(active_yolo)
    print(f"[model-check] active YOLO names: {names_list}", flush=True)
    print(f"[model-check] matched device labels: {matched_count}", flush=True)
    print(f"[model-check] yolo compatible: {compatible}", flush=True)
    legacy_names = [name for name in names_list if normalize_label_key(name) in UNRELIABLE_YOLO_CLASSES]
    if legacy_names:
        print(f"[model-warning] active YOLO contains unreliable legacy classes: {legacy_names}", flush=True)
    if active_yolo is None:
        print(f"[model-error] Required 5-class YOLO detector missing: {DETECT_MODEL}", flush=True)
    print(f"[model-check] fault classifier script: {PREDICT_FAULT}", flush=True)
    print(f"[model-check] fault anomaly weight: {anomaly_weight or 'None'}", flush=True)
    print(f"[model-check] fault classifier weight: {fault_weight or 'None'}", flush=True)
    if anomaly_weight is None or fault_weight is None:
        print("[model-warning] Fault anomaly/classifier weight missing; fault status may fall back to pending review.", flush=True)
    print(f"[model-check] qwen service url: {QWEN_SERVICE_URL}", flush=True)
    print(f"[model-check] qwen service timeout: {QWEN_SERVICE_TIMEOUT}", flush=True)
    print(f"[model-check] qwen max new tokens: {QWEN_MAX_NEW_TOKENS}", flush=True)
    print(f"[model-check] qwen base model: {resolve_qwen_base_model()}", flush=True)
    print(f"[model-check] qwen lora adapter: {QWEN_LORA_PATH}", flush=True)
    print(f"[model-check] USE_QWEN_REPAIR: {int(USE_QWEN_REPAIR)}", flush=True)
    print(f"[model-check] USE_FAULT_CROP: {int(USE_FAULT_CROP)}", flush=True)


def load_json_config(filename: str) -> dict:
    path = CONFIG_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def load_device_types() -> dict:
    return load_json_config("device_types.json")


def load_fault_types() -> dict:
    return load_json_config("fault_types.json")


def load_device_fault_map() -> dict:
    return load_json_config("device_fault_map.json")


def build_label_aliases(config: dict) -> dict[str, str]:
    aliases = {}
    for raw_label, item in config.items():
        aliases[normalize_label(raw_label)] = raw_label
        aliases[raw_label] = raw_label
        for alias in item.get("aliases", []):
            aliases[normalize_label(alias)] = raw_label
            aliases[alias] = raw_label
    return aliases


def normalize_label(label: str | None) -> str:
    return (label or "").strip().lower().replace("_", "-")


def normalize_label_key(label: str | None) -> str:
    return (label or "").strip().lower().replace(" ", "-").replace("_", "-")


def normalize_device_label(label: str | None) -> str | None:
    key = normalize_label(label)
    aliases = build_label_aliases(load_device_types())
    return aliases.get(key) or aliases.get(key.replace("-", "_"))


def map_yolo_class_to_device_label(raw_class: str) -> tuple[str, str, str]:
    key = normalize_label_key(raw_class)
    yolo_aliases = {
        "glass-insulator": "glass_insulator",
        "lightning-rod-suspension": "lightning_suspension_fitting",
        "polymer-insulator-upper-shackle": "polymer_insulator_upper_ring",
        "line-clamp": "clamp",
        "suspension-plate": "suspension_yoke_plate",
    }
    if key in UNRELIABLE_YOLO_CLASSES:
        return PENDING_DEVICE_LABEL, "conservative_pending", "active YOLO class is not reliable for the 5-device taxonomy"
    if key in yolo_aliases:
        return yolo_aliases[key], "5class_yolo", "5-class YOLO class maps to the internal raw_label taxonomy"
    normalized = normalize_device_label(raw_class)
    if normalized:
        return normalized, "config_alias", "matched configs/device_types.json aliases"
    return PENDING_DEVICE_LABEL, "unmapped", "no trusted mapping; pending manual device confirmation"


def map_yolo_device_label(label: str | None) -> dict:
    raw_label, mapped_by, note = map_yolo_class_to_device_label(label or "")
    return {
        "raw_label": raw_label,
        "bbox_reliable": mapped_by != "unmapped" and raw_label != PENDING_DEVICE_LABEL,
        "mapped_by": mapped_by,
        "note": note,
    }


def normalize_fault_label(label: str | None) -> str | None:
    key = normalize_label(label)
    hard_aliases = {
        "正常": "good",
        "normal": "good",
        "good": "good",
        "锈蚀": "rust",
        "生锈": "rust",
        "rust": "rust",
        "rusty": "rust",
        "corrosion": "corrosion",
        "corrosao": "corrosion",
        "corrosão": "corrosion",
        "腐蚀": "corrosion",
        "missing-cap": "missing_cap",
        "missing-cap": "missing_cap",
        "missing_cap": "missing_cap",
        "cap-missing": "missing_cap",
        "cap_missing": "missing_cap",
        "缺帽": "missing_cap",
        "peeling-paint": "peeling_paint",
        "peeling_paint": "peeling_paint",
        "掉漆": "peeling_paint",
        "bird-nest": "bird_nest",
        "bird_nest": "bird_nest",
        "nest": "bird_nest",
        "鸟巢": "bird_nest",
        "pending-review": PENDING_FAULT_LABEL,
        "pending_review": PENDING_FAULT_LABEL,
        "unknown": PENDING_FAULT_LABEL,
        "unconfirmed": PENDING_FAULT_LABEL,
    }
    if key in hard_aliases:
        return hard_aliases[key]
    if key.replace("-", "_") in hard_aliases:
        return hard_aliases[key.replace("-", "_")]
    aliases = build_label_aliases(load_fault_types())
    return aliases.get(key) or aliases.get(key.replace("-", "_"))


def extract_known_label(output: str, aliases: dict[str, str]) -> str | None:
    normalized_output = output.lower()
    for old_label, new_label in aliases.items():
        if old_label in normalized_output:
            return new_label
    return None


def random_device_label() -> str:
    return random.choice(list(load_device_types().keys()))


def random_fault_for_device(device_raw_label: str) -> str:
    allowed_faults = load_device_fault_map().get(device_raw_label, ["good"])
    if "good" in allowed_faults:
        weights = [0.55 if fault == "good" else 0.45 / max(len(allowed_faults) - 1, 1) for fault in allowed_faults]
        return random.choices(allowed_faults, weights=weights, k=1)[0]
    return random.choice(allowed_faults)


def enforce_allowed_fault(device_raw_label: str, fault_raw_label: str | None, confidence: float | None = None) -> str:
    if confidence is not None and confidence > 0 and confidence < FAULT_GOOD_CONFIDENCE_THRESHOLD and fault_raw_label in VALID_FAULT_LABELS:
        print("[fault-map] low confidence but keep model label", flush=True)
    if device_raw_label in {PENDING_DEVICE_LABEL, "unknown", "unknown_device"}:
        print(f"[fault-map] device_raw_label={device_raw_label}", flush=True)
        print(f"[fault-map] model_fault_before_enforce={fault_raw_label}", flush=True)
        print("[fault-map] allowed_faults=[]", flush=True)
        if fault_raw_label in VALID_FAULT_LABELS:
            print(f"[fault-map] final_fault_after_enforce={fault_raw_label}", flush=True)
            return fault_raw_label
        print(f"[fault-map] final_fault_after_enforce={PENDING_FAULT_LABEL}", flush=True)
        return PENDING_FAULT_LABEL
    allowed_faults = load_device_fault_map().get(device_raw_label, ["good"])
    print(f"[fault-map] device_raw_label={device_raw_label}", flush=True)
    print(f"[fault-map] model_fault_before_enforce={fault_raw_label}", flush=True)
    print(f"[fault-map] allowed_faults={allowed_faults}", flush=True)
    if not fault_raw_label:
        print(f"[fault-map] final_fault_after_enforce={PENDING_FAULT_LABEL}", flush=True)
        return PENDING_FAULT_LABEL
    if fault_raw_label == PENDING_FAULT_LABEL:
        print(f"[fault-map] final_fault_after_enforce={PENDING_FAULT_LABEL}", flush=True)
        return PENDING_FAULT_LABEL
    if fault_raw_label in VALID_FAULT_LABELS:
        print(f"[fault-map] final_fault_after_enforce={fault_raw_label}", flush=True)
        return fault_raw_label
    print(f"[fault-map] final_fault_after_enforce={PENDING_FAULT_LABEL}", flush=True)
    return PENDING_FAULT_LABEL


def enrich_labels(device_raw_label: str, fault_raw_label: str) -> dict:
    device_types = load_device_types()
    fault_types = load_fault_types()
    device = PENDING_DEVICE_INFO if device_raw_label in {PENDING_DEVICE_LABEL, "unknown", "unknown_device"} else device_types.get(device_raw_label, PENDING_DEVICE_INFO)
    fault = PENDING_FAULT_INFO if fault_raw_label == PENDING_FAULT_LABEL else fault_types.get(fault_raw_label, PENDING_FAULT_INFO)
    return {
        "device_raw_label": device_raw_label,
        "device_name_cn": device.get("name_cn", device_raw_label),
        "device_category": device.get("category", ""),
        "fault_raw_label": fault_raw_label,
        "fault_name_cn": fault.get("name_cn", fault_raw_label),
        "risk_level": fault.get("risk_level", "未知"),
        "risk_color": fault.get("risk_color", ""),
    }


def get_server_camera():
    global server_camera
    if cv2 is None:
        return None, "OpenCV is not available on the server."
    if server_camera is not None and server_camera.isOpened():
        return server_camera, ""
    for index in (0, 1):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            server_camera = cap
            return server_camera, ""
        cap.release()
    return None, "Cannot open /dev/video0 or /dev/video1 on the server."


def read_v4l2_camera_frame() -> tuple[bool, bytes | str]:
    for device in ("/dev/video0", "/dev/video1"):
        if not Path(device).exists():
            continue
        with tempfile.NamedTemporaryFile(prefix="power_inspection_camera_", suffix=".jpg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cmd = [
                "v4l2-ctl",
                "-d",
                device,
                "--set-fmt-video=width=640,height=480,pixelformat=MJPG",
                "--stream-mmap",
                "--stream-count=1",
                f"--stream-to={tmp_path}",
            ]
            ok, output = run_command(cmd, timeout=10)
            if ok and tmp_path.exists() and tmp_path.stat().st_size > 0:
                data = tmp_path.read_bytes()
                if data.startswith(b"\xff\xd8"):
                    return True, data
                return False, f"{device} capture did not produce JPEG data."
            print(f"[camera-warning] v4l2 capture failed on {device}: {output[-500:]}", flush=True)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
    return False, "Cannot capture JPEG from /dev/video0 or /dev/video1 with v4l2-ctl."


def run_command(cmd: list[str], timeout: int = 120) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return proc.returncode == 0, proc.stdout
    except Exception as exc:
        return False, str(exc)


def latest_prediction_image(run_name: str, original_path: Path) -> Path | None:
    run_dir = ROOT / "runs" / "predict" / run_name
    if not run_dir.exists():
        return None
    candidates = sorted(
        [p for p in run_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if candidate.name == original_path.name:
            return candidate
    return candidates[0] if candidates else None


def parse_detector_json(output: str) -> dict | None:
    try:
        return json.loads(output)
    except Exception:
        start = output.find("{")
        end = output.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            return json.loads(output[start : end + 1])
        except Exception:
            return None


def select_detection(detections: list[dict]) -> dict | None:
    valid = [item for item in detections if item.get("confidence") is not None and item.get("bbox")]
    if not valid:
        return None
    return max(valid, key=lambda item: (float(item.get("confidence") or 0.0), float(item.get("area") or 0.0)))


def crop_detection_image(image_path: Path, bbox: list, record_id: str) -> Path | None:
    if not bbox or len(bbox) != 4:
        return None
    try:
        from PIL import Image

        with Image.open(image_path).convert("RGB") as image:
            width, height = image.size
            x1, y1, x2, y2 = [float(value) for value in bbox]
            pad_x = max(2, int((x2 - x1) * 0.08))
            pad_y = max(2, int((y2 - y1) * 0.08))
            left = max(0, int(x1) - pad_x)
            top = max(0, int(y1) - pad_y)
            right = min(width, int(x2) + pad_x)
            bottom = min(height, int(y2) + pad_y)
            if right <= left or bottom <= top:
                return None
            crop = image.crop((left, top, right, bottom))
            crop_path = CROP_DIR / f"{record_id}_crop.jpg"
            crop.save(crop_path, quality=95)
            return crop_path
    except Exception as exc:
        print(f"[fault] crop failed: {exc}", flush=True)
        return None


def parse_json_object(output: str) -> dict | None:
    try:
        return json.loads(output)
    except Exception:
        start = output.find("{")
        end = output.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(output[start : end + 1])
            except Exception:
                return None
        return None


def detect_equipment(image_path: Path, record_id: str) -> dict:
    model = select_yolo_model()
    print(f"[model-check] YOLO active path: {model or 'None'}", flush=True)
    print(f"[model-check] YOLO active exists: {bool(model and model.exists())}", flush=True)
    print(f"[model-check] YOLO source: {yolo_model_source(model)}", flush=True)
    print(f"[yolo] active model: {model or 'None'}", flush=True)
    if model and model.exists() and PREDICT_DETECTOR.exists():
        run_name = f"web_detect_{record_id}"
        ok, output = run_command(
            [
                sys.executable,
                str(PREDICT_DETECTOR),
                "--model",
                str(model),
                "--source",
                str(image_path),
                "--device",
                "0",
                "--name",
                run_name,
                "--json",
            ],
            timeout=180,
        )
        data = parse_detector_json(output) if ok else None
        detections = data.get("detections", []) if isinstance(data, dict) else []
        print(f"[yolo] raw detections: {json.dumps(detections, ensure_ascii=False)}", flush=True)
        selected = select_detection(detections)
        if selected:
            selected_class = str(selected.get("class_name") or "")
            selected_confidence = float(selected.get("confidence") or 0.0)
            selected_bbox = selected.get("bbox") or []
            mapped_device = map_yolo_device_label(selected_class)
            device_raw_label = mapped_device["raw_label"]
            bbox_reliable = bool(mapped_device["bbox_reliable"])
            mapped_device_info = load_device_types().get(device_raw_label, PENDING_DEVICE_INFO)
            print(f"[yolo] selected class: {selected_class}", flush=True)
            print(f"[yolo] selected confidence: {selected_confidence:.6f}", flush=True)
            print(f"[yolo] confidence: {selected_confidence:.6f}", flush=True)
            print(f"[yolo] selected bbox: {selected_bbox}", flush=True)
            print(f"[yolo-map] raw_class={selected_class}", flush=True)
            print(f"[yolo-map] mapped_device={device_raw_label}", flush=True)
            print(f"[yolo-map] mapped_by={mapped_device['mapped_by']}", flush=True)
            print(f"[yolo-map] note={mapped_device['note']}", flush=True)
            print(f"[yolo-map] mapped_device_name_cn={mapped_device_info.get('name_cn', device_raw_label)}", flush=True)
            print(f"[yolo] app device_raw_label: {device_raw_label}", flush=True)
            print(f"[yolo] device label mapped_by: {mapped_device['mapped_by']}, bbox_reliable={bbox_reliable}", flush=True)
        else:
            selected_confidence = 0.0
            selected_bbox = []
            device_raw_label = PENDING_DEVICE_LABEL
            bbox_reliable = False
            print("[model-warning] Detector JSON empty or invalid; falling back to stdout label parsing.", flush=True)

        pred_image = Path(data["result_image"]) if isinstance(data, dict) and data.get("result_image") else (latest_prediction_image(run_name, image_path) if ok else None)
        if pred_image and pred_image.exists():
            result_image = RESULT_DIR / f"{record_id}_detected{pred_image.suffix.lower()}"
            shutil.copy2(pred_image, result_image)
            return {
                "simulated": False,
                "device_raw_label": device_raw_label,
                "confidence": selected_confidence,
                "bbox": selected_bbox,
                "bbox_reliable": bbox_reliable,
                "yolo_class_name": selected_class if selected else "",
                "result_image": result_image.name,
                "message": output[-1000:],
            }
        return {
            "simulated": True,
            "device_raw_label": device_raw_label,
            "confidence": selected_confidence,
            "bbox": selected_bbox,
            "bbox_reliable": bbox_reliable,
            "yolo_class_name": selected_class if selected else "",
            "result_image": image_path.name,
            "message": output[-1000:],
        }

    device_raw_label = PENDING_DEVICE_LABEL
    if not DETECT_MODEL.exists():
        message = f"Required 5-class YOLO detector missing: {DETECT_MODEL}"
        print(f"[model-error] {message}", flush=True)
    else:
        message = "scripts/predict_detector.py not found; device stays pending_device."
        print(f"[model-error] {message}", flush=True)
    return {
        "simulated": True,
        "device_raw_label": device_raw_label,
        "confidence": 0.0,
        "bbox": [],
        "bbox_reliable": False,
        "yolo_class_name": "",
        "result_image": image_path.name,
        "message": message,
    }


def classify_fault(image_path: Path, device_raw_label: str) -> dict:
    if PREDICT_FAULT.exists():
        expected_anomaly_weight = find_fault_anomaly_weight()
        expected_fault_weight = find_fault_classifier_weight()
        print(f"[fault-model-check] anomaly model path: {expected_anomaly_weight or ROOT / '模型' / '故障' / 'models' / 'anomaly' / 'best_model.pth'}", flush=True)
        print(f"[fault-model-check] anomaly model exists: {bool(expected_anomaly_weight and expected_anomaly_weight.exists())}", flush=True)
        print(f"[fault-model-check] classifier model path: {expected_fault_weight or ROOT / '模型' / '故障' / 'models' / 'classifier' / 'best_model.pth'}", flush=True)
        print(f"[fault-model-check] classifier model exists: {bool(expected_fault_weight and expected_fault_weight.exists())}", flush=True)
        print(f"[model-check] fault classifier expected weight: {expected_fault_weight or 'None'}", flush=True)
        ok, output = run_command(
            [
                sys.executable,
                str(PREDICT_FAULT),
                "--image",
                str(image_path),
                "--device",
                device_raw_label,
                "--json",
            ],
            timeout=120,
        )
        if ok:
            try:
                data = parse_json_object(output)
                if not isinstance(data, dict):
                    raise ValueError("fault classifier did not return JSON")
                confidence = float(data.get("confidence", 0.0))
                normalized_fault = normalize_fault_label(data.get("fault_type"))
                fault_raw_label = enforce_allowed_fault(device_raw_label, normalized_fault, confidence)
                detail_message = (
                    f"{data.get('message', output[-1000:])}; "
                    f"anomaly_result={data.get('anomaly_result', '')}; "
                    f"anomaly_confidence={data.get('anomaly_confidence', 0.0)}; "
                    f"classifier_used={data.get('classifier_used', False)}; "
                    f"classifier_result={data.get('classifier_result', '')}; "
                    f"classifier_confidence={data.get('classifier_confidence', 0.0)}"
                )
                print(f"[fault] final fault_type={fault_raw_label}; {detail_message}", flush=True)
                return {
                    "fault_raw_label": fault_raw_label,
                    "confidence": confidence,
                    "message": detail_message[-1500:],
                    "simulated": bool(data.get("simulated", False)),
                    "model_path": data.get("model_path", ""),
                    "anomaly_model_path": data.get("anomaly_model_path", ""),
                    "classifier_model_path": data.get("classifier_model_path", ""),
                    "anomaly_result": data.get("anomaly_result", ""),
                    "anomaly_confidence": float(data.get("anomaly_confidence", 0.0) or 0.0),
                    "classifier_result": data.get("classifier_result", ""),
                    "classifier_confidence": float(data.get("classifier_confidence", 0.0) or 0.0),
                }
            except Exception:
                fault_raw_label = enforce_allowed_fault(device_raw_label, extract_known_label(output, build_label_aliases(load_fault_types())))
                return {
                    "fault_raw_label": fault_raw_label,
                    "confidence": 0.0,
                    "message": output[-1000:],
                    "simulated": True,
                    "model_path": str(expected_fault_weight or ""),
                    "anomaly_confidence": 0.0,
                    "classifier_confidence": 0.0,
                }

    print("[model-warning] Fault classifier script or weight not available; using pending review fallback.", flush=True)
    return {
        "fault_raw_label": PENDING_FAULT_LABEL,
        "confidence": 0.0,
        "message": "scripts/predict_fault.py not found; fault status pending review.",
        "simulated": True,
        "anomaly_confidence": 0.0,
        "classifier_confidence": 0.0,
    }


def get_repair_advice(
    device_type: str,
    fault_type: str,
    risk_level: str,
    line_name: str,
    tower_no: str,
    image_source: str,
) -> dict:
    if REPAIR_ADVICE.exists():
        ok, output = run_command(
            [
                sys.executable,
                str(REPAIR_ADVICE),
                "--device",
                device_type,
                "--fault",
                fault_type,
                "--risk",
                risk_level,
                "--line_name",
                line_name,
                "--tower_no",
                tower_no,
                "--image_source",
                image_source,
                "--json",
            ],
            timeout=30,
        )
        if ok:
            try:
                return json.loads(output)
            except Exception:
                pass
    return {
        "device_raw_label": device_type,
        "fault_raw_label": fault_type,
        "risk_level": risk_level or "未知",
        "action_priority": "人工确认",
        "advice": "建议人工复核",
        "advice_summary": "建议人工复核",
        "cause_analysis": "未命中维修知识库，建议人工复核。",
        "impact_analysis": "影响范围无法自动判断，建议人工复核。",
        "inspection_steps": ["复核设备类型和故障状态"],
        "repair_actions": ["提交人工复核"],
        "safety_notes": ["未知风险按保守原则处理"],
        "tools_required": ["巡检终端"],
        "suggested_deadline": "建议人工复核",
        "work_order_priority": "人工确认",
        "generated_report": "当前设备或故障未命中维修知识库，建议结合巡检位置和图像来源人工复核后再制定处理方案。",
    }


def get_llm_repair_advice(result: dict) -> dict:
    start = time.perf_counter()
    cache_key = (
        str(result.get("device_raw_label") or result.get("device_name_cn") or result.get("device_type") or "未知设备"),
        str(result.get("fault_raw_label") or result.get("fault_name_cn") or result.get("fault_type") or "未知故障"),
        str(result.get("risk_level") or "未知"),
    )
    if cache_key in qwen_advice_cache:
        cached = dict(qwen_advice_cache[cache_key])
        cached["qwen_cached"] = True
        return cached

    confidence_text = str(result.get("confidence") or "")
    confidence_note = ""
    try:
        confidence_candidates = [
            confidence_text,
            result.get("classifier_confidence"),
            result.get("anomaly_confidence"),
            result.get("device_confidence"),
        ]
        confidence_value = next(
            float(value)
            for value in confidence_candidates
            if str(value or "").strip() not in {"", "-"}
        )
        if 0 < confidence_value < QWEN_LOW_CONFIDENCE_THRESHOLD:
            confidence_note = "模型置信度较低，建议人工复核检测结果后再执行维修。"
    except (StopIteration, TypeError, ValueError):
        pass
    payload = {
        "device_name": result.get("device_name_cn") or result.get("device_type") or "未知设备",
        "fault_name": result.get("fault_name_cn") or result.get("fault_type") or "未知故障",
        "risk_level": result.get("risk_level") or "未知",
        "confidence": confidence_text,
        "processing_status": result.get("processing_status") or "待处理",
        "confidence_note": confidence_note,
        "max_new_tokens": QWEN_MAX_NEW_TOKENS,
    }
    request_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_obj = urllib.request.Request(
        QWEN_SERVICE_URL,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request_obj, timeout=QWEN_SERVICE_TIMEOUT) as response:
            output = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[qwen] service request failed: {exc}", flush=True)
        print(f"[qwen] service request cost: {time.perf_counter() - start:.2f}s", flush=True)
        return {
            "llm_available": False,
            "llm_advice": LLM_UNAVAILABLE_MESSAGE,
            "llm_model": "",
            "qwen_status": "timeout_or_failed",
        }
    print(f"[qwen] service request cost: {time.perf_counter() - start:.2f}s", flush=True)

    try:
        data = json.loads(output)
    except Exception:
        start = output.find("{")
        end = output.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {
                "llm_available": False,
                "llm_advice": LLM_UNAVAILABLE_MESSAGE,
                "llm_model": "",
                "qwen_status": "parse_failed",
            }
        try:
            data = json.loads(output[start : end + 1])
        except Exception:
            return {
                "llm_available": False,
                "llm_advice": LLM_UNAVAILABLE_MESSAGE,
                "llm_model": "",
                "qwen_status": "parse_failed",
            }

    if not isinstance(data, dict):
        return {
            "llm_available": False,
            "llm_advice": LLM_UNAVAILABLE_MESSAGE,
            "llm_model": "",
            "qwen_status": "parse_failed",
        }

    advice = str(data.get("llm_advice") or "").strip()
    if data.get("ok") is False or data.get("error") or not advice:
        return {
            "llm_available": False,
            "llm_advice": LLM_UNAVAILABLE_MESSAGE,
            "llm_model": data.get("llm_model", data.get("model", "")),
            "qwen_status": data.get("qwen_status", "failed"),
            "qwen_device": data.get("device", ""),
            "qwen_generation_cost": data.get("generation_cost", 0.0),
        }
    result_data = {
        "llm_available": True,
        "llm_advice": advice,
        "llm_model": data.get("llm_model", data.get("model", "Qwen2.5-1.5B-Instruct-LoRA")),
        "qwen_status": data.get("qwen_status", "ready"),
        "qwen_cached": False,
        "qwen_device": data.get("device", ""),
        "qwen_load_cost": data.get("load_cost", 0.0),
        "qwen_generation_cost": data.get("generation_cost", 0.0),
    }
    qwen_advice_cache[cache_key] = dict(result_data)
    return result_data


def ensure_records_csv_schema(fieldnames: list[str]) -> list[str]:
    if not RECORDS_CSV.exists():
        return fieldnames
    with RECORDS_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        current_fields = reader.fieldnames or []
        merged_fields = current_fields + [field for field in fieldnames if field not in current_fields]
        if merged_fields == current_fields:
            return current_fields
        rows = list(reader)

    backup_path = RECORDS_CSV.with_suffix(".csv.bak")
    if not backup_path.exists():
        shutil.copy2(RECORDS_CSV, backup_path)

    with RECORDS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=merged_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in merged_fields})
    return merged_fields


def csv_value(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def append_record(record: dict) -> dict:
    fieldnames = [
        "time",
        "image",
        "result_image",
        "asset_id",
        "line_name",
        "tower_no",
        "image_source",
        "device_raw_label",
        "device_name_cn",
        "device_category",
        "fault_raw_label",
        "fault_name_cn",
        "confidence",
        "risk_level",
        "risk_color",
        "review_status",
        "processing_status",
        "advice",
        "action_priority",
        "advice_summary",
        "cause_analysis",
        "impact_analysis",
        "inspection_steps",
        "repair_actions",
        "safety_notes",
        "tools_required",
        "suggested_deadline",
        "work_order_priority",
        "generated_report",
        "simulated",
    ]
    saved = save_inspection_result(record)
    record["asset_id"] = saved["asset_id"]
    try:
        fieldnames = ensure_records_csv_schema(fieldnames)
        exists = RECORDS_CSV.exists()
        with RECORDS_CSV.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow({key: csv_value(record.get(key, "")) for key in fieldnames})
    except Exception as exc:
        print(f"[database-error] CSV append failed: {exc}", flush=True)
        raise
    return saved


def process_image(image_path: Path, record_id: str, image_source: str = "上传图片") -> dict:
    total_start = time.perf_counter()
    print(f"[detect] request accepted: {record_id}", flush=True)
    stage_start = time.perf_counter()
    print("[detect] YOLO detector start", flush=True)
    detection = detect_equipment(image_path, record_id)
    print(f"[detect] detector cost: {time.perf_counter() - stage_start:.2f}s", flush=True)
    print(f"[detect] result image saved: {detection.get('result_image')}", flush=True)
    device_raw_label = detection["device_raw_label"]
    if USE_FAULT_CROP and detection.get("bbox_reliable"):
        crop_path = crop_detection_image(image_path, detection.get("bbox", []), record_id)
    else:
        crop_path = None
        if detection.get("bbox") and not USE_FAULT_CROP:
            print("[fault] USE_FAULT_CROP=0, using full image for fault model", flush=True)
        elif detection.get("bbox"):
            print("[fault] unsupported yolo bbox, using full image for fault model", flush=True)
    fault_input_path = crop_path or image_path
    if crop_path:
        print("[fault] input image for anomaly/classifier: crop", flush=True)
        print(f"[fault] crop path: {crop_path}", flush=True)
    else:
        print("[fault] crop unavailable, using full image", flush=True)
        print("[fault] input image for anomaly/classifier: full", flush=True)
    stage_start = time.perf_counter()
    print("[detect] fault classifier start", flush=True)
    fault = classify_fault(fault_input_path, device_raw_label)
    print(f"[detect] fault classifier cost: {time.perf_counter() - stage_start:.2f}s", flush=True)
    fault_raw_label = enforce_allowed_fault(device_raw_label, fault["fault_raw_label"], float(fault.get("confidence") or 0.0))
    label_info = enrich_labels(device_raw_label, fault_raw_label)
    detect_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line_name = "示范线路"
    tower_no = f"T{random.randint(1, 99):03d}"
    stage_start = time.perf_counter()
    print("[detect] rule repair advice start", flush=True)
    repair = get_repair_advice(
        device_raw_label,
        fault_raw_label,
        label_info["risk_level"],
        line_name,
        tower_no,
        image_source,
    )
    print(f"[detect] rule repair advice cost: {time.perf_counter() - stage_start:.2f}s", flush=True)

    result_image_name = detection["result_image"]
    if result_image_name == image_path.name:
        copied = RESULT_DIR / image_path.name
        if not copied.exists():
            shutil.copy2(image_path, copied)

    device_confidence = float(detection.get("confidence") or 0.0)
    anomaly_confidence = float(fault.get("anomaly_confidence") or 0.0)
    classifier_confidence = float(fault.get("classifier_confidence") or 0.0)
    if fault_raw_label == "good":
        confidence = anomaly_confidence
    elif fault_raw_label in {"missing_cap", "rust", "corrosion", "bird_nest", "peeling_paint"}:
        confidence = classifier_confidence
    else:
        confidence = 0.0
    display_confidence = f"{confidence:.3f}" if fault_raw_label != PENDING_FAULT_LABEL and confidence > 0 else "-"
    processing_status = default_processing_status(label_info["risk_level"])
    result = {
        "time": detect_time,
        "original_url": url_for("static", filename=f"uploads/{image_path.name}"),
        "result_url": url_for("static", filename=f"results/{result_image_name}"),
        "line_name": line_name,
        "tower_no": tower_no,
        "image_source": image_source,
        "device_raw_label": label_info["device_raw_label"],
        "device_name_cn": label_info["device_name_cn"],
        "device_category": label_info["device_category"],
        "yolo_class_name": detection.get("yolo_class_name", ""),
        "fault_raw_label": label_info["fault_raw_label"],
        "fault_name_cn": label_info["fault_name_cn"],
        "device_type": label_info["device_name_cn"],
        "fault_type": label_info["fault_name_cn"],
        "confidence": display_confidence,
        "device_confidence": f"{device_confidence:.3f}",
        "anomaly_confidence": f"{anomaly_confidence:.3f}",
        "classifier_confidence": f"{classifier_confidence:.3f}",
        "fault_input_type": "crop" if crop_path else "full",
        "fault_crop_path": str(crop_path or ""),
        "risk_level": label_info["risk_level"],
        "risk_color": label_info["risk_color"],
        "review_status": "待复核",
        "processing_status": processing_status,
        "advice": repair.get("advice_summary", repair.get("advice", "建议人工复核")),
        "action_priority": repair.get("action_priority", "人工确认"),
        "advice_summary": repair.get("advice_summary", "建议人工复核"),
        "cause_analysis": repair.get("cause_analysis", "建议人工复核"),
        "impact_analysis": repair.get("impact_analysis", "建议人工复核"),
        "inspection_steps": repair.get("inspection_steps", []),
        "repair_actions": repair.get("repair_actions", []),
        "safety_notes": repair.get("safety_notes", []),
        "tools_required": repair.get("tools_required", []),
        "suggested_deadline": repair.get("suggested_deadline", ""),
        "work_order_priority": repair.get("work_order_priority", ""),
        "generated_report": repair.get("generated_report", ""),
        "environment": {},
        "simulated": detection["simulated"] or fault["simulated"],
        "message": "; ".join([detection.get("message", ""), fault.get("message", "")]).strip("; "),
        "detector_model_path": str(select_yolo_model() or ""),
        "fault_model_path": fault.get("model_path", ""),
    }
    result.update(
        {
            "llm_available": False,
            "llm_advice": LLM_UNAVAILABLE_MESSAGE,
            "llm_model": "",
            "advice_source": "规则知识库兜底",
            "qwen_available": USE_QWEN_REPAIR,
            "qwen_status": "pending" if USE_QWEN_REPAIR else "disabled",
        }
    )
    print("[detect] qwen advice skipped in main path; async endpoint handles optional Qwen", flush=True)
    print("[detect] qwen advice cost: 0.00s", flush=True)
    stage_start = time.perf_counter()
    print("[detect] database write start", flush=True)
    record_payload = {
        "time": detect_time,
        "image": image_path.name,
        "result_image": result_image_name,
        "line_name": result["line_name"],
        "tower_no": result["tower_no"],
        "image_source": result["image_source"],
        "device_raw_label": result["device_raw_label"],
        "device_name_cn": result["device_name_cn"],
        "device_category": result["device_category"],
        "fault_raw_label": result["fault_raw_label"],
        "fault_name_cn": result["fault_name_cn"],
        "confidence": result["confidence"],
        "risk_level": result["risk_level"],
        "risk_color": result["risk_color"],
        "review_status": result["review_status"],
        "processing_status": result["processing_status"],
        "advice": result["advice"],
        "action_priority": result["action_priority"],
        "advice_summary": result["advice_summary"],
        "cause_analysis": result["cause_analysis"],
        "impact_analysis": result["impact_analysis"],
        "inspection_steps": result["inspection_steps"],
        "repair_actions": result["repair_actions"],
        "safety_notes": result["safety_notes"],
        "tools_required": result["tools_required"],
        "suggested_deadline": result["suggested_deadline"],
        "work_order_priority": result["work_order_priority"],
        "generated_report": result["generated_report"],
        "simulated": result["simulated"],
    }
    try:
        saved = append_record(record_payload)
        result["db_saved"] = True
        result["db_error"] = ""
        result["asset_id"] = saved["asset_id"]
        result["inspection_record_id"] = saved["inspection_record_id"]
        result["defect_id"] = saved["defect_id"]
    except Exception as exc:
        db_error = str(exc)
        print(f"[database-error] record save failed: {db_error}", flush=True)
        result["db_saved"] = False
        result["db_error"] = db_error
        result["asset_id"] = None
        result["inspection_record_id"] = None
        result["defect_id"] = None
    print(f"[detect] database write cost: {time.perf_counter() - stage_start:.2f}s", flush=True)
    print(
        f"[detect] final device_raw_label={device_raw_label}, fault_raw_label={fault_raw_label}, "
        f"confidence={result.get('confidence')}, device_confidence={result.get('device_confidence')}, "
        f"anomaly_confidence={result.get('anomaly_confidence')}, classifier_confidence={result.get('classifier_confidence')}, "
        f"advice_source={result.get('advice_source')}",
        flush=True,
    )
    print(f"[detect] total cost: {time.perf_counter() - total_start:.2f}s", flush=True)
    return result


def record_to_api(record: dict) -> dict:
    item = dict(record)
    if str(item.get("device_raw_label") or item.get("device_type") or "").lower() in {"unknown", "unknown_device", "pending_device"}:
        item["device_raw_label"] = PENDING_DEVICE_LABEL
        item["device_name_cn"] = "设备待确认"
        item["device_type"] = "设备待确认"
    if str(item.get("fault_raw_label") or item.get("fault_type") or "").lower() in {"unknown", "unconfirmed", "pending_review"}:
        item["fault_raw_label"] = PENDING_FAULT_LABEL
        item["fault_name_cn"] = "待模型确认"
        item["fault_type"] = "待模型确认"
    if item.get("confidence") in (0, 0.0, "0", "0.0", "0.000", "", None) or item.get("fault_raw_label") == PENDING_FAULT_LABEL:
        item["confidence"] = "-"
    if not item.get("advice_summary") and not item.get("advice"):
        item["advice_summary"] = "提交人工复核"
        item["advice"] = "提交人工复核"
    image = item.get("image") or ""
    result_image = item.get("result_image") or ""
    if image:
        image_url = url_for("static", filename=f"uploads/{image}")
        item["image_url"] = image_url
        item["original_url"] = image_url
    else:
        item["image_url"] = ""
        item["original_url"] = ""
    item["result_url"] = url_for("static", filename=f"results/{result_image}") if result_image else ""
    item["processing_status"] = item.get("processing_status") or default_processing_status(item.get("risk_level"))
    return item


def read_server_camera_frame() -> tuple[bool, bytes | str]:
    if cv2 is None:
        return read_v4l2_camera_frame()
    cap, error = get_server_camera()
    if cap is None:
        ok, data = read_v4l2_camera_frame()
        if ok:
            return ok, data
        return False, f"{error}; {data}"
    ok, frame = cap.read()
    if not ok or frame is None:
        return False, "Server camera opened, but failed to read a frame."
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return False, "Failed to encode camera frame."
    return True, encoded.tobytes()


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            error = "请先选择要上传的图片。"
        else:
            suffix = Path(file.filename).suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
                error = "仅支持 jpg、jpeg、png、bmp 图片。"
            else:
                record_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                upload_name = f"{record_id}{suffix}"
                upload_path = UPLOAD_DIR / upload_name
                upload_start = time.perf_counter()
                print(f"[detect] request accepted: {record_id}", flush=True)
                file.save(upload_path)
                print(f"[detect] save upload cost: {time.perf_counter() - upload_start:.2f}s", flush=True)
                result = process_image(upload_path, record_id, image_source="上传图片")

    return render_template(
        "index.html",
        result=result,
        error=error,
        device_types=load_device_types(),
        fault_types=load_fault_types(),
    )


@app.route("/api/detect_frame", methods=["POST"])
def detect_frame():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    if not image_data.startswith("data:image/"):
        return jsonify({"ok": False, "error": "未收到有效的摄像头图片帧。"}), 400

    try:
        _, encoded = image_data.split(",", 1)
        image_bytes = base64.b64decode(encoded)
    except Exception:
        return jsonify({"ok": False, "error": "图片帧解码失败。"}), 400

    record_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    upload_path = UPLOAD_DIR / f"camera_{record_id}.jpg"
    upload_start = time.perf_counter()
    print(f"[detect] request accepted: {record_id}", flush=True)
    upload_path.write_bytes(image_bytes)
    print(f"[detect] save upload cost: {time.perf_counter() - upload_start:.2f}s", flush=True)
    result = process_image(upload_path, record_id, image_source="浏览器摄像头")
    return jsonify({"ok": True, "result": result})


@app.route("/camera_feed")
def camera_feed():
    def generate():
        while True:
            ok, data = read_server_camera_frame()
            if not ok:
                time.sleep(1)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/detect_server_camera", methods=["POST"])
def detect_server_camera():
    ok, data = read_server_camera_frame()
    if not ok:
        return jsonify({"ok": False, "error": data}), 500
    record_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    upload_path = UPLOAD_DIR / f"server_camera_{record_id}.jpg"
    upload_start = time.perf_counter()
    print(f"[detect] request accepted: {record_id}", flush=True)
    upload_path.write_bytes(data)
    print(f"[detect] save upload cost: {time.perf_counter() - upload_start:.2f}s", flush=True)
    result = process_image(upload_path, record_id, image_source="开发板摄像头")
    return jsonify({"ok": True, "result": result})


@app.route("/api/records", methods=["GET"])
def api_records():
    limit = request.args.get("limit", default=100, type=int)
    limit = max(1, min(limit or 100, 500))
    records = [record_to_api(record) for record in list_inspection_records(limit=limit)]
    return jsonify({"ok": True, "records": records})


@app.route("/api/qwen_repair_advice", methods=["POST"])
def api_qwen_repair_advice():
    payload = request.get_json(silent=True) or {}
    if not USE_QWEN_REPAIR:
        return jsonify(
            {
                "ok": True,
                "llm_available": False,
                "llm_advice": LLM_UNAVAILABLE_MESSAGE,
                "llm_model": "",
                "qwen_status": "disabled",
                "advice_source": "规则知识库兜底",
                "message": "Qwen 建议暂不可用，已使用规则知识库兜底。",
            }
        )

    qwen_start = time.perf_counter()
    result = {
        "device_raw_label": payload.get("device_raw_label", ""),
        "device_name_cn": payload.get("device_name_cn") or payload.get("device_type") or "未知设备",
        "device_type": payload.get("device_type") or payload.get("device_name_cn") or "未知设备",
        "fault_raw_label": payload.get("fault_raw_label", ""),
        "fault_name_cn": payload.get("fault_name_cn") or payload.get("fault_type") or "未知故障",
        "fault_type": payload.get("fault_type") or payload.get("fault_name_cn") or "未知故障",
        "risk_level": payload.get("risk_level") or "未知",
        "confidence": payload.get("confidence") or "",
        "device_confidence": payload.get("device_confidence") or "",
        "anomaly_confidence": payload.get("anomaly_confidence") or "",
        "classifier_confidence": payload.get("classifier_confidence") or "",
        "processing_status": payload.get("processing_status") or "待处理",
    }
    llm_result = get_llm_repair_advice(result)
    llm_result["advice_source"] = "Qwen LoRA" if llm_result.get("llm_available") else "规则知识库兜底"
    llm_result["message"] = (
        "Qwen LoRA 建议已生成。"
        if llm_result.get("llm_available")
        else "Qwen 超时或不可用，已使用规则建议。"
    )
    print(f"[qwen] async advice total cost: {time.perf_counter() - qwen_start:.2f}s", flush=True)
    return jsonify({"ok": True, **llm_result})


@app.route("/api/records/<int:record_id>/status", methods=["PATCH"])
def api_update_record_status(record_id: int):
    payload = request.get_json(silent=True) or {}
    processing_status = str(payload.get("processing_status") or "").strip()
    if processing_status not in VALID_PROCESSING_STATUSES:
        return jsonify({"ok": False, "error": "processing_status 只能是：待处理、已处理、无需处理。"}), 400
    record = update_inspection_record_status(record_id, processing_status)
    if record is None:
        return jsonify({"ok": False, "error": "巡检记录不存在。"}), 404
    return jsonify({"ok": True, "record": record_to_api(record)})


@app.route("/api/records/<int:record_id>", methods=["DELETE"])
def api_delete_record(record_id: int):
    if not delete_inspection_record(record_id):
        return jsonify({"ok": False, "error": "巡检记录不存在。"}), 404
    return jsonify({"ok": True})


@app.route("/api/records/delete_batch", methods=["POST"])
def api_delete_records_batch():
    payload = request.get_json(silent=True) or {}
    raw_ids = payload.get("ids") or []
    if not isinstance(raw_ids, list):
        return jsonify({"ok": False, "error": "ids 必须是数组。"}), 400
    ids: list[int] = []
    for raw_id in raw_ids:
        try:
            ids.append(int(raw_id))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "ids 中只能包含数字。"}), 400
    deleted = delete_inspection_records(sorted(set(ids)))
    return jsonify({"ok": True, "deleted": deleted})


@app.route("/api/assets", methods=["GET"])
def api_assets():
    return jsonify({"ok": True, "assets": list_assets()})


@app.route("/api/work_orders", methods=["GET"])
def api_work_orders():
    return jsonify({"ok": True, "work_orders": list_work_orders()})


@app.route("/api/create_work_order", methods=["POST"])
def api_create_work_order():
    payload = request.get_json(silent=True) or {}
    defect_id = payload.get("defect_id")
    try:
        defect_id = int(defect_id) if defect_id not in (None, "") else None
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "defect_id 必须为数字。"}), 400

    work_order = create_work_order_from_defect(defect_id=defect_id)
    if work_order is None:
        return jsonify({"ok": False, "error": "未找到可创建工单的缺陷记录。"}), 404
    return jsonify({"ok": True, "work_order": work_order})


@app.route("/api/batch_detect", methods=["POST"])
def api_batch_detect():
    files = request.files.getlist("images")
    files = [file for file in files if file and file.filename]
    if not files:
        return jsonify({"ok": False, "error": "未选择图片"}), 400

    results = []
    errors = []
    for file in files:
        filename = Path(file.filename).name
        suffix = Path(filename).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
            errors.append({"filename": filename, "error": "仅支持 jpg、jpeg、png、bmp 图片。"})
            continue
        try:
            record_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
            upload_name = f"batch_{record_id}_{len(results) + len(errors):03d}{suffix}"
            upload_path = UPLOAD_DIR / upload_name
            upload_start = time.perf_counter()
            print(f"[detect] request accepted: {record_id}", flush=True)
            file.save(upload_path)
            print(f"[detect] save upload cost: {time.perf_counter() - upload_start:.2f}s", flush=True)
            results.append(process_image(upload_path, record_id, image_source="批量上传"))
        except Exception as exc:
            errors.append({"filename": filename, "error": str(exc)})

    return jsonify(
        {
            "ok": True,
            "total": len(files),
            "success": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors,
        }
    )


@app.route("/api/dashboard_stats", methods=["GET"])
def api_dashboard_stats():
    return jsonify({"ok": True, "stats": get_dashboard_stats()})


if __name__ == "__main__":
    print_model_summary()
    app.run(host="0.0.0.0", port=5000, debug=False)
