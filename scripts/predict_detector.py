import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
YOLO_CLASS_NAMES = [
    "glass_insulator",
    "lightning_rod_suspension",
    "polymer_insulator_upper_shackle",
    "line_clamp",
    "suspension_plate",
]


def letterbox(image: Image.Image, size: int = 640) -> tuple[Image.Image, float, tuple[int, int]]:
    width, height = image.size
    scale = min(size / width, size / height)
    resized = (int(round(width * scale)), int(round(height * scale)))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    resized_image = image.resize(resized, Image.BILINEAR)
    pad = ((size - resized[0]) // 2, (size - resized[1]) // 2)
    canvas.paste(resized_image, pad)
    return canvas, scale, pad


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-6)


def nms(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    if not detections:
        return []
    order = sorted(range(len(detections)), key=lambda index: detections[index]["confidence"], reverse=True)
    boxes = np.array([item["bbox"] for item in detections], dtype=np.float32)
    keep: list[int] = []
    while order:
        current = order.pop(0)
        keep.append(current)
        if not order:
            break
        rest = np.array(order, dtype=np.int64)
        ious = box_iou(boxes[current], boxes[rest])
        order = [idx for idx, iou in zip(order, ious) if iou <= iou_threshold]
    return [detections[index] for index in keep]


def preprocess_om(image_path: Path, size: int = 640) -> tuple[np.ndarray, Image.Image, float, tuple[int, int]]:
    original = Image.open(image_path).convert("RGB")
    padded, scale, pad = letterbox(original, size)
    array = np.asarray(padded, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None, ...]
    return tensor, original, scale, pad


def postprocess_yolo(output: np.ndarray, original_size: tuple[int, int], scale: float, pad: tuple[int, int], conf: float) -> list[dict]:
    pred = np.squeeze(output, axis=0)
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    detections: list[dict] = []
    width, height = original_size
    pad_x, pad_y = pad
    for row in pred:
        class_scores = row[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])
        if confidence < conf:
            continue
        cx, cy, bw, bh = [float(value) for value in row[:4]]
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        x2 = (cx + bw / 2 - pad_x) / scale
        y2 = (cy + bh / 2 - pad_y) / scale
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        x2 = max(0.0, min(float(width), x2))
        y2 = max(0.0, min(float(height), y2))
        if x2 <= x1 or y2 <= y1:
            continue
        class_name = YOLO_CLASS_NAMES[class_id] if class_id < len(YOLO_CLASS_NAMES) else str(class_id)
        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "area": (x2 - x1) * (y2 - y1),
            }
        )
    return nms(detections)


def draw_detections(image: Image.Image, detections: list[dict], output_path: Path) -> None:
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        label = f"{item['class_name']} {item['confidence']:.2f}"
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
        text_box = draw.textbbox((x1, y1), label, font=font)
        text_h = text_box[3] - text_box[1]
        draw.rectangle((x1, max(0, y1 - text_h - 4), x1 + text_box[2] - text_box[0] + 6, y1), fill=(255, 0, 0))
        draw.text((x1 + 3, max(0, y1 - text_h - 2)), label, fill=(255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)


def predict_om(args: argparse.Namespace) -> None:
    from acl_om_runtime import OmModel

    tensor, original, scale, pad = preprocess_om(Path(args.source), args.imgsz)
    with OmModel(args.model, device_id=int(args.device or 0)) as model:
        output = model.run(tensor)[0]
    detections = postprocess_yolo(output, original.size, scale, pad, args.conf)
    save_dir = Path("runs/predict").resolve() / args.name
    result_image = save_dir / Path(args.source).name
    draw_detections(original, detections, result_image)
    if args.json:
        print(json.dumps({"ok": True, "detections": detections, "result_image": str(result_image)}, ensure_ascii=False))


def predict_ultralytics(args: argparse.Namespace) -> None:
    from ultralytics import YOLO


    model = YOLO(args.model)
    project = Path("runs/predict").resolve()
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=str(project),
        name=args.name,
        save=True,
    )
    if args.json:
        detections = []
        for result in results:
            names = getattr(result, "names", {}) or getattr(model, "names", {})
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_idx = int(box.cls[0].item())
                class_name = names.get(cls_idx, str(cls_idx)) if isinstance(names, dict) else str(cls_idx)
                xyxy = [float(value) for value in box.xyxy[0].tolist()]
                confidence = float(box.conf[0].item())
                detections.append(
                    {
                        "class_id": cls_idx,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": xyxy,
                        "area": max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1]),
                    }
                )
        result_image = ""
        save_dir = Path(results[0].save_dir) if results else project / args.name
        source_name = Path(args.source).name
        candidates = sorted(
            [p for p in save_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for candidate in candidates:
            if candidate.name == source_name:
                result_image = str(candidate)
                break
        if not result_image and candidates:
            result_image = str(candidates[0])
        print(json.dumps({"ok": True, "detections": detections, "result_image": result_image}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prediction with a trained InsPLAD YOLO detector.")
    parser.add_argument("--model", default="runs/detect/insplad_detector/weights/best.pt")
    parser.add_argument("--source", required=True, help="Image, directory, video, camera index, or stream URL")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="insplad_predict")
    parser.add_argument("--json", action="store_true", help="Print structured detections as JSON.")
    args = parser.parse_args()

    if str(args.model).lower().endswith(".om"):
        predict_om(args)
    else:
        predict_ultralytics(args)


if __name__ == "__main__":
    main()
