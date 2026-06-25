from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMIT_DIR = ROOT / "PowerInspection_Atlas200I_Submit"

DEVICE_YOLO = ROOT / "模型" / "设备类别" / "train" / "5class_scratch" / "weights" / "best.pt"
FAULT_ANOMALY_MODEL = ROOT / "模型" / "故障" / "models" / "anomaly" / "best_model.pth"
FAULT_ANOMALY_THRESHOLD = ROOT / "模型" / "故障" / "models" / "anomaly" / "threshold.txt"
FAULT_CLASSIFIER_MODEL = ROOT / "模型" / "故障" / "models" / "classifier" / "best_model.pth"


def rel(path: Path) -> Path:
    return path.resolve().relative_to(ROOT)


def add_file(files: set[Path], path: Path) -> None:
    if path.exists() and path.is_file():
        files.add(path)


def add_dir(files: set[Path], directory: Path) -> None:
    if not directory.exists():
        return
    for path in directory.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            files.add(path)


def collect_files() -> set[Path]:
    files: set[Path] = set()
    for path in (
        ROOT / "requirements.txt",
        ROOT / "web" / "app.py",
        ROOT / "web" / "database.py",
        ROOT / "web" / "templates" / "index.html",
        ROOT / "scripts" / "predict_detector.py",
        ROOT / "scripts" / "predict_fault.py",
        ROOT / "scripts" / "repair_advice.py",
        ROOT / "scripts" / "infer_qwen_repair.py",
        ROOT / "scripts" / "qwen_service.py",
        ROOT / "configs" / "device_types.json",
        ROOT / "configs" / "fault_types.json",
        ROOT / "configs" / "device_fault_map.json",
        ROOT / "configs" / "repair_knowledge.json",
        DEVICE_YOLO,
        FAULT_ANOMALY_MODEL,
        FAULT_ANOMALY_THRESHOLD,
        FAULT_CLASSIFIER_MODEL,
        ROOT / "results" / "power_inspection.db",
        ROOT / "results" / "inspection_records.csv",
    ):
        add_file(files, path)
    add_dir(files, ROOT / "web" / "static" / "css")
    add_dir(files, ROOT / "web" / "static" / "js")
    return files


def runtime_dirs() -> list[Path]:
    return [
        SUBMIT_DIR / "web" / "static" / "uploads",
        SUBMIT_DIR / "web" / "static" / "results",
        SUBMIT_DIR / "results",
    ]


def backup_existing_target() -> Path | None:
    if not SUBMIT_DIR.exists():
        return None
    archive = ROOT / "_archive"
    archive.mkdir(parents=True, exist_ok=True)
    backup = archive / f"PowerInspection_Atlas200I_Submit_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"[submit] target exists; moving it to backup: {backup}")
    SUBMIT_DIR.rename(backup)
    return backup


def copy_file(src: Path) -> None:
    dst = SUBMIT_DIR / rel(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_readme() -> None:
    text = """# 基于 Atlas 200I DK 的电力智能巡检综合管理平台

## 项目简介

本项目面向电力巡检场景，支持单张/多张图片检测、摄像头抓拍、历史记录、状态管理、统计总览、规则维修建议和可选 Qwen LoRA 智能建议。

## 目录结构

- `web/`：Flask 后端、数据库访问、前端模板和静态资源。
- `scripts/`：目标检测、故障分类、规则维修建议和可选 Qwen LoRA 推理脚本。
- `configs/`：设备类型、故障类型、设备故障映射和规则维修知识库。
- `模型/`：当前演示实际使用的设备类别 YOLO 权重和故障分类权重。
- `results/`：演示数据库和巡检记录 CSV。

## 当前设备 raw_label 规范

系统内部暂时沿用以下 5 个 raw_label，不做大规模改名：

- `glass_insulator`：玻璃绝缘子
- `lightning_suspension_fitting`：避雷线悬垂金具
- `polymer_insulator_upper_ring`：复合绝缘子上端挂环
- `clamp`：线夹
- `suspension_yoke_plate`：悬垂联板

数据集原始类别通过 `configs/device_types.json` 中的 aliases 映射到系统内部 raw_label：

- `glass_insulator` -> `glass_insulator`
- `lightning_rod_suspension` -> `lightning_suspension_fitting`
- `polymer_insulator_upper_shackle` -> `polymer_insulator_upper_ring`
- `line_clamp` -> `clamp`
- `suspension_plate` -> `suspension_yoke_plate`

## 当前 YOLO 状态

- 当前 active YOLO 来自 `模型/设备类别/train/5class_scratch/weights/best.pt`。
- 当前 YOLO names 应为 `glass_insulator`、`lightning_rod_suspension`、`polymer_insulator_upper_shackle`、`line_clamp`、`suspension_plate`。
- 不自动 fallback 到旧 `runs/detect` 模型；新模型缺失时设备显示“设备待确认”。
- 旧通用类别如 `damaged_tower`、`cable`、`crossarm`、`other` 不再强行映射为系统设备，统一进入“设备待确认”。

## 故障模型

- anomaly：`模型/故障/models/anomaly/best_model.pth`，用于正常/异常判断。
- classifier：`模型/故障/models/classifier/best_model.pth`，用于异常后的具体故障分类。
- classifier 输出会经过 `configs/device_fault_map.json` 的设备-故障关系约束。
- 失败、低置信度或不允许的设备-故障组合会返回“待模型确认”。

## Qwen

- 默认开启：`USE_QWEN_REPAIR=1`。如需关闭，可设置 `USE_QWEN_REPAIR=0`。
- 默认使用规则知识库兜底。
- Qwen 不在检测主流程同步执行，仅通过异步接口作为可选增强。
- Qwen 常驻服务启动方式：`python scripts/qwen_service.py`，默认接口为 `http://127.0.0.1:8001/generate_repair`。
- Flask 通过 `QWEN_SERVICE_URL`、`QWEN_SERVICE_TIMEOUT`、`QWEN_MAX_NEW_TOKENS` 调用常驻服务，不在 Flask 主进程加载 Qwen。

## 启动方式

```powershell
python web/app.py
```

浏览器访问：

```text
http://127.0.0.1:5000
```

## 提交包说明

当前提交包按严格白名单生成，仅包含运行必需文件、当前 active 权重和空运行目录。`web/static/uploads/` 和 `web/static/results/` 默认为空目录，不包含历史上传图片、历史检测结果图、`runs/predict`、训练数据、`__pycache__` 或多余说明文档。
"""
    (SUBMIT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare course submit / Atlas 200I DK demo package.")
    parser.add_argument("--execute", action="store_true", help="Actually create PowerInspection_Atlas200I_Submit/. Default is dry-run.")
    args = parser.parse_args()

    files = sorted(collect_files(), key=lambda item: rel(item).as_posix())
    skipped = [
        "runs/predict/",
        "web/static/uploads/* historical images",
        "web/static/results/* historical detected images",
        "web/static/results/crops/",
        "datasets/",
        "data/",
        "dataset_audit_for_check/",
        "checkpoint-*",
        "epoch*.pt",
        "last.pt unless it is the only active model",
        "__pycache__/",
        ".vscode/",
        ".pytest_cache/",
        "deploy_file_audit.txt",
        "model_names_audit.txt",
        "README_DEPLOY_ATLAS200I.md",
        "extra README or deploy docs",
        "models/Qwen/ by default",
        "models/qwen_repair_lora/ by default",
    ]

    print(f"[submit] mode: {'EXECUTE' if args.execute else 'DRY-RUN'}")
    print(f"[submit] target: {SUBMIT_DIR}")
    print("[submit] strict whitelist: enabled")
    print("[submit] files to copy:")
    print("  GENERATE README.md")
    for path in files:
        print(f"  COPY {rel(path).as_posix()}")
    print("[submit] empty runtime dirs:")
    for directory in runtime_dirs():
        print(f"  MKDIR {directory.relative_to(SUBMIT_DIR).as_posix()}")
    print("[submit] skipped:")
    for item in skipped:
        print(f"  SKIP {item}")

    if not args.execute:
        print("[submit] dry-run only. Re-run with --execute to create the submit package.")
        return

    backup_existing_target()
    SUBMIT_DIR.mkdir(parents=True, exist_ok=True)
    for path in files:
        copy_file(path)
    for directory in runtime_dirs():
        directory.mkdir(parents=True, exist_ok=True)
    write_readme()
    print("[submit] package created. No original project files were deleted.")


if __name__ == "__main__":
    main()
