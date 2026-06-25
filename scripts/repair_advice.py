from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = ROOT / "configs" / "repair_knowledge.json"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_knowledge(path: Path = KNOWLEDGE_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pick_entry(knowledge: dict[str, Any], device: str, fault: str) -> dict[str, Any]:
    if fault == "good":
        return knowledge["faults"]["good"]
    if fault in {"pending_review", "unknown"}:
        return knowledge["faults"]["unknown"]
    if fault in {"corrosion", "peeling_paint"}:
        return knowledge.get("knowledge", {}).get(device, {}).get("rust") or knowledge["faults"]["unknown"]
    return knowledge.get("knowledge", {}).get(device, {}).get(fault) or knowledge["faults"]["unknown"]


def build_report(
    device_name: str,
    fault_name: str,
    risk_level: str,
    entry: dict[str, Any],
    location_note: str,
) -> str:
    first_step = entry.get("inspection_steps", ["现场复核"])[0]
    first_action = entry.get("repair_actions", ["安排处理"])[0]
    first_safety = entry.get("safety_notes", ["遵守现场安全规程"])[0]
    return (
        f"检测到【{device_name}】存在【{fault_name}】，风险等级为【{risk_level}】。"
        f"{location_note}"
        f"该问题可能与{entry.get('possible_causes', '现场异常')}有关，"
        f"可能带来以下影响：{entry.get('impact_analysis', '设备运行风险')}"
        f"建议运维人员首先{first_step}，随后{first_action}。"
        f"处理过程中应注意{first_safety}。"
        f"建议工单优先级为{entry.get('work_order_priority', '人工确认')}，"
        f"处理时限为{entry.get('suggested_deadline', '建议人工复核')}。"
    )


def build_location_note(line_name: str, tower_no: str, image_source: str) -> str:
    notes = []
    if line_name:
        notes.append(f"线路{line_name}")
    if tower_no:
        notes.append(f"杆塔{tower_no}")
    if image_source:
        notes.append(f"图像来源{image_source}")
    if not notes:
        return ""
    return "巡检位置与来源：" + "，".join(notes) + "。"


def generate_repair_advice(
    device: str,
    fault: str,
    risk: str = "",
    line_name: str = "",
    tower_no: str = "",
    image_source: str = "",
    temperature: str = "",
    humidity: str = "",
    wind_speed: str = "",
    smoke_status: str = "",
) -> dict[str, Any]:
    knowledge = load_knowledge()
    device_raw_label = (device or "unknown").strip()
    fault_raw_label = (fault or "unknown").strip()
    fault_names = {
        "good": "正常",
        "missing_cap": "缺帽",
        "rust": "锈蚀",
        "corrosion": "腐蚀",
        "bird_nest": "鸟巢",
        "peeling_paint": "掉漆",
        "pending_review": "待模型确认",
    }
    device_name = knowledge.get("devices", {}).get(device_raw_label, device_raw_label or "未知设备")
    entry = pick_entry(knowledge, device_raw_label, fault_raw_label)
    fault_name = fault_names.get(fault_raw_label) or entry.get("fault_name_cn", fault_raw_label or "未知")

    if fault_raw_label == "good":
        risk_level = "正常"
        advice_summary = "设备状态正常，继续按周期巡检"
        action_priority = "常规巡检"
    else:
        risk_level = risk or ("中风险" if fault_raw_label == "pending_review" else entry.get("risk_level", "未知"))
        advice_summary = entry.get("repair_actions", ["建议人工复核"])[0]
        action_priority = entry.get("work_order_priority", "人工确认")

    location_note = build_location_note(line_name, tower_no, image_source)
    report = build_report(device_name, fault_name, risk_level, entry, location_note)
    return {
        "device_raw_label": device_raw_label,
        "device_name_cn": device_name,
        "fault_raw_label": fault_raw_label,
        "fault_name_cn": fault_name,
        "risk_level": risk_level,
        "action_priority": action_priority,
        "advice_summary": advice_summary,
        "advice": advice_summary,
        "cause_analysis": entry.get("possible_causes", "建议人工复核"),
        "impact_analysis": entry.get("impact_analysis", "建议人工复核"),
        "inspection_steps": entry.get("inspection_steps", ["建议人工复核"]),
        "repair_actions": entry.get("repair_actions", ["建议人工复核"]),
        "safety_notes": entry.get("safety_notes", ["建议人工复核"]),
        "tools_required": entry.get("tools_required", ["巡检终端"]),
        "suggested_deadline": "按计划巡检" if fault_raw_label == "good" else entry.get("suggested_deadline", "建议人工复核"),
        "work_order_priority": "无需生成工单" if fault_raw_label == "good" else entry.get("work_order_priority", "人工确认"),
        "generated_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate structured repair advice.")
    parser.add_argument("--device", default="unknown")
    parser.add_argument("--fault", default="unknown")
    parser.add_argument("--risk", default="")
    parser.add_argument("--line_name", default="")
    parser.add_argument("--tower_no", default="")
    parser.add_argument("--image_source", default="")
    parser.add_argument("--temperature", default="")
    parser.add_argument("--humidity", default="")
    parser.add_argument("--wind_speed", default="")
    parser.add_argument("--smoke_status", default="")
    parser.add_argument("--json", action="store_true", help="Output JSON. Kept for explicit CLI compatibility.")
    args = parser.parse_args()

    result = generate_repair_advice(
        device=args.device,
        fault=args.fault,
        risk=args.risk,
        line_name=args.line_name,
        tower_no=args.tower_no,
        image_source=args.image_source,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
