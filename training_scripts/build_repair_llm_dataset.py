from __future__ import annotations

import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "datasets" / "repair_llm_sft.jsonl"
INSTRUCTION = "根据电力巡检结果生成维修建议"
RANDOM_SEED = 20260622
SAMPLE_COUNTS = {
    "正常": 80,
    "中风险": 70,
    "高风险": 50,
}

DEVICE_FAULT_MAP = {
    "玻璃绝缘子": ["正常", "缺帽"],
    "避雷线悬垂金具": ["正常", "锈蚀"],
    "复合绝缘子上端挂环": ["正常", "锈蚀"],
    "线夹": ["正常", "锈蚀", "鸟巢"],
    "悬垂联板": ["正常", "锈蚀"],
}

LINE_NAMES = ["10kV示范线路", "10kV城南线", "35kV东郊线", "110kV巡检示范线"]
IMAGE_SOURCES = ["上传图片", "批量上传", "浏览器摄像头", "开发板摄像头"]

FAULT_CAUSES = {
    "正常": [
        "巡检图像未发现缺件、锈蚀或外来物附着，设备外观与台账信息一致",
        "设备本体和连接部位未见明显异常，当前图像证据支持继续运行",
    ],
    "缺帽": [
        "长期振动、紧固件松动或前期安装不到位导致防护帽脱落",
        "线路机械摆动可能造成局部连接件松脱，形成缺帽缺陷",
    ],
    "锈蚀": [
        "金具长期暴露在户外，表面防腐层老化后发生氧化腐蚀",
        "雨水、积尘或防腐层破损加速金属表面腐蚀，局部防护能力下降",
    ],
    "鸟巢": [
        "鸟类在导线或金具附近筑巢，树枝、草茎等异物堆积在带电设备周边",
        "线路通道附近鸟类活动频繁，外来物附着后形成放电和短路隐患",
    ],
}

FAULT_IMPACTS = {
    "正常": "当前设备未表现出明显缺陷，短期内对线路绝缘、机械连接和运行安全影响较小，但仍需保持周期性巡视。",
    "缺帽": "缺帽会降低连接部位的防护能力，可能导致雨水进入、紧固件松动扩大，严重时影响绝缘子串连接可靠性。",
    "锈蚀": "锈蚀会削弱金具机械强度和导电接触稳定性，若继续发展，可能造成连接发热、承载能力下降或断裂风险。",
    "鸟巢": "鸟巢异物可能引发相间或对地放电，并可能影响线路通道安全和设备散热。",
}

REPAIR_ACTIONS = {
    "正常": [
        "保持现有运行方式，纳入下一轮周期巡检；对同杆塔相邻设备同步留存影像，便于后续趋势比对。",
        "暂不安排缺陷消缺工单，仅记录本次巡检结论；若后续图像复核发现异常，再安排人工处理。",
    ],
    "缺帽": [
        "准备同型号防护帽和紧固件，停电或满足带电作业条件后进行补装，并复紧相关连接部位。",
        "对缺帽位置进行近距离复核，确认是否伴随螺栓松动、销钉缺失或绝缘子串偏斜，再执行补装处理。",
    ],
    "锈蚀": [
        "清理锈蚀表面并评估截面损失，轻微锈蚀可除锈防腐，明显减薄或裂纹应更换对应金具。",
        "结合外观检查判断是否存在裂纹、变形或连接异常，必要时安排停电检修并更换受损连接件。",
    ],
    "鸟巢": [
        "在保证安全距离和作业许可的前提下清除鸟巢及残留异物，并检查周边是否存在放电痕迹。",
        "清理后建议安装防鸟装置或驱鸟设施，对鸟类活动频繁区段增加巡视频次。",
    ],
}

SAFETY_NOTES = {
    "正常": "现场人员仍需遵守无人机巡检、摄像头巡检和线路巡视安全规程，禁止未经许可靠近带电区域。",
    "缺帽": "处理前必须确认线路运行方式和安全距离，涉及登塔或带电作业时应执行工作票、监护和验电接地要求。",
    "锈蚀": "除锈和更换金具时应防止工具坠落，作业前确认构件承载状态，避免在不满足安全条件时登高作业。",
    "鸟巢": "清除鸟巢时不得直接接触带电部位，需防止树枝等异物掉落造成短路，并做好高处作业防护。",
}

DEADLINES = {
    "正常": ["按计划巡检", "下一巡检周期复查"],
    "中风险": ["7日内完成现场复核，15日内完成处理", "10日内安排复核并纳入月度检修计划"],
    "高风险": ["24小时内完成现场复核，72小时内完成消缺", "立即派发工单，具备条件时当日处理"],
}

PRIORITIES = {
    "正常": "无需生成缺陷工单",
    "中风险": "P2-计划处理",
    "高风险": "P1-紧急处理",
}


def build_context(rng: random.Random) -> dict[str, str]:
    return {
        "线路名称": rng.choice(LINE_NAMES),
        "杆塔编号": f"T{rng.randint(1, 99):03d}",
        "图像来源": rng.choice(IMAGE_SOURCES),
    }


def pick_device_and_fault(rng: random.Random, risk_level: str) -> tuple[str, str]:
    if risk_level == "正常":
        device = rng.choice(list(DEVICE_FAULT_MAP))
        return device, "正常"

    candidates = [
        (device, fault)
        for device, faults in DEVICE_FAULT_MAP.items()
        for fault in faults
        if fault != "正常"
    ]
    if risk_level == "高风险":
        weighted = candidates + [("线夹", "鸟巢")] * 3 + [("玻璃绝缘子", "缺帽")] * 2
        return rng.choice(weighted)
    return rng.choice(candidates)


def build_input(device: str, fault: str, risk_level: str, context: dict[str, str]) -> str:
    return (
        f"线路：{context['线路名称']}；杆塔：{context['杆塔编号']}；"
        f"设备：{device}；故障：{fault}；风险等级：{risk_level}；"
        f"图像来源：{context['图像来源']}。"
    )


def build_output(
    rng: random.Random,
    device: str,
    fault: str,
    risk_level: str,
    context: dict[str, str],
) -> str:
    cause = rng.choice(FAULT_CAUSES[fault])
    action = rng.choice(REPAIR_ACTIONS[fault])
    deadline = rng.choice(DEADLINES[risk_level])
    priority = PRIORITIES[risk_level]
    location_note = (
        f"本次结果来自{context['图像来源']}，位置为{context['线路名称']}{context['杆塔编号']}。"
    )

    if fault == "正常":
        conclusion = f"{context['线路名称']}{context['杆塔编号']}的{device}本次巡检结果为正常，未发现缺帽、锈蚀或鸟巢等可见缺陷。"
        review = (
            "现场复核步骤：1. 核对巡检图片与杆塔台账，确认设备类型和位置无误；"
            "2. 复查连接点、受力点和绝缘表面是否存在隐蔽异常；"
            "3. 留存本次图像并与历史巡检结果进行趋势比对。"
        )
    else:
        conclusion = f"{context['线路名称']}{context['杆塔编号']}的{device}发现{fault}缺陷，综合判定为{risk_level}，需要安排现场复核和维修闭环。"
        review = (
            "现场复核步骤：1. 使用无人机、摄像头回放或望远设备复拍缺陷部位，确认缺陷范围和坐标；"
            "2. 核对同串、同相及相邻金具是否存在伴随缺陷；"
            "3. 结合外观、运行负荷和历史缺陷记录判断缺陷是否扩大；"
            "4. 将复核照片、位置记录和处置意见同步上传工单。"
        )

    return (
        f"故障结论：{conclusion}\n"
        f"可能原因：{cause}。{location_note}\n"
        f"影响分析：{FAULT_IMPACTS[fault]}\n"
        f"{review}\n"
        f"维修处理建议：{action}\n"
        f"安全注意事项：{SAFETY_NOTES[fault]}\n"
        f"建议处理时限：{deadline}。\n"
        f"工单优先级：{priority}。"
    )


def validate_sample(sample: dict[str, str]) -> None:
    input_text = sample["input"]
    device = input_text.split("设备：", 1)[1].split("；", 1)[0]
    fault = input_text.split("故障：", 1)[1].split("；", 1)[0]
    if device not in DEVICE_FAULT_MAP:
        raise ValueError(f"未知设备类型: {device}")
    if fault not in DEVICE_FAULT_MAP[device]:
        raise ValueError(f"设备与故障不匹配: {device} / {fault}")
    for banned in ["温度", "湿度", "风速", "烟雾"]:
        if banned in sample["input"]:
            raise ValueError(f"输入仍包含环境字段: {banned}")
    for key in ["故障结论", "可能原因", "影响分析", "现场复核步骤", "维修处理建议", "安全注意事项", "建议处理时限", "工单优先级"]:
        if key not in sample["output"]:
            raise ValueError(f"输出缺少字段: {key}")


def build_dataset() -> list[dict[str, str]]:
    rng = random.Random(RANDOM_SEED)
    samples: list[dict[str, str]] = []
    risk_levels = [risk for risk, count in SAMPLE_COUNTS.items() for _ in range(count)]
    rng.shuffle(risk_levels)

    for risk_level in risk_levels:
        device, fault = pick_device_and_fault(rng, risk_level)
        context = build_context(rng)
        sample = {
            "instruction": INSTRUCTION,
            "input": build_input(device, fault, risk_level, context),
            "output": build_output(rng, device, fault, risk_level, context),
        }
        validate_sample(sample)
        samples.append(sample)

    return samples


def main() -> None:
    samples = build_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as file:
        for sample in samples:
            file.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Generated {len(samples)} samples: {OUTPUT_PATH}")
    print("Risk distribution:", SAMPLE_COUNTS)


if __name__ == "__main__":
    main()
