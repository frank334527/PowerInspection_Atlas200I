# 电力智能巡检综合管理平台

## 一、作品概述

本提交包为“基于 Atlas 200I DK 的电力智能巡检综合管理平台”。系统面向电力巡检图像识别场景，完成了设备识别、故障判断、风险展示、历史记录管理和维修建议生成等功能。

平台支持图片上传检测和摄像头抓拍检测。检测完成后，系统会在网页端展示原图、检测结果图、设备类型、故障类型、风险等级、处理状态和维修建议。维修建议优先由 Qwen LoRA 常驻服务生成；若 Qwen 服务未启动或 60 秒内未返回，则自动使用规则知识库兜底，保证主检测流程可用。

## 二、主要功能

1. 设备识别：使用 5 类 YOLO 模型识别巡检图像中的电力设备。
2. 故障判断：先通过 anomaly 模型判断正常/异常，异常时再进入 classifier 进行故障分类。
3. 结果展示：网页端展示原始图像、检测结果图、识别结果、风险等级和维修建议。
4. 历史记录：保存检测记录，支持状态筛选、状态修改、批量删除和点击历史缩略图回看检测结果。
5. 维修建议：默认请求 Qwen 常驻服务生成短维修建议，超时或失败时使用规则知识库兜底。
6. 运行统计：展示今日检测、累计检测、缺陷数量、高风险告警、待处理记录和平均置信度。

## 三、系统流程

系统主流程如下：

1. 前端上传图片或摄像头抓拍。
2. Flask 后端调用 5 类 YOLO 设备检测模型。
3. 后端调用故障 anomaly 模型进行正常/异常判断。
4. 若 anomaly 判断为异常，则调用故障 classifier 模型输出具体故障类型。
5. 后端写入数据库和历史记录。
6. 前端异步请求 Qwen 常驻服务生成维修建议。
7. 若 Qwen 超时或不可用，则显示规则知识库兜底建议。

Qwen 不在 Flask 主进程中加载，不阻塞 YOLO 检测、故障分类和数据库写入。

## 四、目录结构

```text
PowerInspection_Atlas200I_Submit/
├─ web/        Flask 后端、前端模板和静态资源
├─ scripts/    检测脚本、故障脚本、维修建议脚本、Qwen 常驻服务
├─ configs/    设备类型、故障类型、设备-故障映射和规则知识库
├─ 模型/       当前演示使用的设备检测权重和故障模型权重
├─ results/    演示数据库和巡检记录
├─ requirements.txt
└─ README.md
```

## 五、设备检测模型

当前设备检测模型路径：

```text
模型/设备类别/train/5class_scratch/weights/best.pt
```

YOLO 模型类别：

```text
0 glass_insulator
1 lightning_rod_suspension
2 polymer_insulator_upper_shackle
3 line_clamp
4 suspension_plate
```

YOLO 输出到系统内部 raw_label 的映射：

```text
glass_insulator -> glass_insulator
lightning_rod_suspension -> lightning_suspension_fitting
polymer_insulator_upper_shackle -> polymer_insulator_upper_ring
line_clamp -> clamp
suspension_plate -> suspension_yoke_plate
```

系统内部设备 raw_label：

```text
glass_insulator                  玻璃绝缘子
lightning_suspension_fitting     避雷线悬垂金具
polymer_insulator_upper_ring     复合绝缘子上端挂环
clamp                            线夹
suspension_yoke_plate            悬垂联板
```



## 六、故障模型

故障模型路径：

```text
模型/故障/models/anomaly/best_model.pth
模型/故障/models/classifier/best_model.pth
```

classifier 类别顺序：

```text
0 good           正常
1 missing_cap    缺帽
2 rust           锈蚀
3 corrosion      腐蚀
4 bird_nest      鸟巢
5 peeling_paint  掉漆
```

`pending_review` 仅用于脚本缺失、模型缺失、推理失败、JSON 解析失败、类别无法映射或 fault_type 为空等异常情况。

网页右侧“置信度”字段显示的是故障结果置信度：正常结果使用 anomaly 置信度，具体故障结果使用 classifier 置信度。检测结果图上框内的分数是 YOLO 设备检测置信度。

## 七、Qwen 维修建议服务

本系统采用 Qwen 常驻服务架构，避免每次请求重复加载大模型。

默认配置：

```text
USE_QWEN_REPAIR=1
QWEN_SERVICE_URL=http://127.0.0.1:8001/generate_repair
QWEN_SERVICE_TIMEOUT=60
QWEN_MAX_NEW_TOKENS=80
```

Qwen 服务脚本：

```text
scripts/qwen_service.py
```

Qwen 服务启动时会加载 tokenizer、Qwen2.5-1.5B-Instruct base model 和 `models/qwen_repair_lora`。服务自动选择 `npu/cuda/cpu`，并通过全局锁避免多个请求同时占用模型。

低内存模式：

```powershell
$env:QWEN_LOW_MEMORY="1"
```

关闭 Qwen：

```powershell
$env:USE_QWEN_REPAIR="0"
```

## 八、运行方式

建议使用两个 PowerShell 窗口运行。

窗口 1：启动 Qwen 常驻服务。

```powershell
cd PowerInspection_Atlas200I_Submit
python scripts/qwen_service.py
```

窗口 2：启动 Web 服务。

```powershell
cd PowerInspection_Atlas200I_Submit
python web/app.py
```

浏览器访问：

```text
http://127.0.0.1:5000
```

Qwen 健康检查：

```text
http://127.0.0.1:8001/health
```

## 九、前端说明

网页顶部导航包含：

```text
运行总览 / 图像检测 / 历史记录
```

“图像检测”区域显示原图、检测结果图和识别结果。“维修建议”集成在右侧“识别结果”卡片中。检测完成后，系统默认等待 Qwen 建议；若 60 秒未返回，则自动显示规则知识库兜底建议。

历史记录区域不显示维修建议列。点击历史记录缩略图后，该条记录会展示回“图像检测”区域，并重新请求 Qwen 建议。

当模型置信度较低时，系统会在传给 Qwen 的提示中加入“置信度较低，建议人工复核”的提醒。


