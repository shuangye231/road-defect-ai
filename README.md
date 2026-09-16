# RoadDefect AI 道路缺陷检测系统

RoadDefect AI 是一个本地运行的道路缺陷检测工具，支持道路图片、图片文件夹、视频和摄像头输入，识别裂缝、坑洞等缺陷，并输出标注结果、统计摘要和维修建议。

## 效果展示

以下截图来自项目本地运行页面，检测样例使用仓库内的道路图片。

### 首页 · 从道路影像进入检测流程

提供单图、批量、视频与摄像头四类检测入口，并展示模型状态和道路样本。

![RoadDefect AI 首页](docs/screenshots/home.png)

### 单图检测 · 原图、标注与结果摘要

上传图片后，可调整置信度阈值，查看缺陷位置、数量、风险等级和处理耗时。图示采用 0.10 阈值展示候选检测结果，需结合原图人工复核；它不是模型精度评测。

![单图检测实际运行结果](docs/screenshots/image-detection.png)

### 批量检测 · 文件夹输入与结果图库

上传图片文件夹，一次处理多张道路样本，集中查看标注图库、成功数量和失败文件数。图示实际处理 3 张图片，成功 3 张。

![批量检测实际运行结果](docs/screenshots/batch-detection.png)

### 处置建议 · 从检测结果到复核动作

侧边面板汇总风险评估、处置时效、修复方案与巡检建议。截图展示无需 API Key 的本地规则建议；在线问答与 GLM 建议需自行配置 Key。

![检测结果对应的本地处置建议](docs/screenshots/repair-advice.png)

## 功能概览

| 功能 | 输入与输出 |
| --- | --- |
| 单图检测 | 上传道路图片，输出缺陷标注图和统计摘要 |
| 批量检测 | 上传图片文件夹，输出结果图库与批次摘要 |
| 视频检测 | 上传道路视频，输出标注视频和帧级检测摘要 |
| 摄像头检测 | 接入浏览器摄像头，查看实时检测结果 |
| 图像增强 | 提供低照度、曝光相关的图像预处理能力 |
| 建议与问答 | 本地规则建议；可选接入智谱 GLM 进行在线建议与追问 |

技术栈：**Python · Gradio · Ultralytics YOLO · PyTorch · OpenCV · IAT**。

## 环境要求

- Windows 10/11
- Python 3.10 或 3.11
- 建议使用独立虚拟环境，安装脚本会自动创建 `.venv`

## 一键安装

在项目根目录打开 PowerShell，执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

脚本会自动创建 `.venv` 并安装依赖。

## 启动系统

安装完成后执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\run_gradio_server.ps1
```

启动成功后，在浏览器打开：

```text
http://127.0.0.1:7860
```

## API Key 配置

系统的检测功能不依赖在线 API。AI 问答/在线建议功能需要配置智谱 GLM API Key。

启动前在 PowerShell 中设置任意一个环境变量：

```powershell
$env:ZHIPUAI_API_KEY="你的 API Key"
```

也支持：

```powershell
$env:BIGMODEL_API_KEY="你的 API Key"
$env:GLM_API_KEY="你的 API Key"
```

可选模型名：

```powershell
$env:GLM_MODEL="glm-4.7-flash"
```

请不要把真实 API Key 写入代码或提交到仓库。

## 目录说明

- `src/ui/gradio_app.py`：Web 界面入口
- `src/detection/`：YOLO 检测和视频处理
- `src/preprocessing/`：图像增强相关代码
- `src/evaluation/`：维修建议和结果统计
- `src/visualization/`：检测结果绘制
- `models/trained/best.pt`：主检测模型
- `models/iat/`：图像增强模型
- `assets/samples/`：页面展示样例图
- `outputs/`：运行时输出目录

## 常见问题

如果启动时报 Python 未找到，请先安装 Python 3.10/3.11，并勾选 "Add Python to PATH"。

如果视频导出失败，先确认依赖安装完整；安装脚本已包含 `imageio-ffmpeg`，通常不需要单独安装 FFmpeg。

如果 AI 建议不可用，检查是否已在启动前设置 API Key。未配置 API Key 时，本地检测和本地规则建议仍可正常使用。
