# RoadDefect AI 道路缺陷检测系统

RoadDefect AI 是一个本地运行的道路缺陷检测工具，支持道路图片、图片文件夹、视频和摄像头输入，识别裂缝、坑洞等缺陷，并输出标注结果、统计摘要和维修建议。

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
