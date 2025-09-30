# 智能录音转文字系统

一个基于 Flask 的实时语音转文字和 AI 智能总结系统，支持课堂录音的实时转写和自动生成结构化笔记。

## 功能特性

- 🎙️ **实时语音转文字**：使用 Whisper 模型进行高精度中文语音识别
- 🧠 **智能语音检测**：集成 VAD（Voice Activity Detection）技术，自动过滤静音片段
- 📝 **AI 智能总结**：基于阿里云通义千问大模型，自动生成结构化课堂笔记
- 🌐 **Web 界面**：简洁美观的 Web 界面，支持实时预览和流式输出
- 📁 **文件管理**：自动保存录音文件，支持自定义存储路径
- ⚡ **实时流式处理**：支持实时转写和流式总结输出

## 技术栈

- **后端框架**：Flask
- **语音识别**：OpenAI Whisper (small 模型)
- **语音检测**：Silero VAD
- **AI 模型**：阿里云通义千问 (qwen3-max)
- **音频处理**：sounddevice, soundfile, resampy
- **前端**：HTML5 + JavaScript + CSS3

## 项目结构

```
SA/
├── app.py                 # Flask应用主入口
├── main/                  # 主要功能模块
│   ├── __init__.py       # 蓝图初始化
│   ├── main.py           # 核心业务逻辑
│   └── sound.py          # 音频处理模块
├── templates/            # HTML模板
│   ├── introduce.html    # 介绍页面
│   └── main.html         # 主功能页面
├── static/               # 静态资源目录
└── README.md            # 项目说明文档
```

## 安装和运行

### 环境要求

- Python 3.8+
- 麦克风设备
- 网络连接（用于 AI 模型调用）

### 安装依赖

```bash
pip install flask
pip install sounddevice
pip install soundfile
pip install resampy
pip install whisper
pip install torch
pip install torchaudio
pip install silero-vad
pip install langchain-core
pip install langchain-openai
```

### 配置 API 密钥

在 `main/main.py` 文件中配置您的 API 密钥：

```python
os.environ["OPENAI_API_KEY"] = "your-api-key-here"
os.environ["OPENAI_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
```

### 运行应用

```bash
python app.py
```

访问 `http://localhost:5000` 开始使用。

## 使用说明

### 1. 开始录音

1. 在"录音名称"字段输入录音文件名
2. 在"课程"字段输入课程名称（用于 AI 总结优化）
3. 选择录音存储路径（可选）
4. 点击"🎙 开始录音"按钮

### 2. 实时转写

- 系统会自动开始录音并进行实时语音转文字
- 转写结果会实时显示在"实时转写"区域
- 支持暂停/继续功能

### 3. 停止录音

- 点击"⏹ 停止录音"按钮结束录音
- 录音文件会自动保存到指定路径

### 4. 生成总结

- 点击"📄 生成总结"按钮
- 系统会使用 AI 模型分析转写内容
- 自动生成结构化的课堂笔记

## 核心功能详解

### 语音识别流程

1. **音频采集**：使用 sounddevice 实时采集麦克风音频
2. **VAD 过滤**：使用 Silero VAD 检测有效语音片段
3. **重采样**：将音频重采样到 16kHz（Whisper 要求）
4. **语音转文字**：使用 Whisper 模型进行中文转写
5. **实时输出**：通过 Server-Sent Events 实时推送结果

### AI 总结功能

- 基于阿里云通义千问大模型
- 针对不同课程类型优化提示词
- 支持流式输出，实时显示生成过程
- 自动生成结构化的课堂笔记

## 配置说明

### 音频参数

```python
samplerate = 44100  # 采样率（根据设备自动检测）
channels = 1        # 单声道
subtype = 'PCM_16'  # 16位PCM格式
```

### 识别参数

```python
window_seconds = 4.0  # 识别窗口长度
step_seconds = 1.0    # 滑动步长
```

### VAD 参数

```python
min_silence_duration_ms = 400  # 最小静音时长
threshold = 0.3                # 语音检测阈值
```

## 注意事项

1. **首次运行**：Whisper 模型首次运行时会自动下载（约 400MB）
2. **网络要求**：AI 总结功能需要网络连接
3. **音频质量**：建议在安静环境中使用以获得最佳识别效果
4. **存储空间**：录音文件会占用磁盘空间，请定期清理

## 故障排除

### 常见问题

1. **无法录音**：检查麦克风权限和音频设备
2. **识别效果差**：调整 VAD 阈值或检查环境噪音
3. **总结失败**：检查网络连接和 API 密钥配置

### 日志查看

系统会在控制台输出详细的运行日志，包括：

- 设备信息
- 识别结果
- 错误信息

## 开发说明

### 扩展功能

- 支持更多语言识别
- 添加音频预处理功能
- 集成更多 AI 模型
- 支持批量处理

### 性能优化

- 使用 GPU 加速（需要 CUDA 支持）
- 优化内存使用
- 添加缓存机制

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，请通过以下方式联系：

- 项目 Issues
- 邮箱：[您的邮箱]

---

**注意**：使用前请确保已正确配置 API 密钥，并遵守相关服务的使用条款。
