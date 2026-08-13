# 本地部署说明

本文档记录胶粘剂工程师智能体的 Windows 本地发布基线。系统默认使用本地 Ollama 进行生成和 embedding，同时保留 OpenAI 作为可选后端。

## 系统要求

- Windows 10 或 Windows 11
- 可用的 PowerShell
- 本地磁盘有足够空间保存 PDF、SQLite 数据库、Chroma 向量库和导出文件
- 不建议把 `data/` 目录放在云同步目录中运行

## Python 版本

- 推荐 Python 3.12，当前虚拟环境使用 Python 3.12.x
- 项目依赖应安装在项目根目录下的 `.venv`
- 不要全局安装或覆盖系统 Python 依赖

安装依赖示例：

```powershell
cd "C:\Users\39852\Documents\Agents for LD sales\adhesive-engineer"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
```

## Ollama 安装要求

- 安装 Ollama for Windows
- 确认 Ollama 服务已启动
- 推荐把 `ollama.exe` 加入 PATH，便于使用 `ollama list` 和 `scripts/setup_models.ps1`
- 默认服务地址为 `http://127.0.0.1:11434`

## 需要的模型

默认本地模型：

- 生成模型：`qwen3:14b`
- Embedding 模型：`bge-m3:latest`

安装模型：

```powershell
.\scripts\setup_models.ps1
```

也可以手动执行：

```powershell
ollama pull qwen3:14b
ollama pull bge-m3:latest
```

## .env 配置

推荐本地 Ollama 配置：

```env
GENERATION_PROVIDER=ollama
EMBEDDING_PROVIDER=ollama

OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_GENERATION_MODEL=qwen3:14b
OLLAMA_EMBEDDING_MODEL=bge-m3:latest

OPENAI_API_KEY=
OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_GENERATION_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
MAX_UPLOAD_SIZE_MB=25
```

OpenAI 可选后端配置：

```env
GENERATION_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=你的密钥
OPENAI_GENERATION_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

不要把真实 `.env` 或 API key 提交到 Git。

## 启动命令

### 双击启动方式

客户日常使用推荐双击项目根目录中的：

```text
启动胶粘剂工程师.bat
```

该启动器会自动定位项目目录，使用项目内 `.venv\Scripts\python.exe`，检查本地 Ollama HTTP 服务，必要时尝试从常见安装目录后台启动 Ollama，然后运行健康检查并启动 Streamlit。

启动成功后会自动打开：

```text
http://127.0.0.1:8501
```

如果 8501 端口已经有当前应用在运行，启动器会直接打开浏览器，不会再启动第二个 Streamlit 实例。

### 隐藏窗口启动方式

如果希望双击后不显示 cmd/PowerShell 黑色窗口，可以双击：

```text
启动胶粘剂工程师.vbs
```

该脚本会隐藏窗口并调用 `启动胶粘剂工程师.bat`。如果启动失败，请查看 `logs\launcher.log` 和 `logs\health_check.log`。

### 停止方式

停止当前项目的 Streamlit 应用：

```text
停止胶粘剂工程师.bat
```

停止脚本只会尝试结束运行在 8501 端口、且命令行属于当前项目 `app.py` 的 Streamlit 进程。它不会停止 Ollama，也不会主动结束无关 Python 进程。

### PowerShell 启动方式

推荐使用：

```powershell
.\scripts\run_app.ps1
```

手动启动：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

健康检查：

```powershell
.\.venv\Scripts\python.exe .\scripts\health_check.py
```

## 日志位置

启动器会自动创建 `logs/` 目录：

- `logs\launcher.log`：双击启动器和 PowerShell 启动脚本的主日志
- `logs\streamlit.log`：Streamlit stdout/stderr 日志
- `logs\health_check.log`：健康检查详细结果

这些日志不应包含 API key 或完整提示词。

## 数据目录说明

- `data/documents/`：本地 PDF 原始文件
- `data/database/`：SQLite 数据库，默认 `adhesive_engineer.db`
- `data/chroma/`：本地 Chroma 向量索引
- `data/exports/`：导出的 DOCX、PDF、CSV、TXT
- `data/evaluation/`：检索评估数据和结果

原始 PDF 和本地数据库默认不上传到第三方服务。使用 OpenAI 后端时，仅按用户主动触发的检索/生成流程发送必要文本片段。

## 常见错误

### 无法连接本地 Ollama

现象：

```text
无法连接本地 Ollama，请确认 Ollama 已启动。
```

处理：

- 打开 Ollama 应用
- 检查 `http://127.0.0.1:11434/api/tags`
- 确认 `.env` 中 `OLLAMA_BASE_URL` 正确

### 找不到 qwen3:14b 或 bge-m3:latest

处理：

```powershell
.\scripts\setup_models.ps1
```

或手动：

```powershell
ollama pull qwen3:14b
ollama pull bge-m3:latest
```

### PowerShell 找不到 ollama 命令

处理：

- 重启 PowerShell
- 确认 Ollama 安装目录已加入 PATH
- 如果只想运行应用，启动器和健康检查会优先通过 `http://127.0.0.1:11434/api/tags` 检查 Ollama 服务，不要求 `ollama` 已加入 PATH
- 如果 Ollama 未运行，启动器会尝试查找以下位置并后台执行 `ollama serve`：
  - `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`
  - `%LOCALAPPDATA%\Ollama\ollama.exe`
  - `C:\Program Files\Ollama\ollama.exe`
- `scripts\setup_models.ps1` 也会尝试自动定位 `ollama.exe`；如果安装在其他路径，请手动启动 Ollama 或把安装目录加入 PATH

### 8501 端口已占用

处理：

- 如果是当前胶粘剂工程师应用已在运行，重复双击启动器会直接打开浏览器，不会启动第二个实例
- 如果是其他应用占用了 8501，请先关闭该应用，或在确认不会影响其他程序后释放该端口
- 可运行 `停止胶粘剂工程师.bat` 停止当前项目的 Streamlit 进程；该脚本不会停止 Ollama

### 双击启动失败

优先查看：

```text
logs\launcher.log
logs\health_check.log
logs\streamlit.log
```

常见原因：

- `.venv\Scripts\python.exe` 不存在，说明虚拟环境尚未创建或路径不正确
- Ollama 未安装在常见目录，且服务没有手动启动
- `qwen3:14b` 或 `bge-m3:latest` 尚未下载
- 8501 端口被其他应用占用
- 依赖没有安装完整，可重新执行 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt`

### 向量检索没有结果

可能原因：

- PDF 尚未导入或同步
- 文档尚未解析/切分/embedding
- 向量索引尚未构建
- 从 OpenAI 切换到 Ollama 后没有重新生成对应 provider/model 的 embedding 和索引

### 切换 provider 后旧索引不可用

OpenAI 和 Ollama embedding 会按 `provider + model_name + dimension` 分开保存。切换 provider 后建议重新生成 embedding 并重建向量索引。旧数据不会自动删除，可以保留用于回退。
