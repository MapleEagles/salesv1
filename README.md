# 胶粘剂工程师智能体

这是一个仅供个人使用、在 Windows 本地运行的胶粘剂工程师智能体项目。项目逐步建立本地 PDF 技术资料知识库，并基于资料来源和页码回答胶粘剂产品问题。

## 当前已实现功能

- 本地 PDF 文档发现、上传、解析和文档库同步。
- 文档结构识别、知识 chunk 构建、embedding 生成和 Chroma 向量索引。
- 检索调试、检索评估、grounded prompt、grounded answer 和 RAG Debug。
- 文档生命周期管理：上传文档安全删除、启用/禁用、分类编辑。
- 向量索引 stale/fresh 持久化和显式重建工作流。

## 尚未实现功能

- OCR。
- 自动后台索引。
- 多用户权限和登录。
- 配方自动优化。
- 云部署。

## 支持的 Python 版本

当前可复现环境使用 Python 3.12.13，记录在 `.python-version`。此前损坏的 `.venv` 指向已不存在的 Python 3.11.9 安装路径，因此本阶段使用当前可执行且有 Windows wheels 的 Python 3.12.13 重建环境。

## 依赖文件

- `requirements.txt`：运行时依赖，使用固定版本。
- `requirements-dev.txt`：开发和测试依赖，包含 `pytest`。
- `requirements-lock.txt`：由当前 `.venv` 生成的完整锁定环境，用于完全复现。

## Windows PowerShell 环境创建

确认有可用 Python：

```powershell
py -0p
```

如果系统没有注册 Python，但你有明确的 Python 可执行文件，也可以直接使用该路径：

```powershell
& "C:\Path\To\Python312\python.exe" -m venv .venv
```

常规创建方式：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-dev.txt
```

如果要完全复现当前锁定环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## 重建环境

不要在坏掉的 `.venv` 内修补依赖。先重命名或删除旧虚拟环境，再重新创建：

```powershell
Rename-Item .venv .venv-broken
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## 环境检查

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
```

该脚本只检查解释器、关键包导入、临时 SQLite 初始化和临时 Chroma 初始化；不会打印 API 密钥，不会调用 OpenAI API，也不会修改本地数据目录。

## 启动 Streamlit

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

## 运行验证

```powershell
.\.venv\Scripts\python.exe -m compileall app.py src scripts tests
.\.venv\Scripts\python.exe -m pytest -v
```

## `.env` 配置

复制 `.env.example` 为 `.env`，按需填写：

```env
OPENAI_API_KEY=
OPENAI_CHAT_MODEL=
OPENAI_EMBEDDING_MODEL=
OPENAI_GENERATION_MODEL=
```

缺少 API key 时，应用应显示未配置状态。单元测试不得访问真实 OpenAI API。

## 数据隐私

原始 PDF 保存在本地 `data/documents/`。不得上传完整 PDF 到第三方服务。只有用户主动建立索引后，后续流程才允许把必要文本片段发送给 API。所有技术回答必须引用 PDF 文件名和页码；资料不足时必须明确说明，不得虚构。
