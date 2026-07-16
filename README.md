# 胶粘剂工程师智能体

这是一个仅供个人使用、在 Windows 本地运行的胶粘剂工程师智能体项目。目标是逐步建立本地 PDF 技术资料知识库，并在后续阶段基于资料来源和页码回答产品问题。

## 当前已实现功能

- 标准 Python 项目目录结构。
- 基于 `pydantic-settings` 的配置加载。
- 自动读取 `.env`，但不会输出 OpenAI API 密钥。
- 应用启动时检查并创建本地数据目录。
- 最小 Streamlit 初始化页面。
- 基础 pytest 测试。

## 尚未实现功能

- PDF 解析。
- OCR。
- 文档切分。
- ChromaDB 索引。
- 知识检索。
- OpenAI API 调用。
- 智能问答。
- 配方优化。

## Windows 创建虚拟环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 安装依赖

```powershell
python -m pip install -r requirements.txt
```

请在虚拟环境中安装依赖，不要全局安装。

## 启动 Streamlit

```powershell
streamlit run app.py
```

## 运行测试

```powershell
python -m pytest
```

## `.env` 配置说明

复制 `.env.example` 为 `.env`，按需填写：

```env
OPENAI_API_KEY=
OPENAI_CHAT_MODEL=
OPENAI_EMBEDDING_MODEL=
```

缺少 `OPENAI_API_KEY` 时应用仍可启动，页面只显示 OpenAI API 状态为“未配置”。

## 数据隐私说明

原始 PDF 应保存在本地 `data/documents/`。不得上传完整 PDF 到第三方服务。只有用户主动建立索引后，后续阶段才允许把必要文本片段发送给 API。所有技术回答都必须引用 PDF 文件名和页码；资料不足时必须明确说明，不得虚构。
