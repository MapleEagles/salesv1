# Windows 发布打包说明

本文档记录“胶粘剂工程师”的 Windows 发布基线。当前推荐先交付 portable release，验证通过后再使用 Inno Setup 生成安装程序。

## PyInstaller 适配性评估

PyInstaller 不作为当前优先方案。

原因：

- Streamlit 是本地 Web 应用，运行时依赖 CLI、静态前端资源、Tornado 服务和动态导入。
- ChromaDB、PyMuPDF、OpenAI SDK、Pydantic、pandas/numpy 等依赖包含较多动态资源或二进制包，单 exe 容易漏收 hidden import 和 package data。
- 即使使用 PyInstaller，应用仍需要启动本地 HTTP 服务并用浏览器访问，不能真正变成传统桌面窗口程序。
- 后续排查客户环境时，portable Python 运行时比单 exe 更透明，日志和依赖更容易定位。

推荐方案是保留 Streamlit 本地 Web 架构，将项目源码、启动脚本、Python 运行时和依赖一起打入 release 目录。客户电脑不需要预装 Python，仍通过浏览器访问：

```text
http://127.0.0.1:8501
```

## 依赖收集方案

portable release 使用项目内 `.venv` 作为 Python 运行时和依赖来源。

构建前要求：

- 当前开发机 `.venv\Scripts\python.exe` 存在
- 依赖已安装并通过测试
- 不把 Ollama 模型放入 release
- 不复制本地 `data/documents`、`data/chroma`、`data/database` 中的客户资料

构建脚本：

```powershell
.\packaging\build_portable_release.ps1
```

如只想检查结构、不复制运行时：

```powershell
.\packaging\build_portable_release.ps1 -SkipRuntime
```

## release 目录结构

生成后结构：

```text
release/
└── adhesive-engineer-portable/
    ├── .venv/
    ├── app.py
    ├── src/
    ├── scripts/
    ├── docs/
    ├── data/
    │   ├── documents/
    │   ├── chroma/
    │   ├── database/
    │   ├── exports/
    │   └── evaluation/
    ├── logs/
    ├── 启动胶粘剂工程师.bat
    ├── 启动胶粘剂工程师.vbs
    ├── 停止胶粘剂工程师.bat
    ├── .env.example
    └── PORTABLE_RELEASE_README.md
```

## 安装后启动方式

portable release 中双击：

```text
启动胶粘剂工程师.bat
```

隐藏窗口启动：

```text
启动胶粘剂工程师.vbs
```

停止应用：

```text
停止胶粘剂工程师.bat
```

启动流程会检查：

- Ollama 是否可通过 HTTP 访问
- Ollama 是否可自动从常见路径启动
- `qwen3:14b` 是否存在
- `bge-m3:latest` 是否存在
- 8501 是否已经运行当前项目

缺模型时，控制台启动会提示是否自动下载。隐藏窗口启动若缺模型，请查看日志并手动运行：

```powershell
.\scripts\setup_models.ps1
```

## Inno Setup 安装包

portable release 验证通过后再生成安装程序：

```powershell
.\packaging\build_installer.ps1
```

安装程序配置：

- 默认安装到 `{localappdata}\AdhesiveEngineer`
- 不要求管理员权限
- 可创建桌面快捷方式
- 创建开始菜单项
- 提供卸载程序
- 卸载时默认保留 `data` 和 `logs`

Inno Setup 脚本：

```text
packaging\adhesive-engineer.iss
```

## 验证清单

在没有激活 `.venv` 的 PowerShell 中验证：

```powershell
cd "release\adhesive-engineer-portable"
.\启动胶粘剂工程师.bat
```

然后检查：

- 浏览器打开 `http://127.0.0.1:8501`
- 重复启动不会创建第二个当前项目 Streamlit 实例
- `.\停止胶粘剂工程师.bat` 后 8501 端口关闭
- Ollama 服务仍保持运行
- 上传 PDF、生成 embedding、重建 vector index、RAG 问答和 citation 均可用

## 已知限制

- portable release 中复制 `.venv` 是 Windows 本机 Python 运行时方案，建议在目标 Windows 版本上做一次真实机器验证。
- Ollama 本体和模型不包含在安装包中，首次使用仍需要安装 Ollama 并下载模型。
- `qwen3:14b` 体积较大，自动下载耗时取决于网络和磁盘。
- 8501 被其他应用占用时，启动器会停止启动并提示用户处理端口。
- 当前阶段不使用 PyInstaller、MSIX、Docker 或云服务。
