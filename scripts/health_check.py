from __future__ import annotations

import json
import socket
import sqlite3
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


REQUIRED_MODELS = ("qwen3:14b", "bge-m3:latest")
APP_HOST = "127.0.0.1"
APP_PORT = 8501


class HealthReporter:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.lines: list[str] = []

    def write(self, message: str = "") -> None:
        print(message)
        self.lines.append(message)

    def flush(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def main() -> int:
    configure_output_encoding()
    project_root = Path(__file__).resolve().parents[1]
    reporter = HealthReporter(project_root / "logs" / "health_check.log")
    try:
        return run_health_check(project_root, reporter)
    finally:
        reporter.flush()


def run_health_check(project_root: Path, reporter: HealthReporter) -> int:
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.config import get_settings, initialize_data_directories
    from src.database import get_database_path

    settings = get_settings()
    failures: list[str] = []

    reporter.write("胶粘剂工程师智能体 - 本地健康检查")
    reporter.write(f"项目目录：{project_root}")
    reporter.write(f"生成后端：{settings.generation_provider} / {settings.generation_model}")
    reporter.write(f"Embedding 后端：{settings.embedding_provider} / {settings.embedding_model}")

    tags = check_ollama_service(settings.ollama_base_url, failures, reporter)
    if tags is not None:
        check_required_models(tags, failures, reporter)

    try:
        directory_status = initialize_data_directories(settings)
        for name, ok in directory_status.items():
            directory = settings.required_data_directories()[name]
            check_directory_writable(name, directory, failures, reporter)
    except RuntimeError as exc:
        failures.append(f"数据目录初始化失败：{exc}")

    database_path = get_database_path(settings.database_dir)
    check_sqlite(database_path, failures, reporter)
    check_streamlit_port(reporter)
    check_core_modules(failures, reporter)

    if failures:
        reporter.write("")
        reporter.write("健康检查失败：")
        for failure in failures:
            reporter.write(f"- {failure}")
        return 1

    reporter.write("")
    reporter.write("健康检查通过：Ollama、模型、数据目录、SQLite、RAG 与 citation 模块均可用。")
    return 0


def configure_output_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def check_ollama_service(base_url: str, failures: list[str], reporter: HealthReporter) -> dict[str, object] | None:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(url, timeout=5.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (TimeoutError, URLError, HTTPError) as exc:
        failures.append(f"无法访问 Ollama 服务：{url}。请确认 Ollama 已启动。")
        return None
    except json.JSONDecodeError:
        failures.append(f"Ollama 服务返回了非法 JSON：{url}")
        return None
    reporter.write(f"Ollama 服务：可访问 ({url})")
    return payload


def check_required_models(tags: dict[str, object], failures: list[str], reporter: HealthReporter) -> None:
    available = extract_model_names(tags)
    model_list = "，".join(sorted(available)) if available else "未发现模型"
    reporter.write(f"Ollama 模型列表：{model_list}")
    for required in REQUIRED_MODELS:
        if required in available:
            reporter.write(f"Ollama 模型：已安装 {required}")
        else:
            failures.append(f"缺少 Ollama 模型：{required}。请运行 scripts/setup_models.ps1。")


def extract_model_names(tags: dict[str, object]) -> set[str]:
    models = tags.get("models")
    available: set[str] = set()
    if isinstance(models, list):
        for model in models:
            if isinstance(model, dict):
                name = model.get("name") or model.get("model")
                if isinstance(name, str):
                    available.add(name)
    return available


def check_directory_writable(name: str, directory: Path, failures: list[str], reporter: HealthReporter) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix="health_check_", suffix=".tmp", dir=directory, delete=True):
            pass
    except OSError as exc:
        failures.append(f"数据目录不可写：{name} ({directory})")
        return
    reporter.write(f"数据目录：可写 {name} ({directory})")


def check_sqlite(database_path: Path, failures: list[str], reporter: HealthReporter) -> None:
    from src.database import initialize_database

    try:
        initialize_database(database_path)
        with sqlite3.connect(database_path) as connection:
            connection.execute("SELECT 1").fetchone()
    except sqlite3.Error as exc:
        failures.append(f"SQLite 无法连接：{database_path}")
        return
    reporter.write(f"SQLite：可连接 ({database_path})")


def check_streamlit_port(reporter: HealthReporter) -> None:
    try:
        with socket.create_connection((APP_HOST, APP_PORT), timeout=1.0):
            reporter.write("8501 端口：已占用（如果是当前 Streamlit 应用则正常，不作为错误）")
    except OSError:
        reporter.write("8501 端口：空闲")


def check_core_modules(failures: list[str], reporter: HealthReporter) -> None:
    try:
        from src.generation.answer_generator import extract_citation_ids
        from src.rag.service import RAGService

        if extract_citation_ids("测试 [E1]") != ["E1"]:
            failures.append("Citation 提取逻辑异常。")
            return
        _ = RAGService
    except (ImportError, RuntimeError, ValueError) as exc:
        failures.append(f"RAG 或 citation 模块不可用：{exc}")
        return
    reporter.write("RAG 与 citation：模块可导入，citation 提取正常")


if __name__ == "__main__":
    raise SystemExit(main())
