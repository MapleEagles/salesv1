from __future__ import annotations

import streamlit as st

from src.config import get_settings, initialize_data_directories


def count_local_pdfs() -> int:
    settings = get_settings()
    if not settings.documents_dir.exists():
        return 0
    return sum(1 for path in settings.documents_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf")


def main() -> None:
    settings = get_settings()
    directory_status = initialize_data_directories(settings)

    st.title("胶粘剂工程师智能体")
    st.subheader("当前阶段：系统初始化")

    st.write("本地数据目录状态")
    st.table(
        [
            {"目录": name, "路径": str(path.relative_to(settings.project_root)), "状态": "可用" if directory_status[name] else "不可用"}
            for name, path in settings.required_data_directories().items()
        ]
    )

    st.write(f"OpenAI API 状态：{'已配置' if settings.openai_api_configured else '未配置'}")
    st.write(f"data/documents 中 PDF 文件数量：{count_local_pdfs()}")

    st.write("当前功能说明")
    st.write("本阶段仅完成本地项目初始化、配置加载、数据目录检查和基础状态展示。")
    st.warning("PDF 解析、知识检索和智能问答尚未实现。")


if __name__ == "__main__":
    main()
