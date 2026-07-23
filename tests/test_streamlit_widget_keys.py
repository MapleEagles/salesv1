from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
KEYED_WIDGETS = {
    "button",
    "download_button",
    "form_submit_button",
    "number_input",
    "text_input",
    "text_area",
    "selectbox",
    "multiselect",
    "checkbox",
    "slider",
    "file_uploader",
    "chat_input",
}


def function_node(module: ast.Module, name: str) -> ast.FunctionDef:
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function not found: {name}")


def widget_calls(node: ast.AST) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in KEYED_WIDGETS:
            calls.append(child)
    return calls


def key_value(call: ast.Call) -> str | None:
    for keyword in call.keywords:
        if keyword.arg == "key":
            if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
                return keyword.value.value
            if isinstance(keyword.value, ast.JoinedStr):
                return "dynamic"
    return None


def streamlit_calls(node: ast.AST, name: str) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == name:
            calls.append(child)
    return calls


def constant_arg(call: ast.Call, index: int = 0) -> object | None:
    if len(call.args) <= index:
        return None
    arg = call.args[index]
    if isinstance(arg, ast.Constant):
        return arg.value
    return None


def test_retrieval_engine_widgets_have_unique_explicit_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    retrieval_functions = [
        function_node(module, "render_retrieval_engine"),
        function_node(module, "render_retrieval_result_card"),
    ]
    keys: list[str] = []
    missing_lines: list[int] = []
    for retrieval in retrieval_functions:
        for call in widget_calls(retrieval):
            key = key_value(call)
            if key is None:
                missing_lines.append(call.lineno)
            elif key != "dynamic":
                keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("retrieval_") for key in keys)


def test_retrieval_engine_uses_visible_submit_form() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    retrieval = function_node(module, "render_retrieval_engine")
    forms = streamlit_calls(retrieval, "form")
    submit_buttons = streamlit_calls(retrieval, "form_submit_button")

    assert any(constant_arg(form) == "retrieval_form" for form in forms)
    assert any(constant_arg(button) == "Run Retrieval" for button in submit_buttons)


def test_retrieval_execution_depends_on_submitted() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    retrieval = function_node(module, "render_retrieval_engine")
    submitted_blocks = [
        node
        for node in ast.walk(retrieval)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "submitted"
    ]

    assert submitted_blocks
    assert any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "retrieve"
        and isinstance(child.func.value, ast.Name)
        and child.func.value.id == "retriever"
        for block in submitted_blocks
        for child in ast.walk(block)
    )


def test_retrieval_empty_filters_are_normalized_to_none() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    retrieval = function_node(module, "render_retrieval_engine")
    retrieval_query_calls = [
        child
        for child in ast.walk(retrieval)
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == "RetrievalQuery"
    ]
    assert retrieval_query_calls
    query_call = retrieval_query_calls[0]

    normalized_keywords = {"document_ids", "section_ids", "chunk_types"}
    found: set[str] = set()
    for keyword in query_call.keywords:
        if keyword.arg not in normalized_keywords:
            continue
        assert isinstance(keyword.value, ast.BoolOp)
        assert isinstance(keyword.value.op, ast.Or)
        assert any(isinstance(value, ast.Constant) and value.value is None for value in keyword.value.values)
        found.add(keyword.arg)

    assert found == normalized_keywords


def test_retrieval_results_are_stored_and_rendered_outside_form() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    retrieval = function_node(module, "render_retrieval_engine")
    forms = [
        node
        for node in ast.walk(retrieval)
        if isinstance(node, ast.With)
        and any(isinstance(item.context_expr, ast.Call) and constant_arg(item.context_expr) == "retrieval_form" for item in node.items)
    ]
    assert forms
    form = forms[0]
    assigned_keys = [
        child.slice.value
        for child in ast.walk(retrieval)
        if isinstance(child, ast.Subscript)
        and isinstance(child.value, ast.Attribute)
        and child.value.attr == "session_state"
        and isinstance(child.slice, ast.Constant)
        and isinstance(child.slice.value, str)
    ]

    assert "retrieval_last_query" in assigned_keys
    assert "retrieval_last_result" in assigned_keys
    assert "retrieval_last_error" in assigned_keys

    render_calls = [
        child
        for child in ast.walk(retrieval)
        if isinstance(child, ast.Call)
        and isinstance(child.func, ast.Name)
        and child.func.id in {"render_retrieval_summary", "render_retrieval_results_table", "render_retrieval_result_cards"}
    ]
    assert render_calls
    assert all(call.lineno > (form.end_lineno or form.lineno) for call in render_calls)


def test_retrieval_debug_ui_avoids_json_style_dict_dumps() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    retrieval_functions = [
        function_node(module, "render_retrieval_engine"),
        function_node(module, "render_retrieval_summary"),
        function_node(module, "render_retrieval_results_table"),
        function_node(module, "render_retrieval_result_cards"),
        function_node(module, "render_retrieval_result_card"),
        function_node(module, "render_retrieval_diagnostics"),
    ]
    offenders: list[int] = []
    for retrieval in retrieval_functions:
        for child in ast.walk(retrieval):
            if not isinstance(child, ast.Call):
                continue
            if not isinstance(child.func, ast.Attribute):
                continue
            if child.func.attr not in {"write", "json"}:
                continue
            if child.func.attr == "json" or (child.args and isinstance(child.args[0], ast.Dict)):
                offenders.append(child.lineno)

    assert offenders == []


def test_vector_index_widgets_have_explicit_vector_index_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    vector_index = function_node(module, "render_vector_index")
    keys: list[str] = []
    missing_lines: list[int] = []
    for call in widget_calls(vector_index):
        key = key_value(call)
        if key is None:
            missing_lines.append(call.lineno)
        elif key != "dynamic":
            keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("vector_index_") for key in keys)


def test_retrieval_evaluation_widgets_have_explicit_evaluation_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    evaluation = function_node(module, "render_retrieval_evaluation")
    keys: list[str] = []
    missing_lines: list[int] = []
    for call in widget_calls(evaluation):
        key = key_value(call)
        if key is None:
            missing_lines.append(call.lineno)
        elif key != "dynamic":
            keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("evaluation_") for key in keys)


def test_rag_debug_navigation_option_exists() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    main_node = function_node(module, "main")

    assert any(
        isinstance(child, ast.Constant) and child.value == "RAG Debug"
        for child in ast.walk(main_node)
    )


def test_chat_workspace_navigation_option_exists() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    main_node = function_node(module, "main")

    assert any(
        isinstance(child, ast.Constant) and child.value == "Chat Workspace"
        for child in ast.walk(main_node)
    )


def test_chat_workspace_uses_streamlit_chat_elements() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    chat_workspace = function_node(module, "render_chat_workspace")

    assert streamlit_calls(chat_workspace, "chat_input")
    assert streamlit_calls(function_node(module, "render_chat_workspace_message"), "chat_message")


def test_chat_workspace_widgets_have_unique_explicit_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    chat_functions = [
        function_node(module, "render_chat_workspace"),
        function_node(module, "render_chat_conversation_controls"),
        function_node(module, "render_chat_template_controls"),
    ]
    keys: list[str] = []
    missing_lines: list[int] = []
    for chat_function in chat_functions:
        for call in widget_calls(chat_function):
            key = key_value(call)
            if key is None:
                missing_lines.append(call.lineno)
            elif key != "dynamic":
                keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("chat_workspace_") for key in keys)


def test_chat_workspace_uses_required_session_state_keys() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    chat_source = ast.get_source_segment(source, function_node(module, "render_chat_workspace"))
    helper_source = ast.get_source_segment(source, function_node(module, "ensure_chat_workspace_conversation"))

    assert chat_source is not None
    assert helper_source is not None
    assert "CHAT_MESSAGES_KEY" in chat_source
    assert "CHAT_IN_PROGRESS_KEY" in chat_source
    assert "CHAT_ACTIVE_CONVERSATION_ID_KEY" in helper_source
    assert "initialize_chat_workspace_state(st.session_state)" in chat_source


def test_chat_workspace_calls_only_rag_service_for_answers() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    chat_workspace = function_node(module, "render_chat_workspace")
    chat_source = ast.get_source_segment(source, chat_workspace)

    assert chat_source is not None
    assert "rag_service.run(" in chat_source
    assert ".retrieve(" not in chat_source
    assert "OpenAI(" not in chat_source
    assert "index_all_documents(" not in chat_source
    assert "run_index_rebuild" not in chat_source


def test_chat_workspace_has_persistent_conversation_controls() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    controls_source = ast.get_source_segment(source, function_node(module, "render_chat_conversation_controls"))

    assert controls_source is not None
    assert "New Conversation" in controls_source
    assert "Select conversation" in controls_source
    assert "Rename selected conversation" in controls_source
    assert "Rename Conversation" in controls_source
    assert "Delete selected conversation" in controls_source
    assert "I understand this deletes only this conversation and its messages." in controls_source
    assert "Clear Messages for Current Conversation" in controls_source


def test_chat_workspace_has_template_selector_and_stable_template_keys() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    template_source = ast.get_source_segment(source, function_node(module, "render_chat_template_controls"))

    assert template_source is not None
    assert "Answer template" in template_source
    assert "chat_workspace_template_selector" in template_source
    assert 'key=f"chat_workspace_template_field_{selected_template.id}_{field.id}"' in template_source
    assert "Template details and optional context" in template_source


def test_chat_template_selection_requires_explicit_chat_submit() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    template_source = ast.get_source_segment(source, function_node(module, "render_chat_template_controls"))
    chat_source = ast.get_source_segment(source, function_node(module, "render_chat_workspace"))

    assert template_source is not None
    assert chat_source is not None
    assert "rag_service.run(" not in template_source
    assert "submitted_text = st.chat_input(" in chat_source
    assert "build_template_request_for_submission(selected_template, cleaned_question)" in chat_source


def test_chat_workspace_history_selection_does_not_call_rag() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    controls_source = ast.get_source_segment(source, function_node(module, "render_chat_conversation_controls"))

    assert controls_source is not None
    assert "rag_service.run(" not in controls_source
    assert ".retrieve(" not in controls_source
    assert "OpenAI(" not in controls_source


def test_app_contains_no_direct_chat_sql() -> None:
    source = APP_PATH.read_text(encoding="utf-8")

    assert "SELECT " not in source
    assert "INSERT INTO chat_" not in source
    assert "UPDATE chat_" not in source
    assert "DELETE FROM chat_" not in source


def test_chat_workspace_rejects_blank_before_rag_call() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    chat_source = ast.get_source_segment(source, function_node(module, "render_chat_workspace"))

    assert chat_source is not None
    assert "normalize_chat_question(submitted_text)" in chat_source
    assert chat_source.index("normalize_chat_question(submitted_text)") < chat_source.index("rag_service.run(")


def test_chat_workspace_passes_generation_model_to_rag_request() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    chat_source = ast.get_source_segment(source, function_node(module, "render_chat_workspace"))

    assert chat_source is not None
    assert "RAGRequest(query=template_request.rag_query, model=default_model)" in chat_source


def test_normal_chat_input_remains_available() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    chat_source = ast.get_source_segment(source, function_node(module, "render_chat_workspace"))

    assert chat_source is not None
    assert "st.chat_input(" in chat_source
    assert "Ask a grounded question about your indexed documents" in chat_source


def test_product_comparison_navigation_option_exists() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    main_node = function_node(module, "main")

    assert any(isinstance(child, ast.Constant) and child.value == "Product Comparison" for child in ast.walk(main_node))


def test_customer_projects_navigation_option_exists() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    main_node = function_node(module, "main")

    assert any(isinstance(child, ast.Constant) and child.value == "Customer Projects" for child in ast.walk(main_node))


def test_customer_projects_widgets_have_explicit_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    functions = [
        function_node(module, "render_customer_projects_workspace"),
        function_node(module, "render_customer_create_form"),
        function_node(module, "render_customer_edit_delete_controls"),
        function_node(module, "render_project_create_form"),
        function_node(module, "render_project_overview_controls"),
        function_node(module, "render_project_profile_controls"),
        function_node(module, "render_project_link_controls"),
        function_node(module, "render_project_notes_controls"),
        function_node(module, "render_project_action_controls"),
        function_node(module, "render_project_export_controls"),
        function_node(module, "render_customer_communication_drafts"),
        function_node(module, "render_communication_generation_controls"),
        function_node(module, "render_manual_communication_draft_controls"),
        function_node(module, "render_existing_communication_draft_controls"),
        function_node(module, "render_communication_draft_actions"),
    ]
    keys: list[str] = []
    missing_lines: list[int] = []
    for function in functions:
        for call in widget_calls(function):
            key = key_value(call)
            if key is None:
                missing_lines.append(call.lineno)
            elif key != "dynamic":
                keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("customer_projects_") for key in keys)


def test_customer_projects_destructive_actions_require_confirmation() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    customer_delete = ast.get_source_segment(source, function_node(module, "render_customer_edit_delete_controls"))
    project_delete = ast.get_source_segment(source, function_node(module, "render_project_overview_controls"))

    assert customer_delete is not None
    assert project_delete is not None
    assert "I understand this deletes only this customer record" in customer_delete
    assert "disabled=not confirm" in customer_delete
    assert "I understand this will not delete linked conversations" in project_delete
    assert "disabled=not confirm" in project_delete


def test_customer_projects_ui_does_not_directly_call_sql_openai_rag_or_comparison_run() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    page_source = ast.get_source_segment(source, function_node(module, "render_customer_projects_workspace"))
    link_source = ast.get_source_segment(source, function_node(module, "render_project_link_controls"))

    assert page_source is not None
    assert link_source is not None
    combined = page_source + link_source
    assert "SELECT " not in combined
    assert "INSERT " not in combined
    assert "UPDATE " not in combined
    assert "DELETE " not in combined
    assert "OpenAI(" not in combined
    assert "rag_service.run(" not in combined
    assert "comparison_service.run(" not in combined
    assert "Compare Products" not in combined


def test_customer_project_export_controls_exist_and_are_local_only() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    export_source = ast.get_source_segment(source, function_node(module, "render_project_export_controls"))

    assert export_source is not None
    assert "Export Project Report" in export_source
    assert "Include contact details" in export_source
    assert "Include full linked conversation transcripts" in export_source
    assert "Download DOCX" in export_source
    assert "Download PDF" in export_source
    assert "Download Action Items CSV" in export_source
    assert "rag_service.run(" not in export_source
    assert "comparison_service.run(" not in export_source
    assert ".retrieve(" not in export_source
    assert "OpenAI(" not in export_source


def test_customer_communication_drafts_ui_exists_and_is_explicit() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    workspace_source = ast.get_source_segment(source, function_node(module, "render_customer_communication_drafts"))
    generation_source = ast.get_source_segment(source, function_node(module, "render_communication_generation_controls"))
    manual_source = ast.get_source_segment(source, function_node(module, "render_manual_communication_draft_controls"))

    assert workspace_source is not None
    assert generation_source is not None
    assert manual_source is not None
    assert "Customer Communication Drafts" in workspace_source
    assert "Context to be used" in generation_source
    assert "Generate Draft" in generation_source
    assert "Create Manual Draft" in manual_source
    assert "customer_projects_communication_last_generated_" in workspace_source
    assert "customer_projects_communication_last_generated_" in generation_source
    assert "communication_service.generate_draft(" in generation_source
    assert "rag_service.run(" not in generation_source
    assert ".retrieve(" not in generation_source
    assert "OpenAI(" not in generation_source


def test_customer_communication_draft_exports_and_delete_confirmation_exist() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    actions_source = ast.get_source_segment(source, function_node(module, "render_communication_draft_actions"))

    assert actions_source is not None
    assert "Download Draft TXT" in actions_source
    assert "Download Draft DOCX" in actions_source
    assert "Include evidence appendix in draft exports" in actions_source
    assert "I understand this deletes only this draft" in actions_source
    assert "disabled=not confirm" in actions_source


def test_product_comparison_widgets_and_session_keys_exist() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    page_source = ast.get_source_segment(source, function_node(module, "render_product_comparison_workspace"))
    form_source = ast.get_source_segment(source, function_node(module, "render_product_comparison_form"))
    save_source = ast.get_source_segment(source, function_node(module, "render_save_comparison_to_chat"))

    assert page_source is not None
    assert form_source is not None
    assert save_source is not None
    assert "product_comparison_in_progress" in page_source
    assert "product_comparison_last_result" in page_source
    assert "product_comparison_last_error" in page_source
    assert "Compare Products" in page_source
    assert "product_comparison_compare_button" in page_source
    assert all(f"Product {index}" in form_source for index in range(1, 5))
    assert "Comparison criteria" in form_source
    assert "product_comparison_selected_criteria" in form_source
    assert "Save Comparison to Conversation" in save_source


def test_product_comparison_widgets_have_explicit_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    functions = [
        function_node(module, "render_product_comparison_workspace"),
        function_node(module, "render_product_comparison_form"),
        function_node(module, "render_save_comparison_to_chat"),
        function_node(module, "render_comparison_export_controls"),
        function_node(module, "render_saved_comparison_exports"),
    ]
    keys: list[str] = []
    missing_lines: list[int] = []
    for function in functions:
        for call in widget_calls(function):
            key = key_value(call)
            if key is None:
                missing_lines.append(call.lineno)
            elif key != "dynamic":
                keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("product_comparison_") for key in keys)


def test_product_comparison_no_automatic_execution_and_rag_authoritative() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    page_source = ast.get_source_segment(source, function_node(module, "render_product_comparison_workspace"))
    form_source = ast.get_source_segment(source, function_node(module, "render_product_comparison_form"))

    assert page_source is not None
    assert form_source is not None
    assert "comparison_service.run(request, model=default_model)" in page_source
    assert "comparison_service.run(" not in form_source
    assert "rag_service.run(" not in page_source
    assert ".retrieve(" not in page_source
    assert "OpenAI(" not in page_source


def test_product_comparison_export_controls_exist_and_are_local_only() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    result_source = ast.get_source_segment(source, function_node(module, "render_product_comparison_result"))
    export_source = ast.get_source_segment(source, function_node(module, "render_comparison_export_controls"))
    saved_source = ast.get_source_segment(source, function_node(module, "render_saved_comparison_exports"))

    assert result_source is not None
    assert export_source is not None
    assert saved_source is not None
    assert "Export Comparison" in export_source
    assert "Download DOCX" in export_source
    assert "Download PDF" in export_source
    assert "Download CSV" in export_source
    assert "_download_docx" in export_source
    assert "_download_pdf" in export_source
    assert "_download_csv" in export_source
    assert "from_result(result)" in result_source
    assert "from_chat_message(selected_message)" in saved_source
    assert "comparison_service.run(" not in export_source
    assert "rag_service.run(" not in export_source
    assert ".retrieve(" not in export_source
    assert "OpenAI(" not in export_source


def test_rag_debug_widgets_have_unique_explicit_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    rag_debug = function_node(module, "render_rag_debug")
    keys: list[str] = []
    missing_lines: list[int] = []
    for call in widget_calls(rag_debug):
        key = key_value(call)
        if key is None:
            missing_lines.append(call.lineno)
        elif key != "dynamic":
            keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("rag_debug_") for key in keys)


def test_rag_debug_uses_form_and_visible_submit_button() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    rag_debug = function_node(module, "render_rag_debug")
    forms = streamlit_calls(rag_debug, "form")
    submit_buttons = streamlit_calls(rag_debug, "form_submit_button")

    assert any(constant_arg(form) == "rag_debug_form" for form in forms)
    assert any(constant_arg(button) == "Run Grounded RAG" for button in submit_buttons)


def test_rag_debug_default_values_are_present() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    rag_debug = function_node(module, "render_rag_debug")
    expected_defaults = {5, 20, 12000, 1200, 0.0, 0.1, True}
    found_defaults: set[object] = set()
    for call in widget_calls(rag_debug):
        for keyword in call.keywords:
            if keyword.arg == "value" and isinstance(keyword.value, ast.Constant):
                found_defaults.add(keyword.value.value)

    assert expected_defaults.issubset(found_defaults)


def test_rag_service_run_depends_on_submitted() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    rag_debug = function_node(module, "render_rag_debug")
    submitted_blocks = [
        node
        for node in ast.walk(rag_debug)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "submitted"
    ]

    assert submitted_blocks
    assert any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "run"
        and isinstance(child.func.value, ast.Name)
        and child.func.value.id == "rag_service"
        for block in submitted_blocks
        for child in ast.walk(block)
    )


def test_rag_debug_session_state_keys_are_used() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    rag_debug = function_node(module, "render_rag_debug")
    keys = [
        child.slice.value
        for child in ast.walk(rag_debug)
        if isinstance(child, ast.Subscript)
        and isinstance(child.value, ast.Attribute)
        and child.value.attr == "session_state"
        and isinstance(child.slice, ast.Constant)
        and isinstance(child.slice.value, str)
    ]

    assert "rag_debug_last_result" in keys
    assert "rag_debug_last_request" in keys
    assert "rag_debug_last_error" in keys


def test_rag_result_rendering_occurs_outside_form() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    rag_debug = function_node(module, "render_rag_debug")
    forms = [
        node
        for node in ast.walk(rag_debug)
        if isinstance(node, ast.With)
        and any(isinstance(item.context_expr, ast.Call) and constant_arg(item.context_expr) == "rag_debug_form" for item in node.items)
    ]
    render_calls = [
        child
        for child in ast.walk(rag_debug)
        if isinstance(child, ast.Call)
        and isinstance(child.func, ast.Name)
        and child.func.id == "render_rag_debug_result"
    ]

    assert forms
    assert render_calls
    assert all(call.lineno > (forms[0].end_lineno or forms[0].lineno) for call in render_calls)


def test_rag_debug_prompt_inspection_is_collapsed_by_default() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    prompt_inspection = function_node(module, "render_rag_prompt_inspection")
    expanders = streamlit_calls(prompt_inspection, "expander")
    assert expanders
    assert any(
        constant_arg(expander) == "Prompt Inspection"
        and any(
            keyword.arg == "expanded"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False
            for keyword in expander.keywords
        )
        for expander in expanders
    )


def test_rag_debug_avoids_raw_dictionary_dumps() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    rag_functions = [
        function_node(module, "render_rag_debug"),
        function_node(module, "render_rag_debug_result"),
        function_node(module, "render_rag_evidence"),
        function_node(module, "render_rag_diagnostics"),
        function_node(module, "render_rag_retrieval_results"),
        function_node(module, "render_rag_excluded_evidence"),
        function_node(module, "render_rag_prompt_inspection"),
    ]
    offenders: list[int] = []
    for rag_function in rag_functions:
        for child in ast.walk(rag_function):
            if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Attribute):
                continue
            if child.func.attr == "json" or (child.func.attr == "write" and child.args and isinstance(child.args[0], ast.Dict)):
                offenders.append(child.lineno)

    assert offenders == []


def test_rag_debug_ui_does_not_call_openai_directly() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    calls = [
        child
        for child in ast.walk(module)
        if isinstance(child, ast.Call)
        and (
            (isinstance(child.func, ast.Name) and child.func.id == "OpenAI")
            or (
                isinstance(child.func, ast.Attribute)
                and isinstance(child.func.value, ast.Name)
                and child.func.value.id == "OpenAI"
            )
        )
    ]

    assert calls == []


def test_streamlit_source_contains_no_deprecated_use_container_width() -> None:
    source = APP_PATH.read_text(encoding="utf-8")

    assert "use_container_width" not in source


def test_streamlit_source_contains_no_common_chinese_mojibake() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    mojibake_markers = ("Ã¨", "Ã¥", "Ã¦", "Ã§", "èƒ", "å‰", "æ–", "ç›", "èƒ¶ç²˜", "æ–‡æ¡£", "å‘é‡")

    assert not any(marker in source for marker in mojibake_markers)


def test_document_upload_uploader_accepts_multiple_pdfs_with_key() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    upload = function_node(module, "render_document_import")
    uploaders = streamlit_calls(upload, "file_uploader")

    assert uploaders
    uploader = uploaders[0]
    assert constant_arg(uploader) == "Select one or more PDF files"
    assert key_value(uploader) == "document_upload_files"
    assert any(
        keyword.arg == "accept_multiple_files"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in uploader.keywords
    )
    assert any(
        keyword.arg == "type"
        and isinstance(keyword.value, ast.List)
        and [item.value for item in keyword.value.elts if isinstance(item, ast.Constant)] == ["pdf"]
        for keyword in uploader.keywords
    )


def test_document_upload_import_is_gated_by_explicit_button() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    upload = function_node(module, "render_document_import")
    submitted_blocks = [
        node
        for node in ast.walk(upload)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Call)
        and isinstance(node.test.func, ast.Attribute)
        and node.test.func.attr == "button"
        and constant_arg(node.test) == "Import Documents"
    ]

    assert submitted_blocks
    assert key_value(submitted_blocks[0].test) == "document_upload_import_button"
    assert any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "import_batch"
        for child in ast.walk(submitted_blocks[0])
    )


def test_existing_document_library_sync_control_still_exists() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    document_library = function_node(module, "render_document_library")
    buttons = streamlit_calls(document_library, "button")

    assert any(constant_arg(button) == "Synchronize Document Library" for button in buttons)


def test_document_lifecycle_controls_have_stable_document_keys() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    lifecycle_controls = function_node(module, "render_document_lifecycle_controls")
    missing_lines: list[int] = []
    keys: list[str] = []

    for call in widget_calls(lifecycle_controls):
        key = key_value(call)
        if key is None:
            missing_lines.append(call.lineno)
        elif key != "dynamic":
            keys.append(key)

    assert missing_lines == []
    assert len(keys) == len(set(keys))
    assert all(key.startswith("document_lifecycle_") for key in keys)


def test_delete_uploaded_document_requires_explicit_confirmation() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    lifecycle_controls = function_node(module, "render_document_lifecycle_controls")
    lifecycle_source = ast.get_source_segment(source, lifecycle_controls)

    assert lifecycle_source is not None
    assert "I understand this will permanently delete the uploaded PDF." in lifecycle_source
    assert "disabled=not confirm" in lifecycle_source
    assert "Delete Uploaded Document" in lifecycle_source


def test_delete_success_synchronizes_library_once_inside_button_flow() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    lifecycle_controls = function_node(module, "render_document_lifecycle_controls")
    lifecycle_source = ast.get_source_segment(source, lifecycle_controls)

    assert lifecycle_source is not None
    assert lifecycle_source.count("document_service.synchronize()") == 1
    assert "if st.button(" in lifecycle_source
    assert "lifecycle_service.delete_uploaded_document(document)" in lifecycle_source


def test_non_uploaded_delete_restriction_message_exists() -> None:
    source = APP_PATH.read_text(encoding="utf-8")

    assert "Only documents imported through the upload interface can be deleted here." in source


def test_index_status_indicator_is_shown_on_document_library_and_vector_index() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    document_library = function_node(module, "render_document_library")
    vector_index = function_node(module, "render_vector_index")

    assert any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Name)
        and child.func.id == "render_index_status_indicator"
        for child in ast.walk(document_library)
    )
    assert any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Name)
        and child.func.id == "render_index_status_indicator"
        for child in ast.walk(vector_index)
    )


def test_upload_success_marks_index_stale_once_per_batch() -> None:
    module = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    upload = function_node(module, "render_document_import")
    stale_calls = [
        child
        for child in ast.walk(upload)
        if isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "mark_index_stale"
    ]

    assert len(stale_calls) == 1
    assert constant_arg(stale_calls[0]) == "documents_uploaded"


def test_manual_sync_marks_stale_only_when_library_changed() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    document_library = function_node(module, "render_document_library")
    library_source = ast.get_source_segment(source, document_library)

    assert library_source is not None
    assert "summary.added > 0 or summary.changed > 0 or summary.missing > 0" in library_source
    assert 'mark_index_stale("library_synchronized_with_changes")' in library_source


def test_vector_index_successful_build_marks_fresh() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    vector_index = function_node(module, "render_vector_index")
    vector_source = ast.get_source_segment(source, vector_index)

    assert vector_source is not None
    assert "run_index_rebuild_with_session_guard(rebuild_service)" in vector_source
    assert "index_service.index_all_documents()" not in vector_source
    assert "index_state_service.mark_index_fresh()" not in vector_source


def test_vector_index_static_ui_mentions_staging_and_preserved_active_index() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    result_source = ast.get_source_segment(source, function_node(module, "render_index_rebuild_result"))
    guard_source = ast.get_source_segment(source, function_node(module, "run_index_rebuild_with_session_guard"))

    assert result_source is not None
    assert guard_source is not None
    assert "staging activation" in result_source
    assert "previous active index was preserved" in result_source
    assert "staging collection" in result_source
    assert "Activated generation" in result_source
    assert "Post-activation cleanup warning" in result_source
    assert "completed from staging" in guard_source


def test_document_library_contains_explicit_rebuild_control() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    document_library = function_node(module, "render_document_library")
    library_source = ast.get_source_segment(source, document_library)

    assert library_source is not None
    assert "render_index_rebuild_shortcut(rebuild_service, index_status, \"document_library\")" in library_source


def test_rebuild_action_has_stable_key_and_in_progress_guard() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    action = function_node(module, "render_index_rebuild_action")
    action_source = ast.get_source_segment(source, action)

    assert action_source is not None
    assert 'key=f"{key_prefix}_index_rebuild_button"' in action_source
    assert "index_rebuild_in_progress" in action_source
    assert "disabled=in_progress" in action_source


def test_rebuild_session_guard_clears_flag_in_finally_and_stores_result() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    guard = function_node(module, "run_index_rebuild_with_session_guard")
    guard_source = ast.get_source_segment(source, guard)

    assert guard_source is not None
    assert 'st.session_state["index_rebuild_in_progress"] = True' in guard_source
    assert 'st.session_state["index_rebuild_last_result"] = result' in guard_source
    assert "finally:" in guard_source
    assert 'st.session_state["index_rebuild_in_progress"] = False' in guard_source


def test_rebuild_is_not_automatic_after_upload_or_lifecycle_actions() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    module = ast.parse(source)
    upload = ast.get_source_segment(source, function_node(module, "render_document_import"))
    lifecycle = ast.get_source_segment(source, function_node(module, "render_document_lifecycle_controls"))

    assert upload is not None
    assert lifecycle is not None
    assert "rebuild(" not in upload
    assert "run_index_rebuild" not in upload
    assert "rebuild(" not in lifecycle
    assert "run_index_rebuild" not in lifecycle
