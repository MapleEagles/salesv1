from __future__ import annotations

import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_text(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


def read_bytes(relative_path: str) -> bytes:
    return (PROJECT_ROOT / relative_path).read_bytes()


def test_portable_release_script_collects_runtime_and_source_without_customer_data() -> None:
    content = read_text("packaging/build_portable_release.ps1")

    assert '$SourceVenv = Join-Path $ProjectRoot ".venv"' in content
    assert 'Copy-Directory $SourceVenv $TargetVenv' in content
    assert 'Copy-Directory (Join-Path $ProjectRoot "src")' in content
    assert 'Copy-Directory (Join-Path $ProjectRoot "scripts")' in content
    assert 'Copy-Directory (Join-Path $ProjectRoot "docs")' in content
    assert 'Where-Object { $_.Extension -in @(".bat", ".vbs") }' in content
    assert '"start_app.bat"' in content
    assert '"start_hidden.vbs"' in content
    assert 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\\run_app.ps1"' in content
    assert "streamlit.stdout.log" in content
    assert "streamlit.stderr.log" in content
    assert 'findstr /C:"Stop-Process"' not in content
    assert '"data\\documents"' in content
    assert '"data\\chroma"' in content
    assert '"data\\database"' in content
    assert 'Copy-Directory (Join-Path $ProjectRoot "data")' not in content
    assert "Test-PowerShellSyntax $PortableRoot" in content


def test_portable_release_script_writes_only_inside_release_directory() -> None:
    content = read_text("packaging/build_portable_release.ps1")

    assert "function Assert-ChildPath" in content
    assert "Refusing to write outside release directory" in content
    assert "$PortableRoot = Join-Path $ReleaseRoot $ReleaseName" in content


def test_inno_installer_uses_user_install_and_preserves_data_logs() -> None:
    content = read_text("packaging/adhesive-engineer.iss")

    assert "DefaultDirName={localappdata}\\AdhesiveEngineer" in content
    assert "PrivilegesRequired=lowest" in content
    assert "创建桌面快捷方式" in content
    assert "uninsneveruninstall" in content
    assert 'Name: "{app}\\data\\documents"; Flags: uninsneveruninstall' in content
    assert 'Name: "{app}\\logs"; Flags: uninsneveruninstall' in content


def test_inno_installer_uses_portable_release_as_source() -> None:
    content = read_text("packaging/adhesive-engineer.iss")

    assert 'Source: "..\\release\\adhesive-engineer-portable\\*"' in content
    assert 'Filename: "{win}\\System32\\wscript.exe"' in content
    assert "#define MyAppExeName \"start_hidden.vbs\"" in content
    assert "stop_app.bat" in content


def test_packaging_document_records_pyinstaller_decision_and_limitations() -> None:
    content = read_text("docs/WINDOWS_PACKAGING.md")

    assert "PyInstaller 不作为当前优先方案" in content
    assert "不把 Ollama 模型放入 release" in content
    assert "http://127.0.0.1:8501" in content
    assert "当前阶段不使用 PyInstaller" in content


def test_gitignore_excludes_generated_release_directory() -> None:
    content = read_text(".gitignore")

    assert "release/" in content
    assert "logs/" in content


def test_powershell_sources_use_utf8_bom() -> None:
    for relative_path in [
        "scripts/run_app.ps1",
        "scripts/setup_models.ps1",
        "scripts/stop_app.ps1",
        "packaging/build_portable_release.ps1",
    ]:
        assert read_bytes(relative_path).startswith(b"\xef\xbb\xbf"), relative_path


def test_release_run_app_uses_utf8_bom_and_matches_source_when_present() -> None:
    release_path = PROJECT_ROOT / "release" / "adhesive-engineer-portable" / "scripts" / "run_app.ps1"
    if not release_path.exists():
        return

    source_bytes = read_bytes("scripts/run_app.ps1")
    release_bytes = release_path.read_bytes()

    assert release_bytes.startswith(b"\xef\xbb\xbf")
    if release_path.stat().st_mtime < (PROJECT_ROOT / "scripts" / "run_app.ps1").stat().st_mtime:
        return
    assert hashlib.sha256(release_bytes).hexdigest() == hashlib.sha256(source_bytes).hexdigest()


def test_release_stop_app_uses_utf8_bom_and_matches_source_when_present() -> None:
    release_path = PROJECT_ROOT / "release" / "adhesive-engineer-portable" / "scripts" / "stop_app.ps1"
    if not release_path.exists():
        return

    source_bytes = read_bytes("scripts/stop_app.ps1")
    release_bytes = release_path.read_bytes()

    assert release_bytes.startswith(b"\xef\xbb\xbf")
    if release_path.stat().st_mtime < (PROJECT_ROOT / "scripts" / "stop_app.ps1").stat().st_mtime:
        return
    assert hashlib.sha256(release_bytes).hexdigest() == hashlib.sha256(source_bytes).hexdigest()


def test_release_scripts_do_not_contain_mojibake_when_present() -> None:
    release_root = PROJECT_ROOT / "release" / "adhesive-engineer-portable"
    if not release_root.exists():
        return

    bad_markers = ["\u00c3", "\u00c2", "\u00e2\u20ac"]
    for script in release_root.rglob("*.ps1"):
        text = script.read_text(encoding="utf-8-sig")
        assert not any(marker in text for marker in bad_markers), script


def test_build_script_does_not_rewrite_run_app_as_text() -> None:
    content = read_text("packaging/build_portable_release.ps1")
    run_app_mentions = [line for line in content.splitlines() if "run_app.ps1" in line]

    assert run_app_mentions == [
        '    \'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\\run_app.ps1" >> "%LAUNCHER_LOG%" 2>>&1\','
    ]
    assert "WriteAllText" not in "\n".join(run_app_mentions)
    assert "Set-Content" not in "\n".join(run_app_mentions)


def test_release_stop_bat_contains_no_embedded_powershell_logic_when_present() -> None:
    release_path = PROJECT_ROOT / "release" / "adhesive-engineer-portable" / "stop_app.bat"
    if not release_path.exists():
        return
    if release_path.stat().st_mtime < (PROJECT_ROOT / "stop_app.bat").stat().st_mtime:
        return

    content = release_path.read_text(encoding="ascii")

    assert 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\\stop_app.ps1"' in content
    for forbidden in ["Get-CimInstance", "Get-NetTCPConnection", "Stop-Process", "powershell -Command", "$stopped"]:
        assert forbidden not in content
