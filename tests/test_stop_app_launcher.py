from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STOP_CN_BAT = "\u505c\u6b62\u80f6\u7c98\u5242\u5de5\u7a0b\u5e08.bat"


def read_text(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8-sig")


def read_bytes(relative_path: str) -> bytes:
    return (PROJECT_ROOT / relative_path).read_bytes()


def test_no_listener_returns_success() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert 'if (@($CandidateProcessIds).Count -eq 0)' in content
    assert "8501 \u7aef\u53e3\u6ca1\u6709\u76d1\u542c\u8fdb\u7a0b" in content
    assert "return 0" in content


def test_current_project_streamlit_is_stopped() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert "function Test-IsCurrentProjectStreamlit" in content
    assert '$CommandLine.Contains("streamlit")' in content
    assert '$CommandLine.Contains("app.py")' in content
    assert "$CommandLine.Contains($Root)" in content
    assert "Stop-ProjectProcess $ProcessId" in content
    assert "Stop-Process -Id $ProcessId" in content


def test_other_streamlit_project_is_not_stopped() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert "跳过非本项目进程 PID" in content
    assert "$CommandLine.Contains($Root)" in content


def test_unrelated_python_is_not_stopped() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert '$CommandLine.Contains("streamlit")' in content
    assert '$CommandLine.Contains("app.py")' in content
    assert "$CommandLine.Contains($Root)" in content


def test_single_pid_uses_array_count_under_strict_mode() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert "Set-StrictMode -Version Latest" in content
    assert "@($CandidateProcessIds).Count" in content
    assert "@($StoppedProcessIds).Count" in content
    assert "@($RemainingStoppedIds).Count" in content


def test_multiple_pids_are_checked_individually() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert "foreach ($ProcessId in $CandidateProcessIds)" in content
    assert "$ProcessIds += [int]$Connection.OwningProcess" in content
    assert "netstat -ano -p tcp" in content
    assert '$ProcessIds += [int]$Matches["pid"]' in content
    assert "Sort-Object -Unique" in content


def test_command_line_read_failure_does_not_kill() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert "Get-ProcessInfoById $ProcessId" in content
    assert "Test-ProcessPathBelongsToProject $ProcessId $ProjectRoot" in content
    assert "跳过非本项目进程 PID" in content
    assert "$HadQueryError = $true" in content
    assert "continue" in content


def test_stop_process_failure_returns_nonzero() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert "$HadStopError = $true" in content
    assert "if ($HadStopError)" in content
    assert "return 1" in content


def test_pid_file_is_validated_before_stop_and_removed_after_success() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert '$PidFile = Join-Path (Join-Path $ProjectRoot "logs") "streamlit.pid"' in content
    assert "function Read-RecordedProcessId" in content
    assert "function Get-ValidatedRecordedProcessId" in content
    assert "Test-IsCurrentProjectStreamlit $ProcessInfo $ProjectRoot" in content
    assert "PID 文件中的进程不属于本项目" in content
    assert "Remove-PidFile" in content


def test_pid_file_fallback_to_port_scan_when_invalid() -> None:
    content = read_text("scripts/stop_app.ps1")

    assert "PID 文件中的进程无效或不可读取，将回退到端口扫描" in content
    assert "$CandidateProcessIds = @(Get-ListeningProcessIds $Port)" in content


def test_bat_only_calls_stop_app_ps1() -> None:
    content = read_text("stop_app.bat")

    assert 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\\stop_app.ps1"' in content
    for forbidden in ["Get-CimInstance", "Get-NetTCPConnection", "Stop-Process", "powershell -Command", "$stopped"]:
        assert forbidden not in content


def test_paths_with_spaces_are_quoted() -> None:
    content = read_text("stop_app.bat")
    chinese_stop = read_text(STOP_CN_BAT)

    assert 'set "ROOT=%~dp0"' in content
    assert '"%ROOT%scripts\\stop_app.ps1"' in content
    assert 'call "%~dp0stop_app.bat"' in chinese_stop


def test_stop_app_ps1_uses_utf8_bom() -> None:
    assert read_bytes("scripts/stop_app.ps1").startswith(b"\xef\xbb\xbf")
