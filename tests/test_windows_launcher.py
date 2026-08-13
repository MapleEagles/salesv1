from __future__ import annotations

from pathlib import Path

import scripts.health_check as health_check


PROJECT_ROOT = Path(__file__).resolve().parents[1]
START_CN_BAT = "\u542f\u52a8\u80f6\u7c98\u5242\u5de5\u7a0b\u5e08.bat"
START_CN_VBS = "\u542f\u52a8\u80f6\u7c98\u5242\u5de5\u7a0b\u5e08.vbs"
STOP_CN_BAT = "\u505c\u6b62\u80f6\u7c98\u5242\u5de5\u7a0b\u5e08.bat"


class FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def read_project_file(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


def test_health_check_accepts_ollama_http_without_path(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PATH", "")

    def fake_urlopen(url: str, timeout: float) -> FakeResponse:
        assert url == "http://127.0.0.1:11434/api/tags"
        return FakeResponse(b'{"models":[{"name":"qwen3:14b"},{"name":"bge-m3:latest"}]}')

    monkeypatch.setattr(health_check, "urlopen", fake_urlopen)
    failures: list[str] = []
    reporter = health_check.HealthReporter(tmp_path / "health_check.log")

    tags = health_check.check_ollama_service("http://127.0.0.1:11434", failures, reporter)
    assert tags is not None

    health_check.check_required_models(tags, failures, reporter)

    assert failures == []
    assert any("qwen3:14b" in line and "bge-m3:latest" in line for line in reporter.lines)


def test_health_check_log_is_written(tmp_path) -> None:
    log_path = tmp_path / "logs" / "health_check.log"
    reporter = health_check.HealthReporter(log_path)

    reporter.write("health check log test")
    reporter.flush()

    assert log_path.read_text(encoding="utf-8") == "health check log test\n"


def test_health_check_reports_streamlit_port_without_failure(monkeypatch, tmp_path) -> None:
    class FakeSocket:
        def __enter__(self) -> "FakeSocket":
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

    def fake_create_connection(address: tuple[str, int], timeout: float) -> FakeSocket:
        assert address == ("127.0.0.1", 8501)
        return FakeSocket()

    monkeypatch.setattr(health_check.socket, "create_connection", fake_create_connection)
    reporter = health_check.HealthReporter(tmp_path / "health_check.log")

    health_check.check_streamlit_port(reporter)

    assert any("8501" in line for line in reporter.lines)


def test_run_app_locates_ollama_without_path_and_can_start_service() -> None:
    content = read_project_file("scripts/run_app.ps1")

    assert "function Find-OllamaExecutable" in content
    assert "%LOCALAPPDATA%" not in content
    assert "Programs\\Ollama\\ollama.exe" in content
    assert "C:\\Program Files\\Ollama\\ollama.exe" in content
    assert "Get-Command ollama" in content
    assert "Start-Process -FilePath $OllamaExe" in content
    assert "Wait-HttpOk $OllamaTagsUrl 30" in content


def test_run_app_checks_required_models_and_allows_download() -> None:
    content = read_project_file("scripts/run_app.ps1")

    assert '$RequiredOllamaModels = @("qwen3:14b", "bge-m3:latest")' in content
    assert "function Ensure-OllamaModels" in content
    assert "Read-Host" in content
    assert "scripts\\setup_models.ps1" in content
    assert "Ensure-OllamaService\nEnsure-OllamaModels" in content


def test_run_app_does_not_duplicate_streamlit_when_8501_is_running() -> None:
    content = read_project_file("scripts/run_app.ps1")

    existing_app_check = content.index("if (Test-ProjectStreamlitRunning)")
    other_app_check = content.index("if (Test-Port8501Occupied)")
    streamlit_start = content.index("$StreamlitProcess = Start-StreamlitProcess")

    assert existing_app_check < streamlit_start
    assert other_app_check < streamlit_start
    assert "Get-NetTCPConnection -LocalPort 8501" in content
    assert "netstat -ano -p tcp" in content
    assert "$CommandLine.Contains($ProjectRoot)" in content
    assert "Open-AppBrowser" in content
    assert '"--server.address"' in content
    assert '"127.0.0.1"' in content
    assert '"--server.port"' in content
    assert '"8501"' in content
    assert '"--server.headless"' in content
    assert '"true"' in content


def test_run_app_start_process_uses_absolute_paths_and_split_logs() -> None:
    content = read_project_file("scripts/run_app.ps1")

    assert '$PythonExe = Join-Path $ProjectRoot ".venv\\Scripts\\python.exe"' in content
    assert '$AppPath = Join-Path $ProjectRoot "app.py"' in content
    assert '$LogDir = Join-Path $ProjectRoot "logs"' in content
    assert '$StdoutLog = Join-Path $LogDir "streamlit.stdout.log"' in content
    assert '$StderrLog = Join-Path $LogDir "streamlit.stderr.log"' in content
    assert '$StreamlitArgs = @(' in content
    assert "$StreamlitArgumentLine = ConvertTo-ProcessArgumentLine $StreamlitArgs" in content
    assert "-FilePath $PythonExe" in content
    assert "-ArgumentList $StreamlitArgumentLine" in content
    assert "-WorkingDirectory $ProjectRoot" in content
    assert "-RedirectStandardOutput $StdoutLog" in content
    assert "-RedirectStandardError $StderrLog" in content
    assert "-PassThru" in content
    assert "-WindowStyle Hidden" in content


def test_run_app_detects_early_exit_timeout_and_writes_pid() -> None:
    content = read_project_file("scripts/run_app.ps1")

    assert "Start-Sleep -Milliseconds 500" in content
    assert "$Process.HasExited" in content
    assert "Streamlit 进程提前退出" in content
    assert "Write-StreamlitLogTail" in content
    assert "Streamlit 启动超时，30 秒内未监听 8501" in content
    assert "Start-Sleep -Seconds 1" in content
    assert "Streamlit 进程在监听后立即退出" in content
    assert "Streamlit 端口未稳定监听" in content
    assert '[System.IO.File]::WriteAllText($PidFile, [string]$Process.Id' in content
    assert 'streamlit.pid' in content


def test_run_app_normalizes_duplicate_path_environment_before_start_process() -> None:
    content = read_project_file("scripts/run_app.ps1")

    assert "function Normalize-ProcessPathEnvironment" in content
    assert '[System.Environment]::GetEnvironmentVariables("Process")' in content
    assert '[System.Environment]::SetEnvironmentVariable("PATH", $null, "Process")' in content
    normalize_call = content.index("Normalize-ProcessPathEnvironment")
    start_process = content.index("$Process = Start-Process")
    assert normalize_call < start_process


def test_run_app_quotes_argument_line_for_paths_with_spaces() -> None:
    content = read_project_file("scripts/run_app.ps1")

    assert "function ConvertTo-ProcessArgumentLine" in content
    assert '$EscapedArgument -match "\\s"' in content
    assert '$EscapedArguments += \'"\' + $EscapedArgument + \'"\'' in content


def test_launchers_quote_paths_with_spaces() -> None:
    bat = read_project_file("start_app.bat")
    chinese_bat = read_project_file(START_CN_BAT)
    vbs = read_project_file(START_CN_VBS)

    assert 'set "PROJECT_ROOT=%~dp0"' in bat
    assert '"%~dp0scripts\\run_app.ps1"' in bat
    assert 'call "%~dp0start_app.bat"' in chinese_bat
    assert 'batPath = fso.BuildPath(scriptDir, "start_app.bat")' in vbs
    assert '"""" & batPath & """"' in vbs


def test_only_run_app_opens_browser_url() -> None:
    run_app = read_project_file("scripts/run_app.ps1")
    launcher_files = [
        "start_app.bat",
        START_CN_BAT,
        "start_hidden.vbs",
        START_CN_VBS,
        "stop_app.bat",
        STOP_CN_BAT,
    ]

    assert run_app.count("Start-Process $AppUrl") == 1
    assert "function Open-AppBrowser" in run_app

    for relative_path in launcher_files:
        content = read_project_file(relative_path)
        lowered = content.lower()
        assert "start http" not in lowered
        assert "shellexecute" not in lowered
        assert "explorer.exe" not in lowered
        assert "http://127.0.0.1:8501" not in lowered


def test_browser_open_happens_once_per_startup_path() -> None:
    content = read_project_file("scripts/run_app.ps1")

    assert content.count("Start-Process $AppUrl") == 1
    assert content.count("Open-AppBrowser") == 3
    existing_branch = content.index("if (Test-ProjectStreamlitRunning)")
    start_branch = content.index("$StreamlitProcess = Start-StreamlitProcess")
    first_open = content.index("Open-AppBrowser", existing_branch)
    second_open = content.index("Open-AppBrowser", start_branch)

    assert existing_branch < first_open < start_branch
    assert start_branch < second_open


def test_launcher_reports_failure_paths() -> None:
    launcher = read_project_file("start_app.bat")

    assert "Start failed" in launcher
    assert "LAUNCHER_LOG" in launcher
    assert "launcher.log" in launcher
    assert "health_check.log" in launcher
    assert "streamlit.stdout.log" in launcher
    assert "streamlit.stderr.log" in launcher
    assert "streamlit.log" not in launcher
    assert "pause" in launcher.lower()


def test_stop_launcher_only_targets_project_streamlit_processes() -> None:
    content = read_project_file("scripts/stop_app.ps1")

    assert "Get-NetTCPConnection -LocalPort $PortNumber" in content
    assert "$CommandLine.Contains($Root)" in content
    assert '$CommandLine.Contains("streamlit")' in content
    assert '$CommandLine.Contains("app.py")' in content
    assert "Stop-Process -Id $ProcessId" in content
    assert "ollama" not in content.lower()


def test_stop_bat_only_calls_stop_app_ps1() -> None:
    content = read_project_file("stop_app.bat")
    chinese_stop = read_project_file(STOP_CN_BAT)

    assert 'set "ROOT=%~dp0"' in content
    assert 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\\stop_app.ps1"' in content
    assert "Get-CimInstance" not in content
    assert "Get-NetTCPConnection" not in content
    assert "Stop-Process" not in content
    assert "powershell -Command" not in content
    assert "$stopped" not in content
    assert ".vbs" not in content.lower()
    assert 'call "%~dp0stop_app.bat"' in chinese_stop


def test_setup_models_locates_ollama_executable() -> None:
    content = read_project_file("scripts/setup_models.ps1")

    assert "function Find-OllamaExecutable" in content
    assert "Programs\\Ollama\\ollama.exe" in content
    assert "& $OllamaExe list" in content
    assert "& $OllamaExe pull $Model" in content


def test_launcher_call_graph_has_no_cycle_and_ends_at_run_app() -> None:
    start_app = read_project_file("start_app.bat")
    chinese_start = read_project_file(START_CN_BAT)
    start_hidden = read_project_file("start_hidden.vbs")
    chinese_vbs = read_project_file(START_CN_VBS)

    assert "call \"%~dp0start_app.bat\"" not in start_app
    assert START_CN_BAT not in start_app
    assert "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%~dp0scripts\\run_app.ps1\"" in start_app
    assert "call \"%~dp0start_app.bat\"" in chinese_start
    assert "powershell" not in chinese_start.lower()
    assert "start_app.bat" in start_hidden
    assert "start_app.bat" in chinese_vbs
    assert START_CN_BAT not in chinese_vbs
    assert ".vbs" not in start_app.lower()
    assert ".vbs" not in chinese_start.lower()
