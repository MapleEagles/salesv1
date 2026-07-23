from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_environment_check_script_exists_and_avoids_stale_python_path() -> None:
    script = PROJECT_ROOT / "scripts" / "check_environment.py"
    source = script.read_text(encoding="utf-8")

    assert script.exists()
    assert "AppData\\Local\\Programs\\Python\\Python311" not in source
    assert "OPENAI_API_KEY" not in source


def test_environment_check_script_runs_with_current_interpreter() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/check_environment.py"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Environment check passed." in result.stdout
    assert "OPENAI_API_KEY" not in result.stdout
