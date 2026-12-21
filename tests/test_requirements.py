"""requirements.txt must name the same packages run.bat installs (ISS-001, ISS-002).

The two files are the project's only installers. When they drift, one of them is a
lie: `pip install -r requirements.txt` produced an environment that could not run
the app, while double-clicking run.bat worked.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_bat_packages():
    """Package names run.bat installs through its :check_install helper."""
    text = (ROOT / "run.bat").read_text(encoding="utf-8", errors="replace")
    return {m.group(1).lower() for m in re.finditer(r"call :check_install[ \t]+(\S+)", text)}


def _requirements_packages():
    """Package names requirements.txt declares, versions stripped."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    names = {re.split(r"[<>=!~\[]", line.strip())[0].lower() for line in lines}
    return {n for n in names if n and not n.startswith("#")}


def test_requirements_matches_what_run_bat_installs():
    assert _requirements_packages() == _run_bat_packages()


def test_requirements_declares_nothing_the_app_never_imports():
    """ISS-002: google-cloud-vision was declared and never imported."""
    text = "\n".join(
        (ROOT / name).read_text(encoding="utf-8", errors="replace")
        for name in ("art_rag.py", "art_rag_mcp.py")
    )
    assert "google.cloud.vision" not in text
    assert "google-cloud-vision" not in _requirements_packages()