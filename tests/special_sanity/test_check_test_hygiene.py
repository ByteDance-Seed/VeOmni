"""Unit tests for `tests/special_sanity/check_test_hygiene.py`."""

from __future__ import annotations

from pathlib import Path

from tests.special_sanity.check_test_hygiene import check_file


def test_new_cpu_test_requires_real_launch_plan_declaration(tmp_path: Path) -> None:
    p = tmp_path / "tests" / "utils" / "test_sample.py"
    p.parent.mkdir(parents=True)
    # A comment or unused import must NOT bypass the launch_plan check
    p.write_text(
        "# launch_plan comment\n"
        "from scripts.ci.accelerator.launch_plan import LaunchSpec\n"
        "def test_ok():\n    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )

    errs = check_file(tmp_path, "tests/utils/test_sample.py", is_new=True)
    assert any("launch_plan" in e for e in errs)

    p.write_text(
        "import pytest\n"
        "from scripts.ci.accelerator.launch_plan import LaunchSpec\n"
        "pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device='cpu'))\n"
        "def test_ok():\n    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    assert check_file(tmp_path, "tests/utils/test_sample.py", is_new=True) == []


def test_bans_importlib_scripts_sys_modules_and_local_skips(tmp_path: Path) -> None:
    p = tmp_path / "tests" / "data" / "test_bad.py"
    p.parent.mkdir(parents=True)
    p.write_text(
        "import importlib.util, os, sys, pytest\n"
        "from scripts.ci.accelerator.launch_plan import LaunchSpec\n"
        "pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device='cpu'))\n"
        "spec = importlib.util.spec_from_file_location('s', 'scripts/multimodal/foo.py')\n"
        "sys.modules['fake_mod'] = object()\n"
        "@pytest.mark.skipif(not os.environ.get('MODEL_PATH'), reason='local only')\n"
        "def test_local(): pass\n",
        encoding="utf-8",
    )
    errs = check_file(tmp_path, "tests/data/test_bad.py", is_new=True)
    assert any("spec_from_file_location" in e for e in errs)
    assert any("sys.modules" in e for e in errs)
    assert any("MODEL_PATH" in e for e in errs)
