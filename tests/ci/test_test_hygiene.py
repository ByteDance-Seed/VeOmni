# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU unit tests for scripts/ci/check_test_hygiene.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from scripts.ci.check_test_hygiene import check_file, main


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _write_test(tmp_path: Path, rel: str, content: str) -> Path:
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


@pytest.mark.parametrize(
    ("rel", "content", "expected_rules"),
    [
        (
            "tests/data/test_plain_cpu.py",
            "def test_math():\n    assert 1 + 1 == 2\n",
            {"unmarked-cpu-test"},
        ),
        (
            "tests/data/test_marked_cpu.py",
            "import pytest\n"
            "from scripts.ci.accelerator.launch_plan import LaunchSpec\n"
            'pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))\n'
            "def test_math():\n    assert 1 + 1 == 2\n",
            set(),
        ),
        (
            "tests/models/test_accel_file.py",
            "from veomni.utils.device import get_torch_device\n"
            "def test_device():\n    assert get_torch_device() is not None\n",
            set(),
        ),
        (
            "tests/e2e/test_e2e_runner.py",
            "def test_e2e_placeholder():\n    assert True\n",
            set(),
        ),
        (
            "tests/ops/test_bad_patterns.py",
            "import importlib.util\n"
            "import os\n"
            "import sys\n"
            "from unittest.mock import patch\n"
            "import pytest\n"
            "from torch.distributed.fsdp._fsdp_state import _get_fsdp_state\n"
            "from scripts.ci.accelerator.launch_plan import LaunchSpec\n"
            'pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))\n'
            'MY_MODEL_PATH: str = os.environ.get("MY_MODEL_PATH", "")\n'
            '@pytest.mark.skipif(not MY_MODEL_PATH, reason="local")\n'
            "def test_all_rules(monkeypatch):\n"
            '    sys.modules["fake"] = object()\n'
            '    monkeypatch.setitem(sys.modules, "fake2", object())\n'
            '    with patch.dict("sys.modules", {"fake3": object()}):\n'
            "        pass\n"
            '    script_path = "scripts/foo.py"\n'
            '    importlib.util.spec_from_file_location("s", script_path)\n'
            "    _ = _get_fsdp_state\n",
            {
                "sys-modules-mutation",
                "importlib-scripts-load",
                "private-framework-internals",
                "local-checkpoint-skip",
            },
        ),
        (
            "tests/ops/test_imperative_local_skip_and_import.py",
            "import os\n"
            "import pytest\n"
            "import torch.distributed.fsdp._fsdp_state as fsdp_state\n"
            "from scripts.ci.accelerator.launch_plan import LaunchSpec\n"
            'pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))\n'
            'LOCAL_CKPT_DIR = os.getenv("LOCAL_CKPT_DIR", "")\n'
            "def test_imperative():\n"
            "    if not LOCAL_CKPT_DIR:\n"
            '        pytest.skip("missing local ckpt")\n'
            "    assert fsdp_state is not None\n",
            {"local-checkpoint-skip", "private-framework-internals"},
        ),
        (
            "tests/ops/test_allowed_reads_and_ignores.py",
            "import importlib.util\n"
            "import os\n"
            "import sys\n"
            "import pytest\n"
            "from scripts.ci.accelerator.launch_plan import LaunchSpec\n"
            'pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))\n'
            'LOCAL_RANK = os.environ.get("LOCAL_RANK", "0")\n'
            'CI_MODEL_PATH = os.environ.get("CI_MODEL_PATH", "")\n'
            '@pytest.mark.skipif(LOCAL_RANK == "99" or not CI_MODEL_PATH, reason="ci")\n'
            "def test_safe(ds, tmp_path):\n"
            "    ds.skip(LOCAL_RANK)\n"
            '    importlib.util.spec_from_file_location("m", tmp_path / "mod.py")\n'
            '    _ = sys.modules.get("torch")\n'
            "    sys.modules.update(\n"
            '        {"ok": object()}\n'
            "    )  # test-hygiene: ignore[sys-modules-mutation]\n",
            set(),
        ),
    ],
)
def test_hygiene_rules(tmp_path: Path, rel: str, content: str, expected_rules: set[str]):
    path = _write_test(tmp_path, rel, content)
    got = {v.rule for v in check_file(path, repo_root=tmp_path, check_unmarked_cpu=True)}
    assert got == expected_rules


def test_diff_base_checks_modified_and_renamed_added_lines(tmp_path: Path):
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True)

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")

    legacy = _write_test(
        tmp_path,
        "tests/data/test_legacy.py",
        'import sys\ndef test_old():\n    sys.modules["legacy"] = object()\n    assert True\n',
    )
    git("add", ".")
    git("commit", "-m", "base")

    # Touching an unrelated line in a legacy file must not trigger historical violations.
    legacy.write_text(legacy.read_text(encoding="utf-8") + "\ndef test_clean_addition():\n    assert 2 == 2\n")
    git("add", ".")
    git("commit", "-m", "clean edit")
    assert main(["--repo-root", str(tmp_path), "--diff-base", "HEAD~1"]) == 0

    # Renaming a legacy file while adding a new violation must still fail.
    renamed = tmp_path / "tests/data/test_legacy_renamed.py"
    git("mv", "tests/data/test_legacy.py", "tests/data/test_legacy_renamed.py")
    renamed.write_text(
        renamed.read_text(encoding="utf-8") + 'def test_bad_addition():\n    sys.modules["new_bad"] = object()\n'
    )
    git("add", ".")
    git("commit", "-m", "rename with bad edit")
    assert main(["--repo-root", str(tmp_path), "--diff-base", "HEAD~1"]) == 1
