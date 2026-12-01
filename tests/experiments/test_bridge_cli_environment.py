"""CLI resource limits preserve callers and inherited empty environment values."""

import json
import os
import subprocess
import sys

import pytest

from experiments.paper.reposting.natural_evolution import __main__ as cli, study


@pytest.mark.parametrize("action", ("status", "help", "invalid"))
def test_main_does_not_modify_its_callers_environment(monkeypatch, capsys, action):
    monkeypatch.setenv("GOMAXPROCS", "17")
    monkeypatch.setenv("GOTOOLCHAIN", "auto")
    monkeypatch.setattr(study, "status", lambda *args, **kwargs: {"fixture": True})
    before = dict(os.environ)
    if action == "status":
        assert cli.main(["status", "--study", "fixture"]) == 0
    else:
        with pytest.raises(SystemExit):
            cli.main(["--help"] if action == "help" else ["invalid"])
    assert dict(os.environ) == before
    capsys.readouterr()


def test_module_entry_preserves_empty_values_for_child_processes():
    script = """
import json, os, runpy, subprocess, sys
from experiments.paper.reposting.natural_evolution import study
study.status = lambda *args, **kwargs: {"fixture": True}
sys.argv = ["bridge", "status", "--study", "fixture"]
try:
    runpy.run_module("experiments.paper.reposting.natural_evolution", run_name="__main__")
except SystemExit as result:
    assert result.code == 0
probe = "import os; print('EHK_EMPTY_RUNTIME_TEST' in os.environ)"
present = subprocess.check_output([sys.executable, "-c", probe], text=True).strip()
print(json.dumps({"child_inherited_empty_value": present == "True", "gomaxprocs": os.environ.get("GOMAXPROCS")}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "EHK_EMPTY_RUNTIME_TEST": ""},
        text=True,
        capture_output=True,
        check=True,
    )
    receipt = json.loads(result.stdout.splitlines()[-1])
    assert receipt == {"child_inherited_empty_value": True, "gomaxprocs": "1"}
