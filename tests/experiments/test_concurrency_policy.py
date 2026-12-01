"""One execution setting works above all former study-specific limits."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from common.experiments.execution import TaskAdapter, execute_tasks
from common.runtime.concurrency import parse_concurrency, validate_concurrency


@pytest.mark.parametrize('value', [1, 12, 16, 64, 257])
def test_concurrency_has_no_repository_upper_bound(value):
    assert validate_concurrency(value) == parse_concurrency(str(value)) == value


@pytest.mark.parametrize('value', [0, -1, True, False, 1.5, '12', None])
def test_api_rejects_non_positive_integer_concurrency(value):
    with pytest.raises(ValueError, match='positive integer'):
        validate_concurrency(value)


@pytest.mark.parametrize('value', ['0', '-1', 'true', '1.5', 'nan'])
def test_cli_rejects_non_positive_integer_concurrency(value):
    with pytest.raises(argparse.ArgumentTypeError, match='positive integer'):
        parse_concurrency(value)


@pytest.mark.parametrize('entry', ['variants', 'audit', 'dispatcher'])
def test_plan_only_accepts_twelve_and_rejects_the_retired_flag(entry, capsys):
    if entry == 'variants':
        from experiments.paper.sensitivity.recommender_variants.study import main
        prefix = ['--plan-only']
    elif entry == 'audit':
        from experiments.paper.validation.simulator_audit.__main__ import main
        prefix = ['--plan-only']
    else:
        from experiments.paper.run import main
        prefix = ['recommender_variants', '--plan-only']
    main([*prefix, '--concurrency', '12'])
    assert json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit) as error:
        main([*prefix, '--workers', '12'])
    assert error.value.code == 2


def test_theory_and_lifted_use_the_same_unbounded_cli(tmp_path):
    from experiments.paper_theory.__main__ import parser as theory_parser
    from experiments.paper_lifted.__main__ import parser as lifted_parser
    assert theory_parser().parse_args(['plan', '--concurrency', '64']).concurrency == 64
    assert lifted_parser().parse_args(['status', '--work-dir', str(tmp_path), '--concurrency', '64']).concurrency == 64


def test_scheduler_starts_twelve_real_child_processes_together():
    barrier = threading.Barrier(12, timeout=30)
    saved = {}

    def compute(task):
        command = [sys.executable, '-c',
                   'import os,sys; print(os.getpid(),flush=True); sys.stdin.read(1)']
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as process:
            try:
                pid = int(process.stdout.readline())
                barrier.wait()
                process.communicate('x', timeout=15)
                assert process.returncode == 0
                return pid
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()

    adapter = TaskAdapter(str, lambda task: False, compute,
                          lambda task, result: saved.__setitem__(task, result))
    execute_tasks(range(12), adapter, concurrency=12, progress=False)
    assert len(saved) == len(set(saved.values())) == 12


def test_runtime_and_experiment_apis_do_not_advertise_worker_aliases():
    root = Path(__file__).resolve().parents[2]
    for folder in ('src', 'experiments', 'tools'):
        for path in (root/folder).rglob('*.py'):
            if any(part in ('artifacts', 'archive', 'outputs', '__pycache__') for part in path.parts):
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names = [a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)]
                    assert 'workers' not in names, str(path)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
                    flags = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                    assert '--workers' not in flags, str(path)
