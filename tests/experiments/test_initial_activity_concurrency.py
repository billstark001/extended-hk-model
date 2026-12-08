"""The standalone collector follows the shared concurrency and path contracts."""
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from experiments.paper.main_scan.initial_activity import run


def invoke(monkeypatch, output, micro, flags=()):
    monkeypatch.setattr(sys, "argv", ["initial_activity.run", "--repeats", "2", "--design", "default",
                                     "--output", str(output), "--micro-source", str(micro), *flags])
    run.main()


@pytest.mark.parametrize("value", [None, "1", "12", "64", "257"])
def test_collector_passes_unbounded_concurrency_to_native_process_thread_pool(tmp_path, monkeypatch, value):
    micro, output = tmp_path / "micro source", tmp_path / "output"
    micro.mkdir()
    pool_sizes, submitted = [], []

    class RecordingPool(ThreadPoolExecutor):
        def __init__(self, *, max_workers):
            pool_sizes.append(max_workers)
            super().__init__(max_workers=max_workers)

    def build(directory, source, *, base):
        assert source == micro.resolve() and base == output.resolve()
        binary = directory / "collector"
        binary.write_bytes(b"CLI fixture only; no native computation")
        return binary, {"micro_source": "../micro source"}

    def cell(binary, row, repeats, payload):
        assert repeats == 2 and threading.get_ident() != threading.main_thread().ident
        submitted.append(row)
        target = payload / "cell.json.gz"
        target.write_bytes(b"isolated CLI fixture")
        return run.key(row), {"fixture": True}, {"path": str(target), "sha256": run.sha(target), "elapsed_seconds": 0.0}

    monkeypatch.setattr(run, "ThreadPoolExecutor", RecordingPool)
    monkeypatch.setattr(run, "build_collector", build)
    monkeypatch.setattr(run, "run_cell", cell)
    monkeypatch.setattr(run, "validate", lambda data, cells, repeats: {"cli_fixture": True})
    monkeypatch.setattr(run, "summarize", lambda row, data, repeats: [{"metric": "h", "mean": 0.2}])
    invoke(monkeypatch, output, micro, () if value is None else ("--concurrency", value))
    assert pool_sizes == [4 if value is None else int(value)]
    assert submitted == [row for row in run.design() if row["column"] == "epsilon" and row["scale"] == 1 and row["epsilon"] == 0.45]
    with (output / "seeds.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {"repeat": str(index), "seed1": f"0x{run.SEED1 + index:016x}", "seed2": f"0x{run.SEED2 + index:016x}"}
            for index in range(2)
        ]
    receipt = json.loads((output / "provenance.json").read_text())
    assert receipt["path_base"] == "manifest-directory"
    assert receipt["binding"]["micro_source"] == "../micro source"
    assert receipt["payloads"][run.key(submitted[0])]["path"] == "records/cell.json.gz"
    assert not Path(receipt["payloads"][run.key(submitted[0])]["path"]).is_absolute()


@pytest.mark.parametrize("flags", [("--workers", "12"), ("--concurrency", "0"), ("--concurrency", "-1"),
                                   ("--concurrency", "true"), ("--concurrency", "1.5")])
def test_invalid_or_retired_concurrency_is_rejected_before_build_or_output(tmp_path, monkeypatch, flags):
    output = tmp_path / "unused output"
    monkeypatch.setattr(run, "build_collector", lambda *args, **kwargs: pytest.fail("invalid CLI reached native build"))
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, output, tmp_path / "missing source", flags)
    assert error.value.code == 2
    assert not output.exists()


def test_collector_help_uses_only_canonical_flag(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["initial_activity.run", "--help"])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--concurrency" in help_text and "--workers" not in help_text


def test_concurrency_flag_does_not_rewrite_completed_calibration(tmp_path, monkeypatch):
    output = tmp_path / "completed"
    output.mkdir()
    receipt = output / "provenance.json"
    receipt.write_bytes(b"frozen calibration receipt")
    monkeypatch.setattr(run, "build_collector", lambda *args, **kwargs: pytest.fail("completed output reached native build"))
    with pytest.raises(ValueError, match="new output directory"):
        invoke(monkeypatch, output, tmp_path / "micro", ("--concurrency", "12"))
    assert receipt.read_bytes() == b"frozen calibration receipt"
