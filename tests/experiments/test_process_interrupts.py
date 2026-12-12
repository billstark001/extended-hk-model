"""Native interrupt exits cancel a batch instead of entering transport retry."""

import os
import subprocess
import sys
import threading
import time

import pytest

from common.runtime import process


INTERRUPT_CODES = (-2, -15, 130, 143, 3221225786, -1073741510)


@pytest.mark.parametrize("returncode", INTERRUPT_CODES)
@pytest.mark.parametrize("isolate_failures,attempts", [(True, 3), (True, 1), (False, 3)])
def test_native_interrupt_never_retries_or_launches_remaining_tasks(returncode, isolate_failures, attempts):
    calls, events = [], []

    def interrupted(task):
        calls.append(task)
        raise subprocess.CalledProcessError(returncode, ["native"])

    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        process.run_tasks(interrupted, [0, 1], 1, isolate_failures=isolate_failures,
                          attempts=attempts, event=lambda task, state, **kw: events.append(state))
    assert calls == [0]
    assert events == ["running"]


@pytest.mark.parametrize("transport", ["jsonl", "binary"])
def test_native_interrupt_translates_at_transport_boundary(tmp_path, transport):
    arguments = ("-c", "import os; os._exit(130)")
    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        if transport == "jsonl":
            process.run_jsonl(sys.executable, "", arguments=arguments)
        else:
            process.run_binary(sys.executable, "", tmp_path / "partial.bin", arguments=arguments)


@pytest.mark.skipif(os.name != "nt", reason="Windows native STATUS_CONTROL_C_EXIT boundary")
@pytest.mark.parametrize("transport", ["jsonl", "binary"])
def test_windows_native_ctrl_c_exit_cancels_transport_without_retry(tmp_path, transport):
    calls, events = [], []
    arguments = ("-c", "import ctypes; kernel = ctypes.windll.kernel32; "
                 "kernel.ExitProcess.argtypes = (ctypes.c_uint,); kernel.ExitProcess(0xC000013A)")

    def work(task):
        calls.append(task)
        if transport == "jsonl":
            return process.run_jsonl(sys.executable, "", arguments=arguments)
        return process.run_binary(sys.executable, "", tmp_path / "partial.bin", arguments=arguments)

    with pytest.raises(KeyboardInterrupt, match="3221225786"):
        process.run_tasks(work, [0, 1], 1, isolate_failures=True,
                          event=lambda task, state, **kw: events.append(state))
    assert calls == [0]
    assert events == ["running"]


@pytest.mark.parametrize("transport", ["jsonl", "binary", "isolated"])
def test_cancelled_worker_never_spawns_a_child(tmp_path, monkeypatch, transport):
    stop = threading.Event()
    stop.set()
    monkeypatch.setattr(process._local, "stop", stop, raising=False)
    monkeypatch.setattr(process.subprocess, "Popen", lambda *a, **kw: pytest.fail("spawned after cancellation"))
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        if transport == "jsonl":
            process.run_jsonl(sys.executable, "")
        elif transport == "binary":
            process.run_binary(sys.executable, "", tmp_path / "partial.bin")
        else:
            process.run_isolated(str, 1)


def test_isolated_native_interrupt_without_a_result_is_preserved():
    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        process.run_isolated(os._exit, 130)


def test_parent_ctrl_c_wakes_coordinator_and_reaps_native_child(tmp_path):
    import _thread

    marker = tmp_path / "child.pid"

    def work(task):
        code = f"import os,time; open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
        process.run_jsonl(sys.executable, "", arguments=("-c", code))

    def interrupt_when_started():
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if marker.exists():
            _thread.interrupt_main()

    interrupter = threading.Thread(target=interrupt_when_started, daemon=True)
    started = time.monotonic()
    interrupter.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            process.run_tasks(work, [0], 1, isolate_failures=True)
    finally:
        interrupter.join(timeout=1)
    assert time.monotonic() - started < 5
    assert not process.process_exists(int(marker.read_text()))


def isolated_lingering_thread(marker):
    threading.Thread(target=time.sleep, args=(30,), daemon=False).start()
    with open(marker, "w") as stream:
        stream.write(str(os.getpid()))
    return "result before child shutdown"


def test_sibling_interrupt_cancels_isolated_join_after_result(tmp_path):
    marker = tmp_path / "isolated.pid"

    def work(task):
        if task == 0:
            return process.run_isolated(isolated_lingering_thread, str(marker))
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists(), "isolated worker did not start"
        time.sleep(0.2)
        raise subprocess.CalledProcessError(130, ["native"])

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        process.run_tasks(work, [0, 1], 2, isolate_failures=True)
    assert time.monotonic() - started < 5
    assert not process.process_exists(int(marker.read_text()))


def test_failing_cancel_hook_preserves_interrupt_and_reaps_native_child(tmp_path):
    marker = tmp_path / "child.pid"

    def work(task):
        if task == 0:
            code = f"import os,time; open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
            process.run_jsonl(sys.executable, "", arguments=("-c", code))
        else:
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert marker.exists(), "native worker did not start"
            raise KeyboardInterrupt("original cancellation")

    def cancel():
        raise RuntimeError("cancel hook failed")

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt, match="original cancellation") as caught:
        process.run_tasks(work, [0, 1], 2, isolate_failures=True, cancel=cancel)
    assert time.monotonic() - started < 5
    assert any("cancel hook failed" in note for note in caught.value.__notes__)
    assert not process.process_exists(int(marker.read_text()))


@pytest.mark.parametrize("transport", ["jsonl", "binary"])
def test_native_interrupt_cancels_active_sibling_process(tmp_path, transport):
    marker = tmp_path / "child.pid"
    calls, events = [], []

    def work(task):
        calls.append(task)
        if task == 0:
            code = f"import os,time; open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
            if transport == "jsonl":
                process.run_jsonl(sys.executable, "", arguments=("-c", code))
            else:
                process.run_binary(sys.executable, "", tmp_path / "partial.bin", arguments=("-c", code))
        else:
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert marker.exists(), "sibling did not start"
            raise subprocess.CalledProcessError(3221225786, ["native"])

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        process.run_tasks(work, [0, 1, 2], 2, isolate_failures=True,
                          event=lambda task, state, **kw: events.append(state))
    assert time.monotonic() - started < 5
    assert sorted(calls) == [0, 1]
    assert "retrying" not in events and "failed" not in events
    assert not process.process_exists(int(marker.read_text()))
