"""The combined Figure 1 command keeps archive reading separate from simulation."""

from types import SimpleNamespace

import pytest

from experiments.paper.mechanisms.pathway_formation import figure1


@pytest.mark.parametrize("archive", [True, False])
def test_figure1_workflow(tmp_path, monkeypatch, archive):
    raw = tmp_path / "runs"
    figures = tmp_path / "figures"
    binary = tmp_path / "smp"
    calls = []

    def run(root, executable, *, concurrency):
        calls.append(("simulate", root, executable, concurrency))
        return SimpleNamespace(state="complete", missing=())

    def render(args):
        calls.append(("render", args))
        return 0

    monkeypatch.setattr(figure1.figure1_design, "run_figure1", run)
    monkeypatch.setattr(figure1.plot_baseline, "main", render)
    args = ["--from-archive", str(raw)] if archive else ["--run-dir", str(raw), "--smp-binary", str(binary)]
    assert figure1.main([*args, "--output", str(figures)]) == 0
    expected = [] if archive else [("simulate", raw.resolve(), binary, 2)]
    expected.append(
        ("render", ["--workspace", str(raw.resolve()), "--output", str(figures.resolve()), "--stage-events"])
    )
    assert calls == expected


def test_incomplete_simulation_stops_before_render(tmp_path, monkeypatch):
    status = SimpleNamespace(state="failed", missing=("sbp",))
    monkeypatch.setattr(figure1.figure1_design, "run_figure1", lambda *a, **kw: status)
    monkeypatch.setattr(figure1.plot_baseline, "main", lambda _: pytest.fail("incomplete pair"))
    args = ["--run-dir", str(tmp_path / "runs"), "--smp-binary", "smp", "--output", str(tmp_path / "figures")]
    assert figure1.main(args) == 1


@pytest.mark.parametrize("mode", ["--run-dir", "--from-archive"])
def test_dataset_and_derived_output_protected(tmp_path, mode):
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "dataset.json").write_text("{}")
    if mode == "--run-dir":
        with pytest.raises(SystemExit):
            figure1.main([mode, str(root / "runs"), "--output", str(tmp_path / "figures")])
    else:
        with pytest.raises(ValueError, match="overlaps"):
            figure1.main([mode, str(root / "runs"), "--output", str(root / "figures")])
    with pytest.raises(ValueError, match="overlaps"):
        figure1.main([mode, str(tmp_path / "derived"), "--output", str(tmp_path / "figures")])


def test_archive_rejects_simulator_options(tmp_path):
    with pytest.raises(SystemExit):
        figure1.main(["--from-archive", str(tmp_path), "--output", "figures", "--concurrency", "2"])
