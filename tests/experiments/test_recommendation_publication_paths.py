"""Packaged publication provenance keeps its declared owner after relocation."""

import json
import re
import shutil

from common.io.json import atomic_json, sha
from common.io.references import resolve_path
from experiments.paper.sensitivity.recommender_variants import gallery


def test_gallery_all_input_locations_follow_the_copied_html_parent(tmp_path, monkeypatch):
    original = tmp_path / "original"
    analysis, review, metrics = (original / name for name in ("analysis", "review", "metrics"))
    for root, image_root, name in ((analysis, analysis, "render_manifest.json"),
                                   (review, review / "figures", "figure_manifest.json")):
        image_root.mkdir(parents=True)
        files = {}
        for suffix in ("png", "pdf"):
            path = image_root / ("core_e45_kh0_summary." + suffix)
            path.write_bytes((root.name + suffix).encode())
            files[path.name] = sha(path)
        atomic_json(root / name, dict(state="complete", files=files))
    report = metrics / "report"
    report.mkdir(parents=True)
    (report / "endpoint.png").write_bytes(b"verified metric figure")
    atomic_json(report / "report.json", dict(status="complete"))
    atomic_json(metrics / "run_status.json", dict(state="complete"))
    output = original / "site/index.html"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    gallery.package(analysis, review, output, metrics=metrics)
    moved = tmp_path / "different-root"
    shutil.copytree(original, moved)
    (report / "report.json").write_text("changed original report", encoding="utf-8")
    copied = moved / "site/index.html"
    match = re.search(r'<script id="embedded-resources" type="application/json">(.*?)</script>',
                      copied.read_text(encoding="utf-8"), re.DOTALL)
    payload = json.loads(match.group(1))
    expected = {"analysis": moved / "analysis", "review": moved / "review", "metrics": moved / "metrics/report"}
    for entry in payload["metadata"]["inputs"]:
        assert entry["path_base"] == "manifest"
        resolved = resolve_path(entry["directory"], base=copied.parent)
        assert resolved == expected[entry["source"]]
        if entry["source"] == "metrics":
            assert sha(resolved / "report.json") == entry["report_sha256"]
