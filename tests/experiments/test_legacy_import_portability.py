"""Old absolute import IDs survive an explicitly authenticated relocation."""

import json
import shutil
from dataclasses import replace

import pytest

from common.io.json import fingerprint, save_result, sha
from common.storage.documents import DocumentStore
from ehk.analysis.storage import ARMS, IMPORTS, TASKS
from ehk.domain import to_wire
from tests.experiments.test_shared_observation_storage import LegacyTaskRecord, fixture_study
from tools.paper_records.import_json import import_dataset


def test_old_import_id_resumes_in_new_root_without_rewriting_documents(tmp_path, monkeypatch):
    old = tmp_path / "original"
    source, output = old / "source", old / "imported"
    task, plan, _, result = fixture_study(source)
    record = source / "records/one.json.gz"
    save_result(record, LegacyTaskRecord(fingerprint(task), result))
    modern = import_dataset(source, output)
    files = {str(p): sha(p) for p in source.rglob("*") if p.is_file()}
    legacy_id = fingerprint({"plan": plan.plan_fingerprint, "files": files, "raw_root": str(source)})
    legacy = replace(modern, schema=1, import_id=legacy_id, source=str(source), files=files)
    with DocumentStore(output / "analysis.sqlite") as store:
        for namespace in (TASKS, ARMS):
            for key, in store.connection.execute("SELECT key FROM documents WHERE namespace=?", (namespace,)).fetchall():
                value = store.get(namespace, key)
                value["source"] = dict(raw_root=str(source), path=str(record), sha256=sha(record), import_id=legacy_id)
                store.put(namespace, key, value)
        store.put(IMPORTS, legacy_id, legacy)
        with store.connection:
            store.connection.execute("DELETE FROM documents WHERE namespace=? AND key=?", (IMPORTS, modern.import_id))
    moved = tmp_path / "renamed"
    shutil.copytree(old, moved)
    pathmap = tmp_path / "path-map.json"
    pathmap.write_text(json.dumps({"schema": 1, "roots": [{"from": str(old), "to": "renamed"}]}))
    monkeypatch.setenv("EHK_PATH_MAP", str(pathmap))
    monkeypatch.chdir(tmp_path)
    target = moved / "imported/analysis.sqlite"
    before = sha(target)
    resumed = import_dataset(source, moved / "imported")
    assert resumed.import_id == legacy_id and to_wire(resumed) == to_wire(legacy)
    assert sha(target) == before
    # Mapping precedence is real: absence in the copy must not read the old,
    # still-present file as an accidental fallback.
    (moved / "source/records/one.json.gz").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        import_dataset(source, moved / "imported")
