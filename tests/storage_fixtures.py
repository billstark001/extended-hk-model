"""Small verified storage receipts for tests that replace native execution."""
import json
import sqlite3
from pathlib import Path

from common.io.json import sha


def write_storage_ready(binary, workspace, name, *, step=0):
    binary, workspace = Path(binary), Path(workspace)
    database = workspace / name / "events.db"
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY)")
    owner = workspace / ".smp-storage" / name
    owner.mkdir(parents=True, exist_ok=True)
    receipt = dict(schema="smp-storage-ready-v1", path_base="receipt",
                   run_directory=f"../../{name}", database=f"../../{name}/events.db",
                   simulation_complete=True, storage_ready=True, step=step, data_version=2,
                   stop_reason="horizon", producer_sha256=sha(binary),
                   main_bytes=database.stat().st_size, main_sha256=sha(database), wal_bytes=0, wal_sha256="",
                   checkpoint=dict(mode="RESTART", busy=0, log_frames=0, checkpointed_frames=0,
                                   sqlite_version="3.51.3", event_counts=dict(
                                       events=0, rewiring_events=0, post_events=0, view_posts_events=0)))
    (owner / "storage-ready.json").write_text(json.dumps(receipt))
