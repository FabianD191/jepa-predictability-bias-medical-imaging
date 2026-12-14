"""Transactional local cache for resumable intervention replay."""

import json
import sqlite3
from io import BytesIO
from pathlib import Path

import numpy as np

from scripts.evaluation_checks import output, serial


class Store:
    def __init__(self, path, signature, readonly=False):
        p = Path(path)
        self.connection = (
            sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            if readonly
            else sqlite3.connect(output(p))
        )
        if not readonly:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)"
            )
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, arrays BLOB NOT NULL, checks TEXT NOT NULL)"
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO metadata VALUES (?,?)", ("signature", signature)
            )
            self.connection.commit()
        value = self.connection.execute(
            "SELECT value FROM metadata WHERE key=?", ("signature",)
        ).fetchone()
        if value is None or value[0] != signature:
            raise RuntimeError("Resume contract mismatch")

    def keys(self):
        return {r[0] for r in self.connection.execute("SELECT event_id FROM events")}

    def put(self, key, arrays, checks):
        b = BytesIO()
        np.savez_compressed(b, **arrays)
        with self.connection:
            self.connection.execute(
                "INSERT INTO events VALUES (?,?,?)",
                (key, b.getvalue(), json.dumps(serial(checks))),
            )

    def get(self, key):
        row = self.connection.execute(
            "SELECT arrays,checks FROM events WHERE event_id=?", (key,)
        ).fetchone()
        if row is None:
            raise KeyError(key)
        with np.load(BytesIO(row[0]), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return arrays, json.loads(row[1])

    def close(self):
        self.connection.close()
