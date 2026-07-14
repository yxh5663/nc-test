from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from utils.process import ProcessManager
from utils.status import RunStatus, StatusStore


class StatusAndProcessTests(unittest.TestCase):
    def test_status_write_is_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status" / "run.json"
            store = StatusStore(path, RunStatus(run_id="run", model="model"))
            store.update(stage="starting", message="start")
            payload = json.loads(path.read_text(encoding="utf-8"))
            leftovers = list(path.parent.glob("*.tmp")) + list(path.parent.glob(".*.tmp"))
        self.assertEqual(payload["stage"], "starting")
        self.assertFalse(leftovers)

    def test_process_manager_stops_its_recorded_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = ProcessManager(root / "pid.json")
            record = manager.start(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                log_path=root / "child.log",
                env=os.environ,
                cwd=root,
                metadata={"run_id": "test"},
            )
            self.assertTrue(record.alive)
            manager.stop(2)
            payload = json.loads((root / "pid.json").read_text(encoding="utf-8"))
        self.assertFalse(record.alive)
        self.assertEqual(payload["pid"], record.pid)
        self.assertEqual(payload["status"], "stopped")


if __name__ == "__main__":
    unittest.main()
