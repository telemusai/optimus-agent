from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rlm import snapshot as snapshot_store


def _extended(path: str) -> str:
    """Extended-length path for test setup/cleanup, which runs before/after the fix."""
    if os.name == "nt" and not path.startswith("\\\\?\\"):
        return "\\\\?\\" + path
    return path


class SnapshotLongPathTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = self.temp.name
        suffix = 0
        while len(self._blob_path(self.directory)) <= 260:
            self.directory = os.path.join(self.directory, f"long-path-{suffix}-" + "x" * 24)
            suffix += 1
            if suffix > 64:
                self.skipTest("filesystem cannot address paths longer than the classic Windows limit")
        self.addCleanup(shutil.rmtree, _extended(self.directory), ignore_errors=True)
        os.makedirs(self.directory, exist_ok=True)
        self.cas_root = os.path.join(self.directory, "kernel-state.v2")

    def _blob_path(self, directory: str) -> str:
        return os.path.join(directory, "kernel-state.v2", "blobs", "0" * 64 + ".blob")

    def test_blob_round_trip_with_path_longer_than_windows_limit(self) -> None:
        blob_path = self._blob_path(self.directory)
        self.assertGreater(len(blob_path), 260)
        namespace: dict[str, object] = {"long_path_value": b"long-path-payload" * 64}
        result = snapshot_store.snapshot_cas_v2(
            namespace,
            self.cas_root,
            max_bytes=1 << 20,
            max_variable_bytes=1 << 20,
            prune_oversized=False,
            always_skip=set(),
            handle_type=type("RuntimeHandle", (), {}),
        )
        self.assertNotIn("error", result)
        self.assertEqual(result["format"], "cas-v2")
        blobs, generation = snapshot_store.read_cas_payload(self.cas_root)
        self.assertEqual(generation["generation"], result["generation"])
        self.assertIn("long_path_value", blobs)
        stored_blob = os.path.join(
            self.cas_root, "blobs", f"{generation['entries'][0]['sha256']}.blob"
        )
        self.assertGreater(len(stored_blob), 260)
        self.assertTrue(os.path.isfile(_extended(stored_blob)))
        restored: dict[str, object] = {}
        restore_result = snapshot_store.restore_cas_v2(restored, self.cas_root, set())
        self.assertNotIn("error", restore_result)
        self.assertEqual(restored, namespace)


if __name__ == "__main__":
    unittest.main()
