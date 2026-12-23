"""Verify recovery of shared, sealed history without touching the original path."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from materialize_history import materialize


class History(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.archive = self.root / "archive"
        self.first = self.archive / "group" / "input.bin"
        self.first.parent.mkdir(parents=True)
        self.first.write_bytes(b"immutable payload")
        os.link(self.first, self.archive / "another.bin")
        self.filename = self.first.relative_to(self.archive).as_posix()
        self.destination = self.root / "restore"
        self.inventory = self.root / "inventory.json"
        self.original = self.first.stat()
        self.digest = hashlib.sha256(self.first.read_bytes()).hexdigest()
        self.record = [self.original.st_ino, self.original.st_mode, self.original.st_size,
                       1, self.original.st_mtime_ns, self.original.st_uid, self.original.st_gid]

    def restore(self, name=None, digest=None, receipt=None, target=None):
        entry = name if name is not None else self.filename
        inventory = dict(scope=str(self.archive),
                         groups=[[digest or self.digest, [[entry, self.record]]]])
        raw = json.dumps(inventory).encode()
        self.inventory.write_bytes(raw)
        return materialize(self.inventory, receipt or hashlib.sha256(raw).hexdigest(),
                           target or self.destination, [entry])

    def test_detaching_a_member_preserves_the_archive(self):
        self.assertEqual(self.restore(), 1)
        result = self.destination / self.filename
        self.assertFalse(result.samefile(self.first))
        self.assertEqual(self.original.st_mtime_ns, result.stat().st_mtime_ns)
        self.assertEqual(self.first.read_bytes(), result.read_bytes())
        result.write_bytes(b"local changes")
        self.assertEqual(self.first.read_bytes(), b"immutable payload")
        self.assertEqual(self.first.stat().st_nlink, 2)
        with self.assertRaises(ValueError):
            self.restore()
        self.assertEqual(result.read_bytes(), b"local changes")

    def test_tamper_and_traversal_leave_no_output(self):
        (self.archive / "alias").symlink_to(self.first)
        for args in (dict(receipt="0" * 64), dict(digest="f" * 64), dict(name="../group/input.bin"),
                     dict(name=str(self.first)), dict(name="alias"), dict(target=self.archive / "bad")):
            with self.subTest(**args), self.assertRaises(ValueError):
                self.restore(**args)
            self.assertFalse(self.destination.exists())
            self.assertFalse((self.archive / "bad").exists())
            self.assertTrue(self.first.samefile(self.archive / "another.bin"))


if __name__ == "__main__":
    unittest.main()
