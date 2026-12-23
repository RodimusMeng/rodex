"""Exercise the real commit boundary using a tiny throwaway reserve."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import errno
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(sys.argv.pop()).resolve() / "src"))
from agent_retarget import storage_pressure as storage


class CommitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.reserve = self.root / storage.NAME
        self.target = self.root / "track.npz"
        self.data = {"qpos": np.arange(88, dtype="float64").reshape((4, 22)),
                     "hand": np.array(["left", "right"])}
        self.enterContext(patch.object(storage, "RESERVE_BYTES", 65536))
        self.enterContext(patch.dict(os.environ, {storage.ENV: str(self.reserve)}))
        self.enterContext(patch.object(storage.time, "sleep", side_effect=[None] * 10))
        self.arm()

    def arm(self):
        self.reserve.write_bytes(storage.HEADER + os.urandom(storage.RESERVE_BYTES - len(storage.HEADER)))
        self.reserve.chmod(0o600)
        self.assertTrue(storage.armed(self.reserve))

    def test_complete_archive_or_previous_bytes(self):
        for failure, writer in [(errno.ENOSPC, np.savez), (errno.EDQUOT, np.savez_compressed)]:
            self.arm()
            self.target.write_bytes(b"last durable version")
            expected = self.root / "truth.npz"
            writer(expected, **self.data)
            attempts = []

            def persist(stream, **arrays):
                attempts.append(stream.name)
                self.assertEqual(self.target.read_bytes(), b"last durable version")
                self.assertIs(arrays["qpos"], self.data["qpos"])
                if len(attempts) == 1:
                    stream.write(b"torn")
                    raise OSError(failure, "pressure")
                writer(stream, **arrays)

            storage.atomic_npz(persist, self.target.with_suffix(""), **self.data)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(self.target.read_bytes(), expected.read_bytes())
            self.assertFalse(list(self.root.glob("*.partial")))
            self.assertEqual(self.reserve.read_bytes(), storage.HEADER)
            with np.load(self.target, allow_pickle=False) as loaded:
                for name in self.data:
                    np.testing.assert_array_equal(loaded[name], self.data[name])

    def test_non_capacity_failure_preserves_prior_file(self):
        self.target.write_bytes(b"previous")
        with patch.object(storage.os, "fsync", side_effect=OSError(errno.EIO, "device")):
            with self.assertRaises(OSError) as caught:
                storage.atomic_npz(np.savez, self.target, **self.data)
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertEqual(self.target.read_bytes(), b"previous")
        self.assertTrue(storage.armed(self.reserve))
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_never_release_on_other_volume(self):
        real_stat = os.stat

        def stat(name, *args, **kwargs):
            value = real_stat(name, *args, **kwargs)
            if str(name) != str(self.reserve):
                return value
            fake = list(value)
            fake[2] += 1
            return os.stat_result(fake)

        def fail(path):
            raise OSError(errno.ENOSPC, "another volume")

        with patch.object(storage.os, "stat", stat):
            with self.assertRaises(OSError):
                storage.durable_write(fail, self.target)
        self.assertTrue(storage.armed(self.reserve))

    def test_reserve_exclusive_and_verified(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(storage.release, [self.reserve] * 12))
        self.assertEqual(sum(results), 1)
        self.arm()
        with self.reserve.open("r+b") as stream:
            stream.write(b"x")
        with self.assertRaises(ValueError):
            storage.release(self.reserve)
        self.arm()
        os.link(self.reserve, self.target)
        with self.assertRaises(ValueError):
            storage.release(self.reserve)
        self.assertEqual(self.reserve.stat().st_size, storage.RESERVE_BYTES)

    def test_caller_owned_stream(self):
        out = BytesIO()
        storage.atomic_npz(np.savez, out, **self.data)
        self.assertFalse(out.closed)
        out.seek(0)
        with np.load(out, allow_pickle=False) as actual:
            np.testing.assert_array_equal(actual["qpos"], self.data["qpos"])


if __name__ == "__main__":
    unittest.main()
