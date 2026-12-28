import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.region_fixture import fixture


class CLI(unittest.TestCase):
    def test_import_lock_corruption_and_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, lock, package = (root / f for f in ("data.json", "lock.json", "run.zip"))

            def invoke(expected, *args):
                result = subprocess.run([sys.executable, "-m", "inkbench", *args],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                return result.stdout

            data.write_bytes(b"\x1f\x8b")
            invoke(2, "audit", data)
            data.write_bytes(fixture())
            self.assertEqual(json.loads(invoke(0, "audit", data))["excluded"], ["train/30"])
            invoke(2, "validate", data, "-o", lock)
            invoke(0, "validate", data, "--quarantine", "-o", lock)
            original = lock.read_bytes()
            lock.write_bytes(original+b" ")
            args = ("run", data, "--quarantine", "--lock", lock, "-o", package)
            invoke(2, *args)
            self.assertFalse(package.exists())
            lock.write_bytes(original)
            self.assertIn("reference.unverified", invoke(1, *args))
            raw = package.read_bytes()
            invoke(2, *args)
            self.assertEqual(package.read_bytes(), raw)
            package.write_bytes(raw[:-100])
            invoke(2, "replay", package)
            package.write_bytes(raw)
            self.assertIn("reference.unverified", invoke(1, "replay", package))
