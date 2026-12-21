import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from trainer import ippo_v2_loop


class CheckpointIOTest(unittest.TestCase):
    def test_replace_retries_transient_permission_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp, "a.tmp"), Path(tmp, "a")
            src.write_text("new"); dst.write_text("old")
            real = os.replace
            calls = {"n": 0}

            def flaky(a, b):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise PermissionError("[WinError 5] locked")
                return real(a, b)
            with mock.patch.object(ippo_v2_loop.os, "replace", flaky), \
                    mock.patch.object(ippo_v2_loop.time, "sleep"):
                ippo_v2_loop._replace_with_retry(src, dst)
            self.assertEqual(dst.read_text(), "new")
            self.assertEqual(calls["n"], 3)

    def test_persistent_lock_still_raises(self):
        with mock.patch.object(ippo_v2_loop.os, "replace", side_effect=PermissionError), \
                mock.patch.object(ippo_v2_loop.time, "sleep"):
            with self.assertRaises(PermissionError):
                ippo_v2_loop._replace_with_retry("a", "b", attempts=3)

    def test_trim_logs_to_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "training.jsonl").write_text(
                "".join(json.dumps({"episode": e}) + "\n" for e in (179, 180, 181)), encoding="utf-8")
            Path(tmp, "validation.jsonl").write_text(json.dumps({"episode": 175}) + "\n", encoding="utf-8")
            ippo_v2_loop._trim_logs_to_checkpoint(tmp, 180)
            episodes = [json.loads(l)["episode"] for l in Path(tmp, "training.jsonl").open(encoding="utf-8")]
            self.assertEqual(episodes, [179, 180])
            self.assertEqual(json.loads(Path(tmp, "training.orphaned.jsonl").read_text())["episode"], 181)
            self.assertFalse(Path(tmp, "validation.orphaned.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
