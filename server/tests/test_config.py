"""The settings lookup: JADE_* names, and the deprecated MINILLM_* ones as fallbacks for one release."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


class EnvTest(unittest.TestCase):
    def test_new_name(self):
        with mock.patch.dict(os.environ, {"JADE_PORT": "8087"}, clear=False):
            self.assertEqual(config.env("PORT", "8088"), "8087")

    def test_new_name_wins(self):
        with mock.patch.dict(os.environ, {"JADE_PORT": "8087", "MINILLM_PORT": "9999"}, clear=False):
            self.assertEqual(config.env("PORT", "8088"), "8087")

    def test_deprecated_fallback(self):
        env = {k: v for k, v in os.environ.items() if k != "JADE_MODEL_ID"}
        env["MINILLM_MODEL_ID"] = "old-id"
        with mock.patch.dict(os.environ, env, clear=True), self.assertLogs("jade", "WARNING") as logs:
            config._warned.discard("MODEL_ID")
            self.assertEqual(config.env("MODEL_ID"), "old-id")
        self.assertIn("MINILLM_MODEL_ID is deprecated", logs.output[0])

    def test_default(self):
        env = {k: v for k, v in os.environ.items() if not k.endswith("_TOP_K")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(config.env("TOP_K", "20"), "20")


if __name__ == "__main__":
    unittest.main()
