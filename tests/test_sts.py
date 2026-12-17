"""Unit tests for Speach-Speach CLI, language pairs, and MoshiSession."""
from __future__ import annotations

import subprocess
import unittest
from unittest.mock import MagicMock, patch

import main as cli
from sts.pairing import AUTO, PAIRS
from sts.session import MODELS, MoshiSession, run_offline


class TestPairing(unittest.TestCase):
    def test_all_six_directed_pairs_present(self) -> None:
        expected = {"zh-es", "es-zh", "zh-en", "en-zh", "es-en", "en-es"}
        self.assertEqual(set(PAIRS.keys()), expected)
        for key, pair in PAIRS.items():
            self.assertEqual(pair.key, key)
            self.assertNotEqual(pair.source, pair.target)
            self.assertTrue(pair.instruction.strip())

    def test_auto_pair(self) -> None:
        self.assertEqual(AUTO.key, "auto")
        self.assertEqual(AUTO.instruction, "")


class TestCLI(unittest.TestCase):
    def test_parse_defaults(self) -> None:
        args = cli.parse_args([])
        self.assertEqual(args.pair, "auto")
        self.assertEqual(args.model, "moshiko-q8")
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.port, 8998)
        self.assertEqual(args.host, "localhost")
        self.assertFalse(args.no_web)
        self.assertFalse(args.no_server)
        self.assertEqual(args.wav, "")

    def test_parse_custom_flags(self) -> None:
        args = cli.parse_args([
            "--pair", "zh-es",
            "--model", "moshika-bf16",
            "--device", "cpu",
            "--half",
            "--port", "9001",
            "--no-web",
            "--no-server",
        ])
        self.assertEqual(args.pair, "zh-es")
        self.assertEqual(args.model, "moshika-bf16")
        self.assertEqual(args.device, "cpu")
        self.assertTrue(args.half)
        self.assertEqual(args.port, 9001)
        self.assertTrue(args.no_web)
        self.assertTrue(args.no_server)


class TestSession(unittest.TestCase):
    def test_invalid_model_raises(self) -> None:
        with self.assertRaises(ValueError):
            MoshiSession(model="nonexistent")

    def test_server_and_client_commands(self) -> None:
        s = MoshiSession(
            model="moshiko-q8",
            device="cpu",
            port=9100,
            host="127.0.0.1",
            half=True,
            web_ui=False,
            python="/usr/bin/python3",
        )
        self.assertEqual(
            s._server_cmd(),
            [
                "/usr/bin/python3", "-m", "moshi.server",
                "--host", "127.0.0.1",
                "--port", "9100",
                "--hf-repo", MODELS["moshiko-q8"],
                "--device", "cpu",
                "--half",
                "--static", "none",
            ],
        )
        self.assertEqual(
            s._client_cmd(),
            ["/usr/bin/python3", "-m", "moshi.client", "--host", "127.0.0.1", "--port", "9100"],
        )

    def test_run_offline_omits_empty_wav_out(self) -> None:
        with patch("sts.session.subprocess.call", return_value=0) as mock_call:
            rc = run_offline("in.wav", "", model="moshiko-q8", device="cpu", python="py")
            self.assertEqual(rc, 0)
            cmd = mock_call.call_args[0][0]
            self.assertEqual(cmd[-1], "in.wav")
            self.assertNotIn("", cmd)

    def test_run_offline_includes_wav_out(self) -> None:
        with patch("sts.session.subprocess.call", return_value=0) as mock_call:
            rc = run_offline("in.wav", "out.wav", model="moshiko-q8", device="cpu", half=True, python="py")
            self.assertEqual(rc, 0)
            cmd = mock_call.call_args[0][0]
            self.assertIn("--half", cmd)
            self.assertEqual(cmd[-2:], ["in.wav", "out.wav"])

    def test_start_raises_immediately_if_server_crashes(self) -> None:
        fake_proc = MagicMock(spec=subprocess.Popen)
        fake_proc.poll.return_value = 1
        fake_proc.returncode = 1
        fake_proc.stdout = iter([])
        with patch("sts.session.subprocess.Popen", return_value=fake_proc):
            s = MoshiSession(device="cpu", python="py")
            with self.assertRaises(RuntimeError):
                s.start(wait_s=5)


if __name__ == "__main__":
    unittest.main()
