import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from emfm.data.download import curl_chunk, download_file


class DownloadTests(unittest.TestCase):
    def test_full_200_is_accepted_only_when_the_request_covers_the_whole_file(self):
        def response(command, **kwargs):
            Path(command[command.index("--dump-header") + 1]).write_text("HTTP/1.1 200 OK\r\n\r\n")
            Path(command[command.index("--output") + 1]).write_bytes(b"abcd")
            return SimpleNamespace(stdout=b"200")

        with patch("emfm.data.download.subprocess.run", side_effect=response):
            self.assertEqual(curl_chunk("https://example.test/tiny", 0, 3, 4), b"abcd")
            with self.assertRaisesRegex(ValueError, "exact requested"):
                curl_chunk("https://example.test/tiny", 4, 7, 8)
            with self.assertRaisesRegex(ValueError, "exact requested"):
                curl_chunk("https://example.test/tiny", 0, 3, 8)

    def test_failure_preserves_prefix_and_resume_requests_only_remaining_bytes(self):
        payload = b"0123456789abcdef"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"

            def interrupted(url, start, end, total):
                if start >= 4:
                    raise ConnectionError("simulated interruption")
                return payload[start:end + 1]

            with self.assertRaises(ConnectionError):
                download_file("https://example.test/data", path, len(payload), digest, 4,
                              fetch=interrupted, progress=lambda _: None)
            self.assertFalse(path.exists())
            self.assertEqual(path.with_suffix(".bin.partial").read_bytes(), payload[:4])
            requested = []

            def resumed(url, start, end, total):
                requested.append(start)
                return payload[start:end + 1]

            download_file("https://example.test/data", path, len(payload), digest, 4,
                          fetch=resumed, progress=lambda _: None)
            self.assertEqual(requested[0], 4)
            self.assertEqual(path.read_bytes(), payload)

    def test_invalid_payload_cannot_become_a_valid_final_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            with self.assertRaisesRegex(ValueError, "Incorrect chunk length"):
                download_file("https://example.test/data", path, 4, "0" * 64, 4,
                              fetch=lambda *_: b"x", progress=lambda _: None)
            self.assertFalse(path.exists())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_file("https://example.test/data", path, 4, "0" * 64, 4,
                              fetch=lambda *_: b"xxxx", progress=lambda _: None)
            self.assertFalse(path.exists())
