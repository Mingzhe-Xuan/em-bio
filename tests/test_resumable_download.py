import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from emfm.data.download import curl_chunk, download_file


class DownloadTests(unittest.TestCase):
    def test_optional_http1_keeps_default_negotiation_and_all_range_checks(self):
        for flag in [False,True]:
            def response(command, **kwargs):
                self.assertEqual('--http1.1' in command,flag)
                self.assertIn(command[command.index('--range')+1],['4-7','0-3'])
                self.assertEqual(command[command.index('--max-filesize')+1],'4')
                Path(command[command.index('--dump-header')+1]).write_text('HTTP/1.1 206 OK\r\nContent-Range: bytes 4-7/8\r\n\r\n')
                Path(command[command.index('--output')+1]).write_bytes(b'abcd')
                return SimpleNamespace(stdout=b'206')
            with patch('emfm.data.download.subprocess.run',side_effect=response):
                self.assertEqual(curl_chunk('https://example.test/f',4,7,8,http1_only=flag),b'abcd')
                with self.assertRaisesRegex(ValueError,'exact requested'):
                    curl_chunk('https://example.test/f',0,3,8,http1_only=flag)
        for flag in [1,0,None,'true']:
            with self.assertRaisesRegex(ValueError,'boolean HTTP'):
                curl_chunk('https://example.test/f',4,7,8,http1_only=flag)

    def test_native_chain_uses_authorized_route_and_retains_range_validation(self):
        def response(command, **kwargs):
            self.assertEqual(command[command.index('--preproxy')+1], 'socks5h://127.0.0.1:1080')
            self.assertEqual(command[command.index('--proxy')+1], 'http://127.0.0.1:7897')
            self.assertEqual(command[command.index('--noproxy')+1], '')
            self.assertEqual(command[command.index('--max-time')+1], '30')
            self.assertEqual(command[command.index('--retry')+1], '0')
            Path(command[command.index('--dump-header')+1]).write_text(
                'HTTP/1.1 206 OK\r\nContent-Range: bytes 4-7/8\r\n\r\n')
            Path(command[command.index('--output')+1]).write_bytes(b'abcd')
            return SimpleNamespace(stdout=b'206')
        with patch('emfm.data.download.subprocess.run', side_effect=response):
            self.assertEqual(curl_chunk('https://example.test/f',4,7,8,
                                       max_time=30,retries=0,native_proxy_chain=True), b'abcd')
            with self.assertRaisesRegex(ValueError, 'exact requested'):
                curl_chunk('https://example.test/f',0,3,8,max_time=30,retries=0,native_proxy_chain=True)
        for options in ({'direct':True}, {'resolve_addresses':['13.35.202.121']},
                        {'proxy_url':'socks5h://127.0.0.1:1080'}):
            with self.assertRaisesRegex(ValueError, 'Native task proxy'):
                curl_chunk('https://example.test/f',4,7,8,native_proxy_chain=True,**options)
        for value in (1,0,None,'true'):
            with self.assertRaisesRegex(ValueError, 'Native task proxy'):
                curl_chunk('https://example.test/f',4,7,8,native_proxy_chain=value)

    def test_explicit_loopback_proxy_preserves_exact_range_and_size_limits(self):
        budgets=[]
        def response(command, **kwargs):
            budgets.append((command[command.index('--max-time')+1],command[command.index('--retry')+1]))
            self.assertEqual(command[command.index('--proxy')+1],'socks5h://127.0.0.1:1080')
            self.assertEqual(command[command.index('--noproxy')+1],'')
            self.assertEqual(command[command.index('--range')+1],'0-3')
            self.assertEqual(command[command.index('--max-filesize')+1],'4')
            Path(command[command.index('--dump-header')+1]).write_text('HTTP/1.1 206 OK\r\nContent-Range: bytes 0-3/8\r\n\r\n')
            Path(command[command.index('--output')+1]).write_bytes(b'abcd')
            return SimpleNamespace(stdout=b'206')
        with patch('emfm.data.download.subprocess.run',side_effect=response):
            self.assertEqual(curl_chunk('https://example.test/file',0,3,8,proxy_url='socks5h://127.0.0.1:1080'),b'abcd')
            self.assertEqual(curl_chunk('https://example.test/file',0,3,8,proxy_url='socks5h://127.0.0.1:1080',max_time=40,retries=0),b'abcd')
        self.assertEqual(budgets,[('180','2'),('40','0')])
        for options in ({'max_time':True},{'max_time':0},{'retries':3},{'retries':-1}):
            with self.assertRaises(ValueError):curl_chunk('https://example.test/file',0,3,8,**options)
        for options in ({'direct':True},{'resolve_addresses':['13.35.202.121']}):
            with self.assertRaises(ValueError):curl_chunk('https://example.test/file',0,3,8,proxy_url='socks5h://127.0.0.1:1080',**options)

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

    def test_publisher_md5_resumes_and_accepts_only_a_complete_matching_file(self):
        payload = b"0123456789abcdef"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'public.bin'
            path.with_suffix('.bin.partial').write_bytes(payload[:4])
            requested = []
            def fetch(url, start, end, total):
                requested.append(start)
                return payload[start:end+1]
            download_file('https://example.test/data', path, len(payload), None, 4,
                          fetch=fetch, progress=lambda _: None, expected_md5=hashlib.md5(payload).hexdigest())
            self.assertEqual(requested[0], 4)
            self.assertEqual(path.read_bytes(), payload)

    def test_md5_and_dual_checksum_cannot_accept_equal_length_wrong_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, sha, md5 in [('md5', None, '0'*32),
                                    ('dual', hashlib.sha256(b'abcd').hexdigest(), '0'*32)]:
                path = Path(directory) / name
                with self.assertRaisesRegex(ValueError, 'MD5'):
                    download_file('https://example.test/data', path, 4, sha, 4,
                                  fetch=lambda *_: b'abcd', progress=lambda _: None, expected_md5=md5)
                self.assertFalse(path.exists())
