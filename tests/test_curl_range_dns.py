from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from emfm.data.download import curl_chunk


class CurlRangeDNSTests(unittest.TestCase):
    def fake_curl(self, commands, *, wrong_range=False):
        def run(command, **kwargs):
            commands.append(command)
            Path(command[command.index('--dump-header') + 1]).write_text(
                'HTTP/2 206\ncontent-range: bytes 0-3/8\n' if wrong_range
                else 'HTTP/2 206\ncontent-range: bytes 4-7/8\n')
            Path(command[command.index('--output') + 1]).write_bytes(b'data')
            return subprocess.CompletedProcess(command, 0, stdout=b'206')
        return run

    def test_explicit_cache_preserves_url_tls_and_exact_range(self):
        commands = []
        addresses = ['172.67.210.162', '104.21.61.133']
        url = 'https://exampledata.scverse.org/pertpy/file.h5ad'
        with patch('emfm.data.download.subprocess.run', side_effect=self.fake_curl(commands)):
            self.assertEqual(curl_chunk(url, 4, 7, 8, direct=True, resolve_addresses=addresses), b'data')
        command = commands[0]
        self.assertEqual(command[-1], url)
        self.assertEqual(command[command.index('--resolve') + 1],
                         'exampledata.scverse.org:443:172.67.210.162,104.21.61.133')
        self.assertEqual(command[command.index('--noproxy') + 1], '*')
        self.assertFalse({'--insecure', '-k', '--connect-to'} & set(command))
        with patch('emfm.data.download.subprocess.run', side_effect=self.fake_curl([], wrong_range=True)):
            with self.assertRaisesRegex(ValueError, 'exact requested HTTP range'):
                curl_chunk(url, 4, 7, 8, direct=True, resolve_addresses=addresses)

    def test_default_no_cache_and_explicit_ipv6_format(self):
        for addresses, expected in [(None, None), (['2606:4700:4700::1111'],
                'example.org:443:[2606:4700:4700::1111]')]:
            with self.subTest(addresses=addresses):
                commands = []
                with patch('emfm.data.download.subprocess.run', side_effect=self.fake_curl(commands)):
                    curl_chunk('https://example.org/data', 4, 7, 8, direct=True, resolve_addresses=addresses)
                if expected is None:
                    self.assertNotIn('--resolve', commands[0])
                else:
                    self.assertEqual(commands[0][commands[0].index('--resolve') + 1], expected)

    def test_invalid_addresses_and_non_direct_https_are_refused_without_network(self):
        cases = [('https://example.org/data', True, ['127.0.0.1']),
                 ('https://example.org/data', True, ['not-an-address']),
                 ('https://example.org/data', True, '104.21.61.133'),
                 ('http://example.org/data', True, ['104.21.61.133']),
                 ('https://example.org:444/data', True, ['104.21.61.133']),
                 ('https://user@example.org/data', True, ['104.21.61.133']),
                 ('https://example.org/data', False, ['104.21.61.133'])]
        with patch('emfm.data.download.subprocess.run', side_effect=AssertionError('Network forbidden')):
            for url, direct, addresses in cases:
                with self.subTest(url=url, direct=direct, addresses=addresses):
                    with self.assertRaises(ValueError):
                        curl_chunk(url, 4, 7, 8, direct=direct, resolve_addresses=addresses)
