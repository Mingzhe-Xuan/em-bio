import queue
import socket
import threading
import types
import unittest
from unittest.mock import Mock
try:
    import paramiko
except ImportError:
    paramiko=None


@unittest.skipIf(paramiko is None,'Optional local Paramiko management dependency absent')
class ProxySocketContractTests(unittest.TestCase):
    def fixture(self,write):
        from emfm.infrastructure.windows_proxy import WindowsProxyCommand
        proxy=WindowsProxyCommand.__new__(WindowsProxyCommand)
        proxy.cmd=['owned-task-ssh'];proxy.process=types.SimpleNamespace(stdin=types.SimpleNamespace(write=write))
        proxy.proxy_send_calls=0;proxy.proxy_short_writes=0;proxy.proxy_sent_bytes=0
        proxy.pending=b'';proxy.chunks=queue.Queue();proxy.timeout=.001;proxy.close_lock=threading.Lock();proxy.stopped=False
        return proxy

    def test_actual_short_counts_allow_transport_to_reconstruct_complete_packet(self):
        output=bytearray()
        def short_write(data):
            n=min(3,len(data));output.extend(data[:n]);return n
        proxy=self.fixture(short_write);packet=b'complete encrypted packet with no lost bytes';offset=0
        while offset<len(packet):offset+=proxy.send(packet[offset:])
        self.assertEqual(bytes(output),packet);self.assertEqual(proxy.proxy_sent_bytes,len(packet))
        self.assertGreater(proxy.proxy_short_writes,0)
        full=self.fixture(lambda b:len(b));self.assertEqual(full.send(packet),len(packet));self.assertEqual(full.proxy_short_writes,0)
        zero=self.fixture(lambda b:0);self.assertEqual(zero.send(packet),0);self.assertEqual(zero.proxy_sent_bytes,0)

    def test_invalid_write_counts_and_pipe_error_never_report_success(self):
        for result in (None,-1,100,'3',True):
            with self.subTest(result=result):
                proxy=self.fixture(lambda b:result)
                with self.assertRaises(paramiko.ProxyCommandFailure):proxy.send(b'abc')
                self.assertEqual(proxy.proxy_sent_bytes,0)
        def fail(data):raise BrokenPipeError('fixture closed pipe')
        with self.assertRaises(paramiko.ProxyCommandFailure):self.fixture(fail).send(b'abc')

    def test_queue_receive_preserves_fragments_timeout_and_EOF(self):
        proxy=self.fixture(lambda b:len(b));proxy.chunks.put(b'abcdef')
        self.assertEqual(proxy.recv(2),b'ab');self.assertEqual(proxy.recv(8),b'cdef')
        with self.assertRaises(socket.timeout):proxy.recv(1)
        proxy.chunks.put(b'');self.assertEqual(proxy.recv(1),b'')

    def test_close_touches_only_owned_process_once(self):
        proxy=self.fixture(lambda b:len(b));process=Mock();process.poll.return_value=None;proxy.process=process
        other=Mock();proxy.close();proxy.close()
        process.terminate.assert_called_once();process.wait.assert_called_once_with(timeout=3);process.kill.assert_not_called()
        self.assertEqual(other.mock_calls,[])
