"""Socket-contract adapter for one locally owned OpenSSH ProxyCommand pipe."""
import os
import queue
import socket
import subprocess
import threading

import paramiko


class WindowsProxyCommand(paramiko.ProxyCommand):
    def __init__(self, command_line):
        super().__init__(command_line)
        self.pending=b'';self.chunks=queue.Queue();self.stopped=False;self.close_lock=threading.Lock()
        self.proxy_send_calls=0;self.proxy_short_writes=0;self.proxy_sent_bytes=0
        def read():
            try:
                while True:
                    data=os.read(self.process.stdout.fileno(),32768)
                    if not data:break
                    self.chunks.put(data)
            except (OSError,ValueError):pass
            finally:self.chunks.put(b'')
        threading.Thread(target=read,daemon=True).start()

    def send(self, content):
        try:
            written=self.process.stdin.write(content)
            if type(written) is not int or not 0<=written<=len(content):
                raise OSError('The task proxy pipe returned an invalid write count')
        except OSError as error:
            raise paramiko.ProxyCommandFailure(' '.join(self.cmd),str(error)) from error
        # FileIO is unbuffered and may short-write. Transport's write_all must
        # receive the actual count so that unsent SSH packet bytes are retried.
        self.proxy_send_calls+=1;self.proxy_sent_bytes+=written
        if written<len(content):self.proxy_short_writes+=1
        return written

    def recv(self, size):
        if not self.pending:
            try:self.pending=self.chunks.get(timeout=self.timeout)
            except queue.Empty:raise socket.timeout() from None
        result,self.pending=self.pending[:size],self.pending[size:]
        return result

    def close(self):
        with self.close_lock:
            if self.stopped:return
            self.stopped=True
            if self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill();self.process.wait(timeout=3)
