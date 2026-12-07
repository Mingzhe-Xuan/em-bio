"""Loopback-only HTTP relay through the already authorized reverse SOCKS path."""
from contextlib import contextmanager
import select,socket,socketserver,struct,threading


def receive(sock,n):
    data=b''
    while len(data)<n:
        block=sock.recv(n-len(data))
        if not block:raise ConnectionError('Incomplete SOCKS handshake')
        data+=block
    return data


class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.create_connection(('127.0.0.1',1080),timeout=15) as upstream:
            upstream.sendall(b'\x05\x01\x00')
            if receive(upstream,2)!=b'\x05\x00':raise ConnectionError('SOCKS authentication rejected')
            upstream.sendall(b'\x05\x01\x00\x01\x7f\x00\x00\x01'+struct.pack('!H',7897))
            head=receive(upstream,4)
            if head[:3]!=b'\x05\x00\x00':raise ConnectionError('SOCKS target rejected')
            length={1:4,4:16}.get(head[3])
            if head[3]==3:length=receive(upstream,1)[0]
            if length is None:raise ConnectionError('Invalid SOCKS reply')
            receive(upstream,length+2)
            self.request.settimeout(30);upstream.settimeout(30)
            peers={self.request:upstream,upstream:self.request}
            while True:
                ready,_,_=select.select(list(peers),[],[],30)
                if not ready:return
                for source in ready:
                    block=source.recv(65536)
                    if not block:return
                    peers[source].sendall(block)


class Server(socketserver.ThreadingTCPServer):
    daemon_threads=True


@contextmanager
def http_relay():
    with Server(('127.0.0.1',0),Relay) as relay:
        thread=threading.Thread(target=relay.serve_forever,daemon=True);thread.start()
        try:yield 'http://127.0.0.1:'+str(relay.server_address[1])
        finally:relay.shutdown();thread.join(timeout=2)
