"""Optional transport aliases for unchanged SHA-pinned Ubuntu artifacts."""
from pathlib import PurePosixPath
from urllib.parse import urlsplit,unquote

UBUNTU_MIRRORS=('https://mirrors.ustc.edu.cn/ubuntu/','https://mirrors.tuna.tsinghua.edu.cn/ubuntu/')


def resource_request_url(publisher_url,mirror=None):
    if mirror is None:return publisher_url
    if mirror not in UBUNTU_MIRRORS:raise ValueError('Explicit approved Ubuntu HTTPS mirror base required')
    for base in ['https://archive.ubuntu.com/ubuntu/','https://security.ubuntu.com/ubuntu/']:
        if publisher_url.startswith(base):
            suffix=publisher_url[len(base):];parsed=urlsplit(publisher_url);decoded=unquote(suffix)
            if (not decoded.startswith('pool/') or '..' in PurePosixPath(decoded).parts
                    or parsed.query or parsed.fragment or '\\' in decoded):
                raise ValueError('Exact safe original Ubuntu package suffix required')
            return mirror+suffix
    return publisher_url
