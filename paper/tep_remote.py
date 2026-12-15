#!/usr/bin/env python3
"""Tennessee Eastman (DTU, CC0) remote access. Read-only HTTP range file object with a block cache, for opening a remote HDF5 file with h5py.

The figshare download URL redirects to a short-lived presigned S3 URL; it is re-resolved on errors.
Blocks are cached on disk so repeated or interrupted probes do not re-download.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import time

API = "https://api.figshare.com/v2/articles/13385936"


def figshare_url(name: str) -> tuple[str, int]:
    meta = json.loads(subprocess.run(["curl", "-sS", API], capture_output=True, check=True).stdout)
    f = [f for f in meta["files"] if f["name"] == name][0]
    return f["download_url"], int(f["size"])


class RemoteFile(io.RawIOBase):
    def __init__(self, name: str, cache_dir: str, block: int = 1 << 20):
        self.name_, self.block = name, block
        self.url, self.size = figshare_url(name)
        self.cache = pathlib.Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.pos = 0
        self.mem: dict[int, bytes] = {}
        self.fetched = 0  # bytes downloaded this session

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, b: int) -> bytes:
        if b in self.mem:
            return self.mem[b]
        p = self.cache / f"{self.name_}.{self.block}.{b}"
        if p.exists():
            data = p.read_bytes()
        else:
            s, e = b * self.block, min(self.size, (b + 1) * self.block) - 1
            for attempt in range(8):
                try:
                    # curl uses the macOS trust store; Python's bundle rejects this server's chain
                    data = subprocess.run(["curl", "-sSL", "--max-time", "300", "-r", f"{s}-{e}", self.url],
                                          capture_output=True, check=True).stdout
                    if len(data) != e - s + 1:
                        raise IOError(f"short read {len(data)} of {e - s + 1}")
                    break
                except Exception:
                    time.sleep(3 * (attempt + 1))
                    self.url, _ = figshare_url(self.name_)  # presigned URL may have expired
            else:
                raise IOError(f"block {b} failed")
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
            self.fetched += len(data)
        if len(self.mem) > 256:
            self.mem.clear()
        self.mem[b] = data
        return data

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out, got = memoryview(buf), 0
        while got < n:
            b, o = divmod(self.pos + got, self.block)
            chunk = self._get(b)[o:o + n - got]
            out[got:got + len(chunk)] = chunk
            got += len(chunk)
        self.pos += n
        return n
