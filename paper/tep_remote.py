#!/usr/bin/env python3
"""Tennessee Eastman (DTU, CC0) remote access. Read-only HTTP range file object with a block cache, for opening a remote HDF5 file with h5py.

Network facts measured on 2026-12-15:
- the figshare download URL redirects to a presigned S3 URL on s3q.ait.dtu.dk that expires after 10 s;
- a new TLS connection costs 3-4 s, a range request on an open connection under 1 s, transfer about 0.3 MB/s.
So both HTTPS connections are kept alive and the presigned URL is re-resolved every few seconds.
Certificates are verified against the Mozilla bundle (certifi): the DTU server chains to the HARICA TLS RSA
Root CA 2021, which the system bundle in /etc/ssl lacks.
Consecutive missing blocks are fetched in one request. Blocks are cached on disk (atomic writes, safe for
several processes), so interrupted runs resume without re-downloading.
"""
from __future__ import annotations

import http.client
import io
import json
import os
import pathlib
import ssl
import time
import urllib.parse

import certifi

API = "https://api.figshare.com/v2/articles/13385936"
URL_MAX_AGE = 6.0  # seconds; the presigned URL expires after 10 s
MAX_SPAN = 8 << 20  # at most this many bytes per range request
REDIRECTS = (301, 302, 303, 307, 308)

_CTX = ssl.create_default_context(cafile=certifi.where())


class _Http:
    """Keep-alive HTTPS GET, one connection per host; reconnects once if the server closed an idle one."""

    def __init__(self):
        self.conns: dict[tuple[str, int], http.client.HTTPSConnection] = {}

    def get(self, url: str, headers: dict | None = None) -> tuple[int, dict, bytes]:
        u = urllib.parse.urlsplit(url)
        key = (u.hostname, u.port or 443)
        path = u.path + ("?" + u.query if u.query else "")
        for attempt in range(2):
            c = self.conns.get(key)
            if c is None:
                c = self.conns[key] = http.client.HTTPSConnection(key[0], key[1], context=_CTX, timeout=120)
            try:
                c.request("GET", path, headers=headers or {})
                r = c.getresponse()
                body = r.read()
                return r.status, {k.lower(): v for k, v in r.getheaders()}, body
            except (http.client.HTTPException, OSError):
                c.close()
                del self.conns[key]
                if attempt:
                    raise
        raise AssertionError("unreachable")


def figshare_url(name: str, http: _Http | None = None) -> tuple[str, int]:
    status, _, body = (http or _Http()).get(API)
    if status != 200:
        raise IOError(f"figshare API status {status}")
    f = [f for f in json.loads(body)["files"] if f["name"] == name][0]
    return f["download_url"], int(f["size"])


class RemoteFile(io.RawIOBase):
    def __init__(self, name: str, cache_dir: str, block: int = 1 << 20):
        self.name_, self.block = name, block
        self.http = _Http()
        self.url, self.size = figshare_url(name, self.http)
        self.signed, self.signed_t = None, 0.0
        self.cache = pathlib.Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.pos = 0
        self.mem: dict[int, bytes] = {}
        self.fetched = 0  # bytes downloaded this session
        self.requests = 0  # range requests this session

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _signed_url(self) -> str:
        if self.signed is None or time.time() - self.signed_t > URL_MAX_AGE:
            status, h, _ = self.http.get(self.url)
            if status not in REDIRECTS or "location" not in h:
                raise IOError(f"figshare download URL gave status {status}, no redirect")
            self.signed, self.signed_t = h["location"], time.time()
        return self.signed

    def _fetch(self, s: int, e: int) -> bytes:
        """Bytes s..e inclusive."""
        for attempt in range(8):
            try:
                status, _, data = self.http.get(self._signed_url(), {"Range": f"bytes={s}-{e}"})
                self.requests += 1
                if status != 206 or len(data) != e - s + 1:
                    raise IOError(f"status {status}, {len(data)} of {e - s + 1} bytes")
                return data
            except Exception:
                self.signed = None  # expired or rejected: re-resolve
                time.sleep(min(60, 3 * (attempt + 1)))
        raise IOError(f"range {s}-{e} failed")

    def _path(self, b: int) -> pathlib.Path:
        return self.cache / f"{self.name_}.{self.block}.{b}"

    def _keep(self, b: int, data: bytes):
        if len(self.mem) > 256:
            self.mem.clear()
        self.mem[b] = data

    def _store(self, b: int, data: bytes):
        p = self._path(b)
        tmp = p.parent / f"{p.name}.tmp{os.getpid()}"
        tmp.write_bytes(data)
        os.replace(tmp, p)

    def _prefetch(self, b0: int, b1: int):
        """Fetch the missing blocks of b0..b1, consecutive ones in one request."""
        missing = [b for b in range(b0, b1 + 1) if b not in self.mem and not self._path(b).exists()]
        i = 0
        while i < len(missing):
            j = i
            while (j + 1 < len(missing) and missing[j + 1] == missing[j] + 1
                   and (missing[j + 1] - missing[i] + 1) * self.block <= MAX_SPAN):
                j += 1
            bs, be = missing[i], missing[j]
            data = self._fetch(bs * self.block, min(self.size, (be + 1) * self.block) - 1)
            self.fetched += len(data)
            for b in range(bs, be + 1):
                chunk = data[(b - bs) * self.block:(b - bs + 1) * self.block]
                self._store(b, chunk)
                self._keep(b, chunk)
            i = j + 1

    def _get(self, b: int) -> bytes:
        if b in self.mem:
            return self.mem[b]
        p = self._path(b)
        if not p.exists():
            self._prefetch(b, b)
            if b in self.mem:
                return self.mem[b]
        data = p.read_bytes()
        self._keep(b, data)
        return data

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        self._prefetch(self.pos // self.block, (self.pos + n - 1) // self.block)
        out, got = memoryview(buf), 0
        while got < n:
            b, o = divmod(self.pos + got, self.block)
            chunk = self._get(b)[o:o + n - got]
            out[got:got + len(chunk)] = chunk
            got += len(chunk)
        self.pos += n
        return n
