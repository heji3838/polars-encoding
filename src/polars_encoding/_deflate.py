"""Compress on several threads, for zip and gzip files."""

from __future__ import annotations

import zlib
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

from polars_encoding import _encodings

_CHUNK = 1 << 20


class ParallelDeflate:
    """Has the methods of `zlib.compressobj` that `zipfile` and `gzip` use.

    The chunks are compressed independently and end at a whole byte, so that together
    they are one ordinary Deflate stream.
    """

    def __init__(self, level: int | None) -> None:
        self.level = zlib.Z_DEFAULT_COMPRESSION if level is None else level
        self.buffer = bytearray()
        self.pool = ThreadPoolExecutor(_encodings.WRITE_THREADS)
        self.jobs: deque[Future[bytes]] = deque()

    def compress(self, data: bytes) -> bytes:
        self.buffer += data
        while len(self.buffer) >= _CHUNK:
            self._start(bytes(self.buffer[:_CHUNK]))
            del self.buffer[:_CHUNK]
        return b"".join(self._results(keep=2 * _encodings.WRITE_THREADS))

    def flush(self) -> bytes:
        self._start(bytes(self.buffer))
        self.buffer.clear()
        try:
            return b"".join(self._results(keep=0)) + b"\x03\x00"  # an empty last block
        finally:
            self.pool.shutdown()

    def _start(self, chunk: bytes) -> None:
        self.jobs.append(self.pool.submit(_compress, chunk, self.level))

    def _results(self, keep: int) -> Iterator[bytes]:
        """Return what is done, and wait if more than `keep` chunks are not."""
        while self.jobs and (len(self.jobs) > keep or self.jobs[0].done()):
            yield self.jobs.popleft().result()


def _compress(chunk: bytes, level: int) -> bytes:
    compressor = zlib.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS)
    return compressor.compress(chunk) + compressor.flush(zlib.Z_SYNC_FLUSH)
