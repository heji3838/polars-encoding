"""Tables for the Rust decoder, made from Python's own codecs.

This way the result is the same as that of Python, for every encoding.
"""

from __future__ import annotations

import codecs
from functools import lru_cache

import polars as pl

from polars_encoding._rust import Decoder

THREADS = min(pl.thread_pool_size(), 8)  # more threads than this do not help
# Encodings that may fit in the tables. Others depend on earlier text, for example
_ONE_BYTE = (
    "ascii",
    "cp",
    "iso8859",
    "koi8",
    "mac",
    "kz",
    "ptcp",
    "tis",
    "hp",
    "palmos",
)
_TWO_BYTES = ("shift_jis", "big5", "gb2312", "gbk", "johab")


@lru_cache(maxsize=8)
def decoder(codec: str) -> Decoder | None:
    """Return a decoder that gives the same text as Python.

    None if the encoding has characters of more than two bytes, or depends on earlier
    text. Python has to read all of such a file.
    """
    if not codec.startswith(_ONE_BYTE) and codec not in _TWO_BYTES:
        return None
    single, pairs = [], []
    for first in range(256):
        text, complete = _decode(codec, bytes([first]))
        single.append(text)
        if not complete:
            texts = [_decode(codec, bytes([first, second])) for second in range(256)]
            if not all(complete for _, complete in texts):
                return None
            pairs.append((first, [text for text, _ in texts]))
    return Decoder(single, pairs)


def _decode(codec: str, data: bytes) -> tuple[str, bool]:
    """Return the text, or "" for a bad byte, and whether the character is complete."""
    try:
        text = codecs.getincrementaldecoder(codec)().decode(data)
    except UnicodeDecodeError as e:
        return "", (e.start, e.end) == (0, 1)  # Rust only skips the first byte
    return text, text != ""
