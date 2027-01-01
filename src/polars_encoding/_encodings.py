"""Decides which encodings are converted by `encoding_rs`."""

from __future__ import annotations

import polars as pl

from polars_encoding._rust import Encoding

# More threads than these do not help. Polars passes small pieces when writing
READ_THREADS = min(pl.thread_pool_size(), 8)
WRITE_THREADS = min(pl.thread_pool_size(), 4)

# Names of Python that the Encoding Standard does not know
_LABELS = {
    "cp932": "windows-31j",
    "cp949": "windows-949",
    "cp874": "windows-874",
    "mac-roman": "macintosh",
    "mac-cyrillic": "x-mac-cyrillic",
}


def find(codec: str) -> Encoding | None:
    """Return the encoding for a name of Python.

    None if `encoding_rs` does not have it, or cannot convert it in parts. Python then
    converts the whole file.
    """
    label = _LABELS.get(codec, codec.replace("iso8859", "iso-8859"))
    return Encoding.find(label) or Encoding.find(label.replace("_", "-"))
