from __future__ import annotations

import contextlib
import gzip
import random
from pathlib import Path

import polars as pl
import pytest

from polars_encoding import scan_csv_encoding
from polars_encoding._rust import Reader

ROWS = b"".join(b"%d,%d\n" % (i, i * 7919 % 10007) for i in range(5000))


def read(path: Path) -> bytes:
    with Reader.gzip(path) as f:
        return f.read()


@pytest.mark.parametrize("sizes", [[0], [1], [5_000_000], [3, 0, 2_000_000, 1]])
def test_members(sizes: list[int], tmp_path: Path) -> None:
    parts = [(ROWS * (n // len(ROWS) + 1))[:n] for n in sizes]
    path = tmp_path / "a.gz"
    path.write_bytes(b"".join(map(gzip.compress, parts)))
    assert read(path) == b"".join(parts)


def test_header_with_name(tmp_path: Path) -> None:
    path = tmp_path / "a.gz"
    with open(path, "wb") as f, gzip.GzipFile("ア.csv", "wb", fileobj=f) as g:
        g.write(ROWS)
    assert read(path) == ROWS


def test_damaged_data_is_an_error(tmp_path: Path) -> None:
    """It never looks like a shorter or a different file."""
    rng = random.Random(0)
    path = tmp_path / "a.gz"
    one = gzip.compress(ROWS)
    good = one + gzip.compress(ROWS)
    for _ in range(300):
        bad = bytearray(good)
        bad[rng.randrange(10, len(good))] ^= 1 << rng.randrange(8)
        path.write_bytes(bad)
        with contextlib.suppress(ValueError):
            assert read(path) == ROWS * 2
    ends = {*range(1, 40), *range(len(one) - 20, len(one) + 20), len(good) - 1}
    for end in ends - {len(one)}:
        path.write_bytes(good[:end])
        with pytest.raises(ValueError, match="truncated"):
            read(path)
    path.write_bytes(good + b"abc")
    with pytest.raises(ValueError, match=r"."):
        read(path)


@pytest.mark.parametrize("encoding", ["cp932", "utf-16", "cp437"])
def test_error_names_the_file(encoding: str, tmp_path: Path) -> None:
    path = tmp_path / "a.csv.gz"
    data = gzip.compress(ROWS.decode().encode(encoding))
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(
        pl.exceptions.ComputeError, match=r"a\.csv\.gz: the compressed data is corrupt"
    ):
        scan_csv_encoding(path, encoding=encoding, has_header=False).collect()


def test_stop_early(tmp_path: Path) -> None:
    path = tmp_path / "a.csv.gz"
    path.write_bytes(gzip.compress(b"a,b\n" + b"1,2\n" * 20_000_000, 1))
    lf = scan_csv_encoding(path, encoding="cp932")
    assert lf.head(3).collect().shape == (3, 2)
    path.unlink()  # fails on Windows if the file is still open
