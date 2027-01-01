from __future__ import annotations

import gzip
import io
import random
import stat
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from polars_encoding import _deflate, scan_csv_compressed, sink_csv_compressed

LF = pl.LazyFrame({"ア": ["イ", 'ウ"\nエ', None] * 2000, "b": range(6000)})
NAMES = ["a.zip", "a.csv.gz", "a.csv.zst", "a.zstd", "A.ZIP", "A.GZ"]


def native(lf: pl.LazyFrame, **options: Any) -> str:
    buffer = io.BytesIO()
    lf.sink_csv(buffer, **options)
    return buffer.getvalue().decode()


def only_member(path: Path) -> tuple[zipfile.ZipInfo, bytes]:
    with zipfile.ZipFile(path) as z:
        (info,) = z.infolist()
        return info, z.read(info)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("encoding", ["cp932", "utf8", "utf-16"])
def test_round_trip(name: str, encoding: str, tmp_path: Path) -> None:
    if "zst" in name and sys.version_info < (3, 14):
        pytest.skip("zstd requires Python 3.14")
    path = tmp_path / name
    sink_csv_compressed(LF, path, encoding=encoding)
    assert scan_csv_compressed(path, encoding=encoding).collect().equals(LF.collect())
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("encoding", ["cp932", "utf8", "utf-16"])
@pytest.mark.parametrize(
    "options",
    [{}, {"separator": ";", "line_terminator": "\r\n"}, {"include_header": False}],
)
def test_content(encoding: str, options: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    sink_csv_compressed(LF.collect(), str(path), encoding=encoding, **options)
    assert only_member(path)[1].decode(encoding) == native(LF, **options)
    sink_csv_compressed(LF.head(0), path, encoding=encoding, **options)
    assert only_member(path)[1].decode(encoding) == native(LF.head(0), **options)


@pytest.mark.parametrize(
    ("name", "member", "want"),
    [
        ("data.zip", None, "data.csv"),
        ("data.csv.zip", None, "data.csv"),
        ("data.01.zip", None, "data.01.csv"),
        ("表.zip", None, "表.csv"),
        ("data.zip", "a.csv", "a.csv"),
        ("data.zip", "ソ/能.txt", "ソ/能.txt"),
    ],
)
def test_member(name: str, member: str | None, want: str, tmp_path: Path) -> None:
    path = tmp_path / name
    sink_csv_compressed(LF, path, member=member, encoding="cp932")
    info, _ = only_member(path)
    assert info.filename == want
    assert info.date_time > (2000, 1, 1, 0, 0, 0)
    assert stat.S_IMODE(info.external_attr >> 16) == 0o644
    lf = scan_csv_compressed(path, member=member, encoding="cp932")
    assert lf.collect().equals(LF.collect())


@pytest.mark.parametrize("name", ["a.zip", "a.gz"])
def test_level(name: str, tmp_path: Path) -> None:
    path = tmp_path / name
    sizes = []
    for level in (0, 1, 9):
        sink_csv_compressed(LF, path, compression_level=level, encoding="cp932")
        assert scan_csv_compressed(path, encoding="cp932").collect().height == 6000
        sizes.append(path.stat().st_size)
    assert sizes[0] > sizes[1] > sizes[2]


def test_failure_keeps_file(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    sink_csv_compressed(LF, path, encoding="cp932")
    before = path.read_bytes()
    bad = pl.LazyFrame({"a": ["ア"] * 200_000 + ["é"]})
    with pytest.raises(pl.exceptions.ComputeError, match=r"line 200002 .* 'é'"):
        sink_csv_compressed(bad, path, encoding="cp932")
    with pytest.raises(pl.exceptions.InvalidOperationError):
        sink_csv_compressed(LF.select(pl.col("ア").cast(pl.Int64)), path)
    with pytest.raises(TypeError, match="sep"):
        sink_csv_compressed(LF, path, sep=",")
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_write_to_file_being_read(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    sink_csv_compressed(LF, path, encoding="cp932")
    lf = scan_csv_compressed(path, encoding="cp932")
    sink_csv_compressed(lf.filter(pl.col("b") < 9), path, encoding="cp932")
    assert scan_csv_compressed(path, encoding="cp932").collect().height == 9


def test_bad_arguments(tmp_path: Path) -> None:
    def fails(match: str, name: str = "a.zip", **options: Any) -> None:
        with pytest.raises(ValueError, match=match):
            sink_csv_compressed(LF, tmp_path / name, **options)

    fails("extension", "a.csv")
    fails("extension", "a")
    fails("only be used with zip", "a.csv.gz", member="a.csv")
    fails("name of a file", member="")
    fails("name of a file", member="a/")
    fails("from 0 to 9", compression_level=10)
    fails("compression", compression="gzip")
    fails("check_extension", check_extension=False)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(FileNotFoundError):
        sink_csv_compressed(LF, tmp_path / "x" / "a.zip")
    sink_csv_compressed(LF, tmp_path / "x" / "a.zip", mkdir=True, sync_on_close="all")
    assert (tmp_path / "x" / "a.zip").exists()


@pytest.mark.parametrize("level", [None, 0, 1, 9])
@pytest.mark.parametrize("size", [0, 1, 1 << 20, (1 << 20) + 1, 20_000_000])
def test_deflate(level: int | None, size: int) -> None:
    """The output is one stream that zlib reads, whatever the input is cut into."""
    rng = random.Random(size)
    unit = rng.randbytes(1000) + b"a,1\n" * 2000
    data = (unit * (size // len(unit) + 1))[:size]
    outputs = []
    for step in (size or 1, 77_777):
        deflate = _deflate.ParallelDeflate(level)
        out = [deflate.compress(data[i : i + step]) for i in range(0, size, step)]
        outputs.append(b"".join(out) + deflate.flush())
    assert outputs[0] == outputs[1]
    reader = zlib.decompressobj(-zlib.MAX_WBITS)
    assert reader.decompress(outputs[0]) == data
    assert reader.eof
    assert reader.unused_data == b""


@pytest.mark.parametrize("name", ["a.zip", "a.gz"])
def test_large_file(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = []
    compress = _deflate._compress
    monkeypatch.setattr(
        _deflate, "_compress", lambda *args: (chunks.append(1), compress(*args))[1]
    )
    lf = pl.LazyFrame({"a": ["ア", "イウ", "エ"] * 500_000, "b": range(1_500_000)})
    path = tmp_path / name
    sink_csv_compressed(lf, path, encoding="cp932")
    assert len(chunks) > 10  # zipfile and gzip really use it
    data = (
        only_member(path)[1] if name == "a.zip" else gzip.decompress(path.read_bytes())
    )
    assert data.decode("cp932") == native(lf)
