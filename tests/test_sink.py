from __future__ import annotations

import gzip
import io
import sys
from collections.abc import Callable
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from helpers import attempt

from polars_encoding import _sink, scan_csv_encoding, sink_csv_encoding

LF = pl.LazyFrame(
    {
        "列1": ["ア", '髙"①"', "ウ\nエ", None, "", "ソ能,表"] * 500,
        "列2": [1, None, 3, 4, 5, 6] * 500,
        "列3": [1.5, 1e-9, 1e20, None, 0.1, 2.0] * 500,
        "列4": [date(2000, 1, 1)] * 3000,
        "列5": [datetime(2000, 1, 1, 3, 4, 5)] * 3000,
        "列6": [time(3, 4, 5)] * 3000,
    }
)
DECOMPRESS: dict[str, Callable[[bytes], bytes]] = {"gzip": gzip.decompress}
if sys.version_info >= (3, 14):
    from compression import zstd

    DECOMPRESS["zstd"] = zstd.decompress


def native(lf: pl.LazyFrame, **options: Any) -> str:
    buffer = io.BytesIO()
    lf.sink_csv(buffer, **options)
    return buffer.getvalue().decode()


@pytest.mark.parametrize("encoding", ["cp932", "utf8"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"include_header": False},
        {"separator": "\t"},
        {"line_terminator": "\r\n"},
        {"line_terminator": "終\n"},
        {"line_terminator": ""},
        {"quote_char": "'"},
        {"batch_size": 7},
        {"datetime_format": "%Y年%m月%d日 %H時"},
        {"date_format": "%Y/%m/%d"},
        {"time_format": "%H時%M分"},
        {"float_scientific": True},
        {"float_precision": 2},
        {"decimal_comma": True, "separator": ";"},
        {"null_value": "ヌ"},
        {"quote_style": "always"},
        {"maintain_order": True},
        {"engine": "streaming"},
        {"optimizations": pl.QueryOptFlags.none()},
    ],
    ids=lambda o: next(iter(o), "default"),
)
def test_same_as_polars(encoding: str, options: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    sink_csv_encoding(LF, path, encoding=encoding, **options)
    assert path.read_bytes().decode(encoding) == native(LF, **options)


def test_other_inputs(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    sink_csv_encoding(LF.collect(), str(path), encoding="cp932", sync_on_close="all")
    want = path.read_bytes()
    assert want.decode("cp932") == native(LF)
    buffer = io.BytesIO()
    sink_csv_encoding(LF, buffer, encoding="cp932")
    assert buffer.getvalue() == want
    sink_csv_encoding(LF.head(0), path, encoding="cp932")
    assert path.read_bytes() == native(LF.head(0)).encode("cp932")
    sink_csv_encoding(LF, tmp_path / "x" / "y" / "a.csv", encoding="cp932", mkdir=True)
    assert (tmp_path / "x" / "y" / "a.csv").read_bytes() == want


@pytest.mark.parametrize(
    "encoding",
    [
        "cp932",
        "shift_jis",
        "euc_jp",
        "iso2022_jp",
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-32",
        "gb18030",
    ],
)
def test_round_trip(encoding: str, tmp_path: Path) -> None:
    lf = pl.LazyFrame({"a": ["ア、能", "イ\n"] * 2000, "b": range(4000)})
    path = tmp_path / "a.csv"
    sink_csv_encoding(lf, path, encoding=encoding)
    assert path.read_bytes().decode(encoding) == native(lf)
    assert scan_csv_encoding(path, encoding=encoding).collect().equals(lf.collect())


@pytest.mark.parametrize("encoding", ["cp932", "cp037", "euc_jp", "utf-16", "gb18030"])
@pytest.mark.parametrize("size", [1, 2, 3, 5, 100])
def test_characters_cut_by_polars(encoding: str, size: int) -> None:
    """Polars may pass text that ends inside a character."""
    text = "aé,b\r\n\n" if encoding == "cp037" else "ア,b\r\nソ能c\n"
    if encoding in ("utf-16", "gb18030"):
        text += "\U0001f600é\n"
    raw = text.encode()
    out = io.BytesIO()
    writer = _sink._Transcoder(out, encoding, "strict", "\n")
    for i in range(0, len(raw), size):
        part = raw[i : i + size]
        assert writer.write(part) == len(part)
    writer.finish()
    assert out.getvalue() == text.encode(encoding)
    assert writer.line == 1 + text.count("\n")


def test_include_bom(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    sink_csv_encoding(LF, path, include_bom=True)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    sink_csv_encoding(LF, path, encoding="utf-16-le", include_bom=True)
    assert path.read_bytes().startswith(b"\xff\xfe")
    for encoding in ("cp932", "utf-16", "utf-8-sig"):
        with pytest.raises(ValueError, match="BOM"):
            sink_csv_encoding(LF, path, encoding=encoding, include_bom=True)


@pytest.mark.parametrize("encoding", ["cp932", "utf8"])
@pytest.mark.parametrize("level", [None, 1, 9])
@pytest.mark.parametrize("kind", DECOMPRESS)
def test_compression(
    encoding: str, level: int | None, kind: str, tmp_path: Path
) -> None:
    path = tmp_path / ("a.csv.gz" if kind == "gzip" else "a.csv.zst")
    options: dict[str, Any] = {"compression": kind, "compression_level": level}
    sink_csv_encoding(LF, path, encoding=encoding, **options)
    assert DECOMPRESS[kind](path.read_bytes()).decode(encoding) == native(LF)


@pytest.mark.parametrize("encoding", ["cp932", "utf8"])
@pytest.mark.parametrize(
    ("name", "kind"), [("a.csv.gz", "uncompressed"), ("a.csv", "gzip")]
)
def test_extension(encoding: str, name: str, kind: str, tmp_path: Path) -> None:
    options: dict[str, Any] = {"compression": kind}
    want = attempt(lambda: LF.sink_csv(tmp_path / name, **options))
    got = attempt(
        lambda: sink_csv_encoding(LF, tmp_path / name, encoding=encoding, **options)
    )
    assert isinstance(want, Exception)
    assert type(want) is type(got)
    options["check_extension"] = False
    sink_csv_encoding(LF, tmp_path / name, encoding=encoding, **options)
    assert (tmp_path / name).exists()


GOOD = pl.LazyFrame({"a": ["ア"] * 1000})
BAD = pl.LazyFrame({"a": ["ア"] * 200_000 + ["ウ\nエ", "xé"] + ["ア"] * 9})


@pytest.fixture
def existing(tmp_path: Path) -> Path:
    path = tmp_path / "a.csv"
    sink_csv_encoding(GOOD, path, encoding="cp932")
    return path


def test_character_not_in_encoding(existing: Path) -> None:
    before = existing.read_bytes()
    # The header, 200,000 rows, and a value that takes two lines come first
    message = r"line 200004 .* 'é' \(U\+00E9\), found after .*cp932-lossy"
    with pytest.raises(pl.exceptions.ComputeError, match=message):
        sink_csv_encoding(BAD, existing, encoding="cp932")
    assert existing.read_bytes() == before
    assert list(existing.parent.iterdir()) == [existing]


def test_lossy(existing: Path) -> None:
    sink_csv_encoding(BAD, existing, encoding="cp932-lossy")
    lf = scan_csv_encoding(existing, encoding="cp932")
    assert lf.filter(pl.col("a").str.starts_with("x")).collect().item() == "x?"


@pytest.mark.parametrize("encoding", ["cp932", "utf8"])
def test_failing_query_keeps_file(encoding: str, existing: Path) -> None:
    before = existing.read_bytes()
    lf = pl.LazyFrame({"a": ["1"] * 200_000 + ["x"]}).select(pl.col("a").cast(pl.Int64))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        sink_csv_encoding(lf, existing, encoding=encoding)
    assert existing.read_bytes() == before
    assert list(existing.parent.iterdir()) == [existing]


@pytest.mark.parametrize("encoding", ["cp932", "utf8"])
@pytest.mark.parametrize(
    "change",
    [
        lambda lf: lf.with_columns(x=1),
        lambda lf: lf.head(3),
        lambda lf: lf.filter(pl.col("a") == "ア").head(2),
    ],
    ids=["all", "head", "filter"],
)
def test_write_to_file_being_read(encoding: str, change: Any, tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    sink_csv_encoding(GOOD, path, encoding=encoding)
    sink_csv_encoding(
        change(scan_csv_encoding(path, encoding=encoding)), path, encoding=encoding
    )
    got = scan_csv_encoding(path, encoding=encoding).collect()
    assert got.equals(change(GOOD).collect(), null_equal=True)


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows locks open files")
def test_file_open_elsewhere(existing: Path) -> None:
    before = existing.read_bytes()
    with open(existing, "rb"), pytest.raises(PermissionError, match="has it open"):
        sink_csv_encoding(LF, existing, encoding="cp932")
    assert existing.read_bytes() == before
    assert list(existing.parent.iterdir()) == [existing]


def test_bad_arguments(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    for option in ("storage_options", "credential_provider", "lazy"):
        options: dict[str, Any] = {option: None}
        with pytest.raises(ValueError, match=option):
            sink_csv_encoding(LF, path, **options)
    with pytest.raises(TypeError, match="'sep'"):
        sink_csv_encoding(LF, path, sep=",")
    with pytest.raises(ValueError, match="cp9320"):
        sink_csv_encoding(LF, path, encoding="cp9320")
    with pytest.raises(ValueError, match="compression"):
        sink_csv_encoding(LF, io.BytesIO(), encoding="cp932", compression="xz")
    with pytest.raises(FileNotFoundError):
        sink_csv_encoding(LF, tmp_path / "missing" / "a.csv", encoding="cp932")
    other: Any = pl.PartitionBy(tmp_path, key="列1")
    with pytest.raises(TypeError, match="PartitionBy"):
        sink_csv_encoding(LF, other)
